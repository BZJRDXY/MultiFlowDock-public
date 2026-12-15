"""Independent structure-first terminal pose quality scorer (not affinity).

Only INPUT topology/chemistry, candidate coordinates and a frozen apo-safe
Static prior enter forward. Measured references and decoy provenance are absent.
"""
from dataclasses import dataclass, asdict
import torch
from torch import nn
import torch.nn.functional as F

from .terminal_affinity_scorer import AffinityPairBlock, _MLP, _rbf, _dihedral_angle, _masked_softmax_pool
from .static_trunk_blocks import scatter_mean

SCHEMA = 'terminal_pose_quality_structure_v1'


@dataclass
class PoseQualityConfig:
    width: int = 352
    pair_layers: int = 4
    protein_layers: int = 3
    ffn: int = 768
    readout: int = 1152
    crop_radius: float = 12.0
    max_pair_edges: int = 2048
    atom_topk: int = 8
    protein_neighbors: int = 16
    dropout: float = .05


def pad_features(x, width):
    x = x.float()
    return F.pad(x[..., :width], (0, max(0, width-x.shape[-1])))


class ProteinGeometryBlock(nn.Module):
    def __init__(self, w, ffn, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(w)
        self.message = _MLP(2*w+24, ffn, w, dropout=dropout)
        self.update = _MLP(2*w, ffn, w, dropout=dropout)
        self.scale = nn.Parameter(torch.tensor(.1))

    def forward(self, h, edges, geometry):
        a,b = edges
        z = self.norm(h)
        msg = scatter_mean(self.message(torch.cat((z[a],z[b],geometry),-1)),a,len(h))
        return h + self.scale*self.update(torch.cat((z,msg),-1))


class TerminalPoseQualityScorer(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or PoseQualityConfig()
        c,w = self.cfg,self.cfg.width
        self.lig_input = _MLP(37,c.ffn,w)
        self.bond_encoder = _MLP(32,c.ffn,w)
        self.torsion_encoder = _MLP(18,c.ffn,w)
        self.ligand_shape_encoder = _MLP(24,c.ffn,w)
        self.protein_atom_encoder = _MLP(50,c.ffn,w)
        self.protein_bond_encoder = _MLP(24,c.ffn,w)
        self.protein_local = nn.ModuleList([ProteinGeometryBlock(w,c.ffn,c.dropout) for _ in range(c.protein_layers)])
        self.atom_interface = _MLP(53,256,192)
        self.pair_encoder = _MLP(2*w+192+32,c.ffn,w)
        self.blocks = nn.ModuleList([AffinityPairBlock(w,w,c.ffn,dropout=c.dropout) for _ in range(c.pair_layers)])
        self.pool_gates = nn.ModuleList([_MLP(w,c.ffn,1) for _ in range(3)])
        # Static enters only here, after all candidate-geometry message passing.
        self.static_summary = _MLP(512,512,512)
        self.body = nn.Sequential(nn.LayerNorm(3*w+512+8),
            _MLP(3*w+512+8,c.readout,c.readout,depth=3,dropout=c.dropout))
        self.rmsd_bin_head = nn.Linear(c.readout,5)
        self.interface_head = nn.Linear(c.readout,1)

    def forward(self, static, *, candidate_lig_pos, candidate_res_pos,
                candidate_res_valid, candidate_prot_atom_pos, prot_atom_res_index,
                prot_atom_valid, prot_atom_feat, prot_atom_is_sidechain,
                prot_atom_is_backbone, lig_atom_feat, lig_bond_edge_index,
                lig_bond_edge_attr, torsion_dihedral_quads, lig_partial_charge,
                lig_is_hbond_donor, lig_is_hbond_acceptor, lig_is_aromatic,
                lig_is_hydrophobe, prot_atom_bond_index, return_context=False):
        c,w = self.cfg,self.cfg.width
        lp,rp,pp = candidate_lig_pos.float(),candidate_res_pos.float(),candidate_prot_atom_pos.float()
        valid = prot_atom_valid.bool()
        if not len(lp) or not valid.any() or not torch.isfinite(lp).all() or not torch.isfinite(pp[valid]).all():
            raise ValueError('POSE_NONFINITE_OR_EMPTY_GEOMETRY')
        ri = prot_atom_res_index.long()
        chem = torch.stack([lig_partial_charge,lig_is_hbond_donor,lig_is_hbond_acceptor,
                            lig_is_aromatic,lig_is_hydrophobe],-1).float()
        lig = self.lig_input(torch.cat((pad_features(lig_atom_feat,32),chem),-1))
        internal = torch.cdist(lp,lp)
        # All internal distances include frozen ring shape, not only rotors.
        shape = _rbf(internal.reshape(-1),n=24,dmax=16).reshape(len(lp),len(lp),24).mean(1)
        lig = lig + self.ligand_shape_encoder(shape)
        bonds = lig_bond_edge_index.long()
        if bonds.numel():
            a,b = bonds
            d = (lp[a]-lp[b]).norm(dim=-1)
            direction = F.normalize(lp[b]-lp[a],dim=-1)
            directional = scatter_mean(direction,a,len(lp)).norm(dim=-1)[a,None]
            feat = torch.cat((_rbf(d,n=20,dmax=4),pad_features(lig_bond_edge_attr,8),
                              d[:,None],directional, (d<1).float()[:,None],(d>2).float()[:,None]),-1)
            lig = lig + scatter_mean(self.bond_encoder(feat),a,len(lp))
        q = torsion_dihedral_quads.long()
        if q.numel():
            theta = _dihedral_angle(lp,q)
            centers = torch.linspace(-torch.pi,torch.pi,16,device=lp.device)
            periodic = torch.exp(4*(torch.cos(theta[:,None]-centers)-1))
            feat = torch.cat((periodic,theta.sin()[:,None],theta.cos()[:,None]),-1)
            lig = lig + scatter_mean(self.torsion_encoder(feat).repeat_interleave(4,0),q.reshape(-1),len(lp))
        pv = valid.nonzero().flatten()
        # Candidate geometry, never Static/holo, selects protein context.
        atom_dist = torch.cdist(lp,pp[pv])
        residue_min = torch.full((len(rp),),float('inf'),device=lp.device)
        residue_min.scatter_reduce_(0,ri[pv],atom_dist.min(0).values,reduce='amin')
        keep = candidate_res_valid.bool() & (residue_min < c.crop_radius)
        if not keep.any():
            # Still define an explicit nearest-geometry context for distant negatives.
            nearest = residue_min.argmin();keep[nearest] = True
        radial = (pp[pv]-rp[ri[pv]]).norm(dim=-1)
        feat = torch.cat((pad_features(prot_atom_feat[pv],32),_rbf(radial,n=16,dmax=8),
            prot_atom_is_sidechain[pv,None].float(),prot_atom_is_backbone[pv,None].float()),-1)
        res = scatter_mean(self.protein_atom_encoder(feat),ri[pv],len(rp))
        pb = prot_atom_bond_index.long()
        if pb.numel():
            ba,bb = pb
            bm = valid[ba]&valid[bb]
            ba,bb = ba[bm],bb[bm]
            bd = (pp[ba]-pp[bb]).norm(dim=-1)
            # Includes inter-residue peptide covalent geometry where represented
            # by the INPUT topology; candidate distances, no ideal/holo teacher.
            bond_message = self.protein_bond_encoder(_rbf(bd,n=24,dmax=5))
            res = res + scatter_mean(bond_message,ri[ba],len(rp))
        ids = keep.nonzero().flatten()
        rr = torch.cdist(rp[ids],rp[ids])
        k = min(c.protein_neighbors,len(ids))
        d,j = rr.topk(k,largest=False)
        a = ids[:,None].expand_as(j).reshape(-1); b = ids[j.reshape(-1)]
        mask = (a!=b)&(d.reshape(-1)<12)
        a,b,d = a[mask],b[mask],d.reshape(-1)[mask]
        geom = _rbf(d,n=24,dmax=12)
        for block in self.protein_local:
            res = block(res,(a,b),geom)
        # Select ligand-residue edges by candidate atom distance. Near edges
        # cannot be displaced by a Static quota because there is no Static quota.
        costs = torch.cdist(lp,rp[ids])
        flat = costs.flatten().argsort(stable=True)[:min(c.max_pair_edges,costs.numel())]
        li,rs = flat//len(ids),ids[flat%len(ids)]
        edge_d = (lp[li]-rp[rs]).norm(dim=-1)
        # Top-k protein atoms *within each selected residue*, vectorized by chunks.
        parts=[]
        for start in range(0,len(li),128):
            lidx,ridx = li[start:start+128],rs[start:start+128]
            dist = atom_dist[lidx].masked_fill(ri[pv][None,:]!=ridx[:,None],float('inf'))
            ds,ji = dist.topk(min(c.atom_topk,len(pv)),largest=False)
            finite = torch.isfinite(ds)
            pa = pv[ji]
            atom_feat = torch.cat((_rbf(ds.nan_to_num(posinf=30).reshape(-1),n=16,dmax=12).reshape(*ds.shape,16),
                pad_features(prot_atom_feat[pa],32),chem[lidx,None,:].expand(-1,ds.shape[1],-1)),-1)
            emb = self.atom_interface(atom_feat)
            weights = torch.exp(-ds.nan_to_num(posinf=100)/4)*finite
            parts.append((emb*weights[...,None]).sum(1)/weights.sum(1).clamp_min(1e-8)[:,None])
        atom_emb = torch.cat(parts)
        pair = self.pair_encoder(torch.cat((lig[li],res[rs],atom_emb,_rbf(edge_d,n=32,dmax=24)),-1))
        for block in self.blocks:
            lig,res,pair = block(lig,res,pair,li,rs)
        pools=[]
        for h,g,mask in ((lig,self.pool_gates[0],None),(res,self.pool_gates[1],keep),(pair,self.pool_gates[2],None)):
            pools.append(_masked_softmax_pool(h,g(h),torch.zeros(len(h),device=h.device,dtype=torch.long),1,mask))
        static_lig = static.s_lig.detach().float().mean(0)
        static_res = static.s_res.detach().float()[keep].mean(0)
        context = self.static_summary(torch.cat((static_lig,static_res),-1))[None,:]
        mind = atom_dist.min()
        stats = torch.stack((mind,atom_dist.mean(),(atom_dist<2).float().mean(),
            (atom_dist<4.5).float().mean(),edge_d.mean(),edge_d.std(unbiased=False),
            lp.new_tensor(len(lp)/100),lp.new_tensor(len(ids)/100)))[None,:]
        out = self.body(torch.cat((*pools,context,stats),-1))
        logits = self.rmsd_bin_head(out).float()
        result = dict(rmsd_bin_logits=logits,pose_score=logits.softmax(-1)[:,:2].sum(-1),
                      interface_quality=self.interface_head(out).float().sigmoid().squeeze(-1))
        if return_context:
            # Optional representation export; no new weights or default change.
            result['residue_interaction_context'] = res + scatter_mean(pair,rs,len(rp))
        return result


def pose_quality_loss(out, bin_target, interface_target):
    ce = F.cross_entropy(out['rmsd_bin_logits'],bin_target.long().reshape(-1))
    quality = F.smooth_l1_loss(out['interface_quality'],interface_target.float().reshape(-1))
    return ce + .25*quality,dict(bin_ce=ce.detach(),interface_huber=quality.detach())
