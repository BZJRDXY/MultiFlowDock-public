"""Runtime batching of the existing atom-site computation; no new parameters."""
import torch
import torch.nn.functional as F
from .terminal_affinity_scorer import _rbf, _LIG_CHEM_DIM


def packed_atom_site_features(model, edge_lig, edge_res, candidate_lig_pos, *,
        edge_prior_summary=None, lig_chem=None, candidate_prot_atom_pos=None,
        prot_atom_res_index=None, prot_atom_valid=None, prot_atom_feat=None,
        prot_atom_is_sidechain=None, prot_atom_is_backbone=None):
    """Same residue atoms, top-k, statistics and invariant pooling, chunked by edge.

    Padded atoms have infinite distance and zero attention. The chunks bound
    workspace without changing the per-edge neighborhood or parameter shapes.
    """
    cfg=model.cfg
    pos=candidate_lig_pos
    e=len(edge_lig)
    stats=pos.new_zeros((e,12))
    emb=pos.new_zeros((e,int(cfg.atom_site_dim)))
    eq=pos.new_zeros((e,int(cfg.atom_site_dim)+int(cfg.local_eq_channels)))
    if not cfg.use_protein_atom_site or not e or not len(candidate_prot_atom_pos):
        return stats,emb,eq
    atom_pos=candidate_prot_atom_pos.to(pos.device).float()
    atom_res=prot_atom_res_index.to(pos.device).long()
    valid=(atom_res>=0)&prot_atom_valid.to(pos.device).bool()
    selected=torch.nonzero(valid,as_tuple=True)[0]
    if not len(selected):return stats,emb,eq
    selected=selected[torch.argsort(atom_res[selected],stable=True)]
    residues,counts=torch.unique_consecutive(atom_res[selected],return_counts=True)
    width=int(counts.max())
    groups=torch.repeat_interleave(torch.arange(len(residues),device=pos.device),counts)
    rank=torch.arange(len(selected),device=pos.device)-torch.repeat_interleave(counts.cumsum(0)-counts,counts)
    table=torch.full((len(residues),width),-1,device=pos.device,dtype=torch.long)
    table[groups,rank]=selected
    row=torch.searchsorted(residues,edge_res)
    row_safe=row.clamp_max(len(residues)-1)
    active=torch.nonzero((row<len(residues))&(residues[row_safe]==edge_res),as_tuple=True)[0]
    sc=(prot_atom_is_sidechain.to(pos.device).bool() if torch.is_tensor(prot_atom_is_sidechain)
        else torch.zeros_like(valid))
    bb=(prot_atom_is_backbone.to(pos.device).bool() if torch.is_tensor(prot_atom_is_backbone)
        else torch.zeros_like(valid))
    feat=model._fixed_width_feature(prot_atom_feat if cfg.use_protein_atom_feat else None,
        int(cfg.atom_site_prot_feat_dim),pos,len(atom_res))
    chemistry=(lig_chem.to(pos) if torch.is_tensor(lig_chem) and
        lig_chem.shape==(len(pos),_LIG_CHEM_DIM) else pos.new_zeros((len(pos),_LIG_CHEM_DIM)))
    prior=(edge_prior_summary.to(pos) if torch.is_tensor(edge_prior_summary) and
        edge_prior_summary.shape==(e,4) else pos.new_zeros((e,4)))
    dmax=float(cfg.geom_dmax)
    k=min(max(1,int(cfg.atom_site_topk)),width)
    for start in range(0,len(active),2048):
        ix=active[start:start+2048]
        atoms=table[row_safe[ix]]
        ok=atoms>=0
        ids=atoms.clamp_min(0)
        delta=atom_pos[ids]-pos[edge_lig[ix],None].float()
        d=delta.norm(dim=-1).masked_fill(~ok,float('inf'))
        minimum,arg=d.min(-1)
        soft=-.5*torch.logsumexp(-d/.5,-1)
        sc_mask=sc[ids]&ok;bb_mask=bb[ids]&ok
        min_sc=d.masked_fill(~sc_mask,float('inf')).min(-1).values
        min_bb=d.masked_fill(~bb_mask,float('inf')).min(-1).values
        min_sc=torch.where(sc_mask.any(-1),min_sc,torch.full_like(min_sc,dmax))
        min_bb=torch.where(bb_mask.any(-1),min_bb,torch.full_like(min_bb,dmax))
        nearest=ids.gather(1,arg[:,None]).squeeze(1)
        stats[ix]=torch.stack([minimum.clamp_max(dmax),soft.clamp_max(dmax),
            min_sc.clamp_max(dmax),min_bb.clamp_max(dmax),(min_sc-min_bb).clamp(-dmax,dmax),
            (d<3.5).sum(-1).clamp_max(8)/8.,(d<4.5).sum(-1).clamp_max(12)/12.,
            (d<2.).sum(-1).clamp_max(4)/4.,sc[nearest].float(),bb[nearest].float(),
            torch.ones_like(minimum),ok.sum(-1).clamp_max(16)/16.],-1).to(stats)
        top_d,top_j=d.topk(k,dim=-1,largest=False)
        top_ok=torch.isfinite(top_d)
        top_atoms=ids.gather(1,top_j)
        finite_d=top_d.masked_fill(~top_ok,0.)
        flat=top_atoms.flatten();dist=finite_d.flatten()
        flags=torch.stack([dist,(dist<2.).float(),(dist<3.5).float(),(dist<4.5).float(),
            (dist<6.).float(),sc[flat].float(),bb[flat].float()],-1).to(pos)
        token=torch.cat([_rbf(dist,n=int(cfg.atom_site_rbf_n),dmax=dmax).to(pos),flags,
            chemistry[edge_lig[ix]].repeat_interleave(k,0),feat[flat],prior[ix].repeat_interleave(k,0)],-1)
        h=model.atom_site_encoder(token).reshape(len(ix),k,int(cfg.atom_site_dim))
        attn=model.atom_site_attn(h).squeeze(-1)-.20*finite_d.to(h)
        attn=attn.masked_fill(~top_ok,float('-inf'))
        weight=attn.softmax(-1)[...,None]
        pooled=(weight*h).sum(1).to(emb)
        emb[ix]=pooled
        if cfg.use_local_equivariant_atom_site and int(cfg.local_eq_channels)>0:
            unit=F.normalize(atom_pos[top_atoms]-pos[edge_lig[ix],None].float(),dim=-1,eps=1e-6)
            coeff=model.local_eq_coeff(h).float()
            vec=(weight.float()[...,None]*coeff[...,None]*unit[:,:,None]).sum(1)
            norm=vec.square().sum(-1).clamp_min(1e-12).sqrt().to(emb)
        else:norm=emb.new_zeros((len(ix),int(cfg.local_eq_channels)))
        eq[ix]=torch.cat([pooled,norm],-1)
    return stats,emb,eq
