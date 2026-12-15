"""Protein-aware terminal quality extension; the v1 pose scorer stays intact.

References, targets, candidate source and noise time never enter this forward.
Legacy ranking uses detached summaries. The opt-in fusion protocol preserves
the live quality/context graph so ranking can adapt the selected backend.
"""
from dataclasses import asdict, dataclass

import torch
from torch import nn
import torch.nn.functional as F

from .terminal_pose_quality import (
    PoseQualityConfig, ProteinGeometryBlock, TerminalPoseQualityScorer,
    pad_features, _MLP, _rbf, _dihedral_angle, scatter_mean,
)

SCHEMA = "terminal_complex_quality_structure_v2"
BB_BOUNDARIES = (.5, 1., 2., 4., 8.)
FUSION_PROTOCOL = 'learned_joint_fusion_v3'


@dataclass
class ComplexQualityConfig:
    protein_width: int = 256
    protein_ffn: int = 640
    protein_layers: int = 3
    protein_neighbors: int = 16
    dropout: float = .05
    rank_correction_cap: float = .5
    conditioning: str = 'none'
    rank_protocol: str = 'legacy_tanh_v1'


def backbone_geometry(xyz, index, atom_valid):
    """N/CA/C frames and invariant lengths; incomplete frames are explicit."""
    safe = index.clamp_min(0)
    finite = torch.isfinite(xyz).all(-1)
    points = torch.nan_to_num(xyz)[safe]
    n, ca, c = points.unbind(1)
    first = c-ca
    second = n-ca
    lengths = torch.stack((first.norm(dim=-1), second.norm(dim=-1),
                           (n-c).norm(dim=-1)), -1)
    a = F.normalize(first, dim=-1)
    b = second-(second*a).sum(-1, keepdim=True)*a
    good = ((index >= 0).all(-1) & (atom_valid & finite)[safe].all(-1)
            & (lengths[:, :2] > 1e-5).all(-1) & (b.norm(dim=-1) > 1e-5))
    b = F.normalize(b, dim=-1)
    frame = torch.stack((a, b, torch.cross(a, b, dim=-1)), -1)
    return points, frame, lengths, good


def chi_geometry(xyz, quads, atom_valid, input_valid):
    if not len(quads):
        return xyz.new_empty(0), torch.empty(0, dtype=torch.bool, device=xyz.device)
    finite = torch.isfinite(xyz).all(-1)
    clean = torch.nan_to_num(xyz)
    p = clean[quads]
    good = ((atom_valid & finite)[quads].all(-1) & input_valid.bool()
            & (torch.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 1], dim=-1).norm(dim=-1)>1e-5)
            & (torch.cross(p[:, 2]-p[:, 1], p[:, 3]-p[:, 2], dim=-1).norm(dim=-1)>1e-5))
    return torch.where(good, _dihedral_angle(clean, quads), 0.), good


def sparse_protein_edges(current, apo, valid, topology, neighbors):
    """Bounded-memory apo/current KNN plus actual INPUT residue topology."""
    ids = valid.nonzero().flatten()
    parts = [topology[:, valid[topology[0]] & valid[topology[1]]]]
    if len(ids)>1:
        k=min(neighbors+1, len(ids))
        for xyz in (current, apo):
            for start in range(0, len(ids), 128):
                source=ids[start:start+128]
                distances=torch.cdist(xyz[source], xyz[ids])
                j=distances.topk(k, largest=False).indices
                a=source[:, None].expand_as(j).reshape(-1)
                b=ids[j.reshape(-1)]
                parts.append(torch.stack((a[a!=b], b[a!=b])))
    edges=torch.cat(parts, 1)
    if edges.numel():
        keys=edges[0]*len(current)+edges[1]
        keys=torch.unique(keys, sorted=True)
        edges=torch.stack((keys//len(current), keys%len(current)))
    return edges


class TerminalComplexQualityScorer(nn.Module):
    def __init__(self, cfg=None, pose_cfg=None):
        super().__init__()
        self.cfg=cfg or ComplexQualityConfig()
        self.pose_cfg=pose_cfg or PoseQualityConfig()
        self.pose=TerminalPoseQualityScorer(self.pose_cfg)
        c,w=self.cfg,self.cfg.protein_width
        if c.rank_protocol not in ('legacy_tanh_v1', 'normalized_softsign_margin_v2', FUSION_PROTOCOL):
            raise ValueError('UNKNOWN_COMPLEX_RANK_PROTOCOL')
        # Reuse the trained atom/bond encoders; add a small residual graph.
        self.protein_projection=nn.Linear(self.pose_cfg.width, w)
        self.apo_adapter=_MLP(22, c.protein_ffn, w, depth=2)
        self.protein_global=nn.ModuleList(
            ProteinGeometryBlock(w, c.protein_ffn, c.dropout) for _ in range(c.protein_layers))
        self.backbone_head=_MLP(w, 256, 6, depth=2)
        self.chi_head=_MLP(w+6, 256, 1, depth=2)
        self.rank_head=_MLP(3*w+8, 256, 1, depth=2)
        nn.init.zeros_(self.rank_head.net[-1].weight)
        nn.init.zeros_(self.rank_head.net[-1].bias)
        if c.rank_protocol == FUSION_PROTOCOL:
            self.fusion_head = nn.Sequential(nn.Linear(3*w+8,128),nn.SiLU(),nn.Linear(128,1))
            self.fusion_alpha = nn.Parameter(torch.ones(()))
            self.fusion_beta = nn.Parameter(torch.ones(()))
            nn.init.zeros_(self.fusion_head[-1].weight)
            nn.init.zeros_(self.fusion_head[-1].bias)
        if c.conditioning not in ('none','static','static_interaction'):
            raise ValueError('UNKNOWN_PROTEIN_CONDITIONING')
        if c.conditioning != 'none':
            # Both ablations have identical added parameter shapes. Zero residual
            # initialization preserves the unconditioned prediction at migration.
            self.static_condition = nn.Linear(512,w)
            self.interaction_condition = nn.Linear(self.pose_cfg.width,w)
            for adapter in (self.static_condition,self.interaction_condition):
                nn.init.zeros_(adapter.weight); nn.init.zeros_(adapter.bias)

    def migrate_pose(self, component):
        from .terminal_pose_quality import SCHEMA as POSE_SCHEMA
        if component['schema'] != POSE_SCHEMA:
            raise ValueError('COMPLEX_MIGRATION_REQUIRES_V1_POSE')
        if component['config']['cfg'] != asdict(self.pose_cfg):
            raise ValueError('COMPLEX_MIGRATION_POSE_ARCHITECTURE_CHANGED')
        self.pose.load_state_dict(component['model'], strict=True)
        return {'loaded_pose_parameters':sum(p.numel() for p in self.pose.parameters()),
                'new_parameters':sum(p.numel() for name,p in self.named_parameters()
                                     if not name.startswith('pose.'))}

    def rank_readout(self, features, base_logit):
        """Detached INPUT/candidate summaries; reference labels never enter here.

        Legacy checkpoints keep their original behavior. The v2 readout bounds
        embedding scales and uses softsign's polynomial tail; its loss has a
        finite margin and an explicit raw-output penalty.
        """
        live=self.cfg.rank_protocol == FUSION_PROTOCOL
        if not live:
            features=features.detach()
        if self.cfg.rank_protocol in ('normalized_softsign_margin_v2', FUSION_PROTOCOL):
            width=self.cfg.protein_width
            blocks=features[..., :3*width].reshape(*features.shape[:-1],3,width)
            blocks=F.layer_norm(blocks,(width,)).flatten(-2)
            features=torch.cat((blocks,features[...,3*width:]),-1)
        raw=self.rank_head(features).float().flatten()
        bounded=(F.softsign(raw) if self.cfg.rank_protocol in ('normalized_softsign_margin_v2', FUSION_PROTOCOL)
                 else raw.tanh())
        correction=self.cfg.rank_correction_cap*bounded
        base=base_logit.flatten() if live else base_logit.detach().flatten()
        result=dict(joint_score=base+correction,
                    rank_base_logit=base,rank_raw=raw,
                    rank_correction=correction,
                    rank_feature_rms=features.float().square().mean().sqrt().detach())
        if live:
            residual=self.fusion_head(features).float().flatten()
            result.update(joint_score=self.fusion_alpha*base+self.fusion_beta*correction+residual,
                          fusion_raw=residual,fusion_alpha=self.fusion_alpha,
                          fusion_beta=self.fusion_beta)
        return result

    def migrate_complex(self, component):
        """Strict existing weights, with only the zero-initialized fusion added.

        This is weights-only migration. Optimizer/RNG/counters belong to a new
        run; existing fusion checkpoints load strictly without reinitializing.
        """
        if component['schema'] != SCHEMA:
            raise ValueError('COMPLEX_MIGRATION_SCHEMA_MISMATCH')
        saved=component['config']
        if saved['pose_cfg'] != asdict(self.pose_cfg):
            raise ValueError('COMPLEX_MIGRATION_POSE_ARCHITECTURE_CHANGED')
        before=ComplexQualityConfig(**saved['cfg'])
        comparable=asdict(before);requested=asdict(self.cfg)
        old_protocol=comparable.pop('rank_protocol');new_protocol=requested.pop('rank_protocol')
        if comparable != requested:
            raise ValueError('COMPLEX_MIGRATION_ARCHITECTURE_CHANGED')
        adding=old_protocol=='normalized_softsign_margin_v2' and new_protocol==FUSION_PROTOCOL
        if not adding and old_protocol!=new_protocol:
            raise ValueError('COMPLEX_MIGRATION_PROTOCOL_NOT_SUPPORTED')
        state=component['model']; own=self.state_dict()
        expected={k for k in own if k.startswith('fusion_')} if adding else set()
        if set(own)-set(state)!=expected or set(state)-set(own):
            raise ValueError('COMPLEX_MIGRATION_STATE_KEYS_MISMATCH')
        for key,value in state.items():
            if own[key].shape != value.shape:
                raise ValueError('COMPLEX_MIGRATION_STATE_SHAPE:'+key)
        self.load_state_dict(state,strict=not adding)
        if adding:
            nn.init.zeros_(self.fusion_head[-1].weight)
            nn.init.zeros_(self.fusion_head[-1].bias)
            with torch.no_grad():
                self.fusion_alpha.fill_(1.); self.fusion_beta.fill_(1.)
        return dict(migration='weights_only_zero_fusion' if adding else 'strict_weights_only',
                    source_protocol=old_protocol,target_protocol=new_protocol,
                    added_parameter_count=sum(p.numel() for n,p in self.named_parameters()
                                              if adding and n.startswith('fusion_')),
                    optimizer_restored=False)

    def forward(self, static, *, apo_prot_atom_pos, protein_bb_index,
                prot_chi_quad, prot_chi_res_index, prot_chi_period_rad,
                prot_chi_input_valid, prot_chi_order, prot_res_edge_index,
                prot_res_frame_input_valid, prot_res_frame_action_valid,
                fixed_region_mask, **pose_kwargs):
        out=self.pose(static, return_context=self.cfg.conditioning=='static_interaction', **pose_kwargs)
        xyz=pose_kwargs['candidate_prot_atom_pos'].float()
        valid=pose_kwargs['prot_atom_valid'].bool()
        apo=apo_prot_atom_pos.float()
        ri=pose_kwargs['prot_atom_res_index'].long()
        rp=pose_kwargs['candidate_res_pos'].float()
        nr=len(rp)
        input_valid=torch.isfinite(apo).all(-1)
        bp,br,bl,bv=backbone_geometry(xyz,protein_bb_index,valid)
        ap,ar,al,av=backbone_geometry(apo,protein_bb_index,input_valid)
        bb_valid=bv & av
        # Row vectors expressed in the apo frame; common rigid transforms cancel.
        displacement=torch.einsum('ni,nij->nj', bp[:,1]-ap[:,1], ar)/5.
        relative=torch.matmul(ar.transpose(-1,-2), br).flatten(1)
        f=torch.cat((displacement,relative,bl/3.,(bl-al),bb_valid[:,None].float()),-1)
        f=torch.where(bb_valid[:,None],f,0.)
        theta,cv=chi_geometry(xyz,prot_chi_quad,valid,prot_chi_input_valid)
        at,acv=chi_geometry(apo,prot_chi_quad,input_valid,prot_chi_input_valid)
        chi_valid=cv & acv
        phase=(theta-at)*2*torch.pi/prot_chi_period_rad
        chi_feat=scatter_mean(torch.stack((phase.sin(),phase.cos(),chi_valid.float()),-1)
                             *chi_valid[:,None],prot_chi_res_index,nr)
        f=torch.cat((f,chi_feat),-1)
        pv=valid.nonzero().flatten()
        radial=(xyz[pv]-rp[ri[pv]]).norm(dim=-1)
        atom_feat=torch.cat((pad_features(pose_kwargs['prot_atom_feat'][pv],32),
            _rbf(radial,n=16,dmax=8),pose_kwargs['prot_atom_is_sidechain'][pv,None].float(),
            pose_kwargs['prot_atom_is_backbone'][pv,None].float()),-1)
        res=scatter_mean(self.pose.protein_atom_encoder(atom_feat),ri[pv],nr)
        ba,bb=pose_kwargs['prot_atom_bond_index'].long()
        bm=valid[ba]&valid[bb]
        distances=(xyz[ba[bm]]-xyz[bb[bm]]).norm(dim=-1)
        res=res+scatter_mean(self.pose.protein_bond_encoder(_rbf(distances,n=24,dmax=5)),ri[ba[bm]],nr)
        h=self.protein_projection(res)+self.apo_adapter(f)
        if self.cfg.conditioning != 'none':
            prior=torch.cat((static.s_res.detach().float(),
                static.s_lig.detach().float().mean(0).expand(nr,-1)), -1)
            h=h+self.static_condition(F.layer_norm(prior,(512,)))
        if self.cfg.conditioning == 'static_interaction':
            context=out.pop('residue_interaction_context').float()
            if self.cfg.rank_protocol != FUSION_PROTOCOL:
                context=context.detach()
            h=h+self.interaction_condition(F.layer_norm(context,(self.pose_cfg.width,)))
        res_valid=pose_kwargs['candidate_res_valid'].bool()
        apo_ca=ap[:,1]
        edges=sparse_protein_edges(rp,apo_ca,res_valid & av,prot_res_edge_index,
                                  self.cfg.protein_neighbors)
        a,b=edges
        geometry=torch.cat((_rbf((rp[a]-rp[b]).norm(dim=-1),n=12,dmax=20),
                            _rbf((apo_ca[a]-apo_ca[b]).norm(dim=-1),n=12,dmax=20)), -1)
        for block in self.protein_global:
            h=block(h,edges,geometry)
        bb_logits=self.backbone_head(h).float()
        bb_quality=bb_logits.softmax(-1)[:,:3].sum(-1)
        chi_extra=torch.stack((theta.sin(),theta.cos(),phase.sin(),phase.cos(),
                              prot_chi_order.float()/4.,chi_valid.float()), -1)
        chi_error=self.chi_head(torch.cat((h[prot_chi_res_index],chi_extra),-1)).float().sigmoid().flatten()
        regions={'binding':fixed_region_mask.bool(),
                 'frame_context':prot_res_frame_input_valid.bool(),
                 'action':prot_res_frame_action_valid.bool(),
                 'global':torch.ones(nr,dtype=torch.bool,device=xyz.device)}
        summaries={}
        pools=[]
        for name in ('binding','frame_context','global'):
            region=regions[name]&res_valid
            pools.append(h[region].mean(0) if region.any() else h.sum(0)*0.)
        for name, region in regions.items():
            bm=region&bb_valid
            cm=region[prot_chi_res_index]&chi_valid
            summaries[name]={'backbone_quality':bb_quality[bm].mean() if bm.any() else None,
                             'chi_quality':(1-chi_error[cm]).mean() if cm.any() else None,
                             'backbone_n':int(bm.sum()),'chi_n':int(cm.sum())}
        def value(name,key):
            v=summaries[name][key]
            return v if v is not None else h.new_zeros(())
        stats=torch.stack((out['pose_score'].reshape(()),out['interface_quality'].reshape(()),
            value('binding','backbone_quality'),value('binding','chi_quality'),
            value('frame_context','backbone_quality'),value('frame_context','chi_quality'),
            value('global','backbone_quality'),value('global','chi_quality')))
        rank_features=torch.cat((*pools,stats))[None]
        pose_score=out['pose_score']
        if self.cfg.rank_protocol != FUSION_PROTOCOL:
            rank_features=rank_features.detach(); pose_score=pose_score.detach()
        base_logit=torch.logit(pose_score.clamp(1e-6,1-1e-6))
        rank=self.rank_readout(rank_features,base_logit)
        out.update(backbone_logits=bb_logits,backbone_quality_per_residue=bb_quality,
                   chi_error_fraction=chi_error,backbone_input_valid=bb_valid,
                   chi_input_valid=chi_valid,protein_summary=summaries,**rank,
                   fixed_region_mask=fixed_region_mask.bool(),
                   frame_action_mask=prot_res_frame_action_valid.bool(),chi_res_index=prot_chi_res_index)
        return out


def complex_quality_loss(out, labels, *, bb_weight=.25, chi_weight=.25):
    from .terminal_pose_quality import pose_quality_loss
    device=out['rmsd_bin_logits'].device
    base, parts=pose_quality_loss(out,torch.tensor([labels['bin']],device=device),
                                torch.tensor([labels['interface_quality']],device=device))
    bm=labels['backbone_mask'].to(device)
    cm=labels['chi_mask'].to(device)
    # INPUT-defined weighting keeps far-away residues from diluting the binding
    # region, without using holo motion or target completeness to select forward.
    weight=torch.where(out['frame_action_mask'],2.,1.)
    weight=torch.where(out['fixed_region_mask'],4.,weight)
    bb=(F.cross_entropy(out['backbone_logits'][bm],labels['backbone_bin'].to(device)[bm],reduction='none')
        .mul(weight[bm]).sum()/weight[bm].sum() if bm.any() else out['backbone_logits'].sum()*0.)
    cw=weight[out['chi_res_index']][cm]
    chi=(F.smooth_l1_loss(out['chi_error_fraction'][cm],labels['chi_error_fraction'].to(device)[cm],reduction='none')
         .mul(cw).sum()/cw.sum() if cm.any() else out['chi_error_fraction'].sum()*0.)
    parts.update(backbone_ce=bb.detach(),chi_huber=chi.detach(),
                 backbone_n=int(bm.sum()),chi_n=int(cm.sum()))
    return base+bb_weight*bb+chi_weight*chi,parts


def ranking_loss(outputs, preferences, *, protocol='legacy_tanh_v1', cap=.5,
                 margin=.2, raw_penalty=.01, return_parts=False):
    scores=torch.cat([out['joint_score'] for out in outputs])
    zero=scores.sum()*0.
    parts=dict(rank_pairs=len(preferences),rank_reachable_pairs=0,
               rank_active_pairs=0,rank_unreachable_pairs=0)
    if protocol == 'legacy_tanh_v1':
        if not preferences:
            loss=zero
        else:
            good,bad=torch.tensor(preferences,device=scores.device).T
            loss=F.softplus(scores[bad]-scores[good]).mean()
        return (loss,parts) if return_parts else loss
    if protocol not in ('normalized_softsign_margin_v2', FUSION_PROTOCOL) or cap<=0 or margin<=0 or raw_penalty<0:
        raise ValueError('INVALID_COMPLEX_RANK_LOSS_PROTOCOL')
    raw=torch.cat([out['rank_raw'] for out in outputs])
    base=torch.cat([out['rank_base_logit'] for out in outputs])
    pair=zero
    if preferences:
        good,bad=torch.tensor(preferences,device=scores.device).T
        # Count impossible preferences rather than drive a bounded residual to
        # infinity. Every PT and its protein/ligand point supervision is kept.
        reachable=(torch.ones_like(good,dtype=torch.bool) if protocol==FUSION_PROTOCOL
                   else base[good]-base[bad]+2*cap>margin)
        parts['rank_reachable_pairs']=int(reachable.sum())
        parts['rank_unreachable_pairs']=int((~reachable).sum())
        gap=scores[good[reachable]]-scores[bad[reachable]]
        parts['rank_active_pairs']=int((gap<margin).sum())
        if gap.numel():
            pair=F.relu(margin-gap).mean()
    if protocol == FUSION_PROTOCOL:
        fusion=torch.cat([out['fusion_raw'] for out in outputs])
        # Alpha/beta are shared scalars, regularized once per candidate group.
        alpha,beta=outputs[0]['fusion_alpha'],outputs[0]['fusion_beta']
        regularizer=fusion.square().mean()+(alpha-1).square()+(beta-1).square()
        parts.update(fusion_alpha=alpha.detach(),fusion_beta=beta.detach(),
                     fusion_raw_abs_max=fusion.detach().abs().max())
    else:
        regularizer=raw.square().mean()
    loss=pair+raw_penalty*regularizer
    parts.update(rank_pair_loss=pair.detach(),rank_raw_penalty=regularizer.detach(),
                 rank_raw_abs_max=raw.detach().abs().max())
    return (loss,parts) if return_parts else loss


def migrate_complex(component, *, rank_protocol=None):
    """Construct a scorer and return its weights-only migration receipt."""
    config=dict(component['config']['cfg'])
    if rank_protocol is not None:
        config['rank_protocol']=rank_protocol
    model=TerminalComplexQualityScorer(ComplexQualityConfig(**config),
                                      PoseQualityConfig(**component['config']['pose_cfg']))
    return model,model.migrate_complex(component)


def backbone_pair_loss(outputs, labels):
    """K4 same-ligand P1/P2 ordering; reference masks are loss-only.

    Supplements point CE without changing its classes, forward, or parameter
    shapes. Ordinal-bin and 2A-threshold preferences are supervised separately;
    equal labels supply no fabricated order. Uses the existing softplus pair
    cost rather than adding a new ranking network.
    """
    if len(outputs)!=4 or len(labels)!=4:
        raise ValueError('BACKBONE_PAIR_REQUIRES_CROSSED_K4')
    zero=outputs[0]['backbone_logits'].sum()*0.
    losses={'bin':[], 'under2':[]};weights={'bin':[], 'under2':[]}
    for i,j in ((0,2),(1,3)):
        a,b=outputs[i],outputs[j];device=a['backbone_logits'].device
        mask=labels[i]['backbone_mask'].to(device)&labels[j]['backbone_mask'].to(device)
        weight=torch.where(a['frame_action_mask'],2.,1.)
        weight=torch.where(a['fixed_region_mask'],4.,weight)
        ba=labels[i]['backbone_bin'].to(device);bb=labels[j]['backbone_bin'].to(device)
        difference=ba-bb;active=mask&(difference!=0)
        bins=torch.arange(6,device=device,dtype=torch.float32)
        ea=a['backbone_logits'].softmax(-1)@bins;eb=b['backbone_logits'].softmax(-1)@bins
        losses['bin'].append(F.softplus(-difference[active].float().sign()*(ea-eb)[active]))
        weights['bin'].append(weight[active])
        good_a=labels[i]['backbone_error_a'].to(device)<2
        good_b=labels[j]['backbone_error_a'].to(device)<2
        active=mask&(good_a!=good_b)
        def log_odds(o):
            z=o['backbone_logits']
            return z[:,:3].logsumexp(-1)-z[:,3:].logsumexp(-1)
        direction=good_a.float()-good_b.float()
        losses['under2'].append(F.softplus(-direction[active]*(log_odds(a)-log_odds(b))[active]))
        weights['under2'].append(weight[active])
    parts={};terms=[]
    for name in losses:
        value=torch.cat(losses[name]);weight=torch.cat(weights[name])
        term=(value*weight).sum()/weight.sum() if len(value) else zero
        if len(value):terms.append(term)
        parts['bb_pair_'+name]=term.detach();parts['bb_pair_'+name+'_n']=len(value)
    return (torch.stack(terms).mean() if terms else zero),parts
