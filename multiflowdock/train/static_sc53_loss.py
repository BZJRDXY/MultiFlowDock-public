"""Post-forward, per-UID SC53 objectives. TARGET never enters site proposals."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from multiflowdock.dynamic_v2.state import build_true_pocket_training_mask
from multiflowdock.models.static_center import center_from_logits
from multiflowdock.data.static_trunk_labels import build_static_endpoint_labels
from .static_pt_v2_loss_adapter import bind_static_heavy_targets
from .static_pocket_recovery_diagnostics import build_static_heavy_pocket_labels, stable_heavy_atom_cdist
from .static_workspace8 import build_static_workspace8_targets
from .static_trunk_losses import _soft_distance_target, _static_pocket_losses


@dataclass
class SiteTargets:
    role: torch.Tensor
    role_known: torch.Tensor
    context: torch.Tensor
    context_known: torch.Tensor
    center: torch.Tensor


@torch.no_grad()
def build_site_targets(inputs, targets):
    if not targets['target_lig_atom_valid'].all():
        raise ValueError('SC53_INCOMPLETE_LIGAND_REFERENCE')
    role = build_true_pocket_training_mask(inputs, targets)
    ri = inputs['prot_atom_res_index'].long()
    heavy = inputs['prot_atom_feat'][:, 11] > .05
    observed = targets['target_prot_atom_valid'].bool()
    total = torch.bincount(ri[heavy], minlength=len(role))
    valid = torch.bincount(ri[heavy & observed], minlength=len(role))
    known = role | ((total > 0) & (valid == total))
    context = role.clone()
    near_unknown = torch.zeros_like(role)
    apo = inputs['prot_atom_pos_apo'].float()
    positive_atoms = heavy & role[ri]
    unknown_atoms = heavy & ~known[ri]
    for start in range(0, len(apo), 256):
        idx = torch.arange(start, min(start+256, len(apo)), device=apo.device)
        idx = idx[heavy[idx]]
        if not len(idx):
            continue
        hit = (stable_heavy_atom_cdist(apo[idx], apo[positive_atoms]) <= 6).any(-1)
        context[ri[idx[hit]]] = True
        if unknown_atoms.any():
            unknown = (stable_heavy_atom_cdist(apo[idx], apo[unknown_atoms]) <= 6).any(-1)
            near_unknown[ri[idx[unknown]]] = True
    context_known = context | (known & ~near_unknown)
    return SiteTargets(role, known, context, context_known, inputs['prot_res_pos'][role].float().mean(0))


def _balanced_probability_bce(probability, truth, known):
    terms = []
    for positive in (True, False):
        mask = known & (truth if positive else ~truth)
        if mask.any():
            p = probability[mask].float().clamp(1e-6, 1-1e-6)
            terms.append(-(p.log() if positive else torch.log1p(-p)).mean())
    return torch.stack(terms).mean() if terms else probability.sum()*0


def _f2(mask, truth, known):
    tp = (mask & truth & known).sum().float()
    fn = (~mask & truth & known).sum().float()
    fp = (mask & ~truth & known).sum().float()
    return 5*tp/(5*tp+4*fn+fp).clamp_min(1)


def site_objectives(result, target):
    predictions = result.candidates
    zero = predictions[0].score*0
    distances = torch.stack([(p.center-target.center).norm() for p in predictions])
    recalls = torch.stack([(p.hypothesis.initial_support & target.role).sum().float()/target.role.sum()
        if not p.hypothesis.global_multicomponent else distances.new_tensor(1.) for p in predictions])
    eligible = recalls >= .8
    with torch.no_grad():
        costs = F.huber_loss(distances/4, torch.zeros_like(distances), reduction='none')
        costs += torch.stack([2-_f2(p.role_mask,target.role,target.role_known)
                              -_f2(p.context_mask,target.context,target.context_known) for p in predictions])
        costs = costs.masked_fill(~eligible, torch.inf)
        matched = torch.nonzero(costs <= costs.min()+1e-6).flatten().tolist()
    role_terms, context_terms, center_terms = [], [], []
    for i in matched:
        p = predictions[i]
        role_terms.append(_balanced_probability_bce(p.role_probability,target.role,target.role_known))
        context_terms.append(_balanced_probability_bce(p.context_probability,target.context,target.context_known))
        if p.valid:
            center_terms.append(F.huber_loss(distances[i]/4,zero,reduction='mean'))
    mean = lambda xs: torch.stack(xs).mean() if xs else zero
    quality = []
    score_values = []
    # Quality is relative to the observed/valid reference support, as are the
    # F2 terms below. Unknown residues are excluded, NOT negative; a partial
    # reference must not disable every candidate's score supervision. This is
    # not certification of full unobserved geometry or docking success.
    quality_known = bool(target.role_known.any() and target.context_known.any()
                         and target.role.any() and target.context.any())
    if quality_known:
        for i,p in enumerate(predictions):
            q = ((-F.huber_loss(distances[i]/4,zero,reduction='mean')).exp()
                *_f2(p.role_mask,target.role,target.role_known)
                *_f2(p.context_mask,target.context,target.context_known)) if p.valid else zero
            quality.append(q.detach())
            score_values.append(p.score)
    score = zero
    pair_count = 0
    if quality:
        q, logits = torch.stack(quality), torch.stack(score_values)
        bce = F.binary_cross_entropy_with_logits(logits,q)
        difference = q[:,None]-q[None,:]
        pairs = difference >= .05
        pair_count = int(pairs.sum())
        rank = F.softplus(-(logits[:,None]-logits[None,:]))[pairs].mean() if pairs.any() else zero
        score = .5*(bce+rank)
    terms = dict(site_score=score,center=mean(center_terms),role=mean(role_terms),context=mean(context_terms))
    stats = dict(candidate_n=len(predictions),matched_n=len(matched),matched_indices=matched,center_loss_n=len(center_terms),
        quality_n=len(quality),score_pair_n=pair_count,role_known_n=int(target.role_known.sum()),
        context_known_n=int(target.context_known.sum()),local_proposal_support_hit=int(bool(eligible[1:].any())),
        abstain=result.abstain,ambiguous=result.ambiguous,
        oracle_candidate_center_error_A=float(distances.min().detach()))
    stats.update(mean_role_fraction=sum(float(p.role_mask.float().mean()) for p in predictions)/len(predictions),
        mean_context_fraction=sum(float(p.context_mask.float().mean()) for p in predictions)/len(predictions),
        full_receptor_context_n=sum(bool(p.context_mask.all()) for p in predictions))
    stats.update(score_reference_scope='observed_valid_residues_only',
        role_reference_fraction=float(target.role_known.float().mean()),
        context_reference_fraction=float(target.context_known.float().mean()))
    return terms, stats


def pair_balanced_distance(parts, endpoint, centers):
    """Each physical atom/residue pair has total weight one, independent of K."""
    logits = torch.cat([x[0] for x in parts])
    li,ri = torch.cat([x[1] for x in parts]),torch.cat([x[2] for x in parts])
    valid = endpoint.ligand_valid[li] & endpoint.residue_valid[ri]
    valid &= torch.isfinite(endpoint.ligand_pos[li]).all(-1) & torch.isfinite(endpoint.residue_pos[ri]).all(-1)
    logits,li,ri = logits[valid].float(),li[valid],ri[valid]
    zero = logits.sum()*0
    if not len(li):
        return zero,dict(pair_n=0,unique_pair_n=0,regions={})
    keys = li*len(endpoint.residue_valid)+ri
    _,inverse,count = keys.unique(return_inverse=True,return_counts=True)
    weight = count[inverse].float().reciprocal()
    distance = (endpoint.ligand_pos[li].float()-endpoint.residue_pos[ri].float()).norm(dim=-1)
    soft,hard = _soft_distance_target(distance,centers)
    ce = -(soft*logits.log_softmax(-1)).sum(-1)
    # Weighted CUDA bincount is explicitly nondeterministic in this runtime.
    # Fixed per-bin reductions preserve the same UID/pair weighting without
    # disabling the exact-resume guard or changing targets.
    counts = torch.stack([weight[hard==i].sum() for i in range(len(centers))])
    frequency = counts/counts.sum().clamp_min(1)
    bin_weight = torch.where(counts > 0,(frequency+1e-3).rsqrt(),0.)
    bin_weight = (bin_weight/((bin_weight*counts).sum()/counts.sum()).clamp_min(1e-6)).clamp(.5,5)
    masks = (distance <= 10,(distance > 10) & (distance <= 20),distance > 20)
    values, region_weights, stats = [],[],{}
    for name,mask,rw in zip(('near','mid','far'),masks,(1.,.5,.25)):
        if mask.any():
            numerator = (ce[mask]*bin_weight[hard[mask]]*weight[mask]).sum()
            denominator = weight[mask].sum()
            values.append(numerator/denominator);region_weights.append(rw)
            expected = (logits[mask].softmax(-1)*centers).sum(-1)
            stats[name] = dict(numerator=float(numerator.detach()),denominator=float(denominator),
                MAE_A=float(((expected-distance[mask]).abs()*weight[mask]).sum().detach()/denominator))
        else:
            stats[name] = dict(numerator=None,denominator=0,MAE_A=None)
    return sum(w*v for w,v in zip(region_weights,values))/sum(region_weights),dict(
        pair_n=len(li),unique_pair_n=len(count),regions=stats)


def _deduplicated_binary(parts, residue_n):
    logits,truth,valid,keys = (torch.cat([p[i] for p in parts]) for i in range(4))
    logits,truth,keys = logits[valid].float(),truth[valid],keys[valid]
    if not len(keys):
        return (logits.sum()*0,logits.sum()*0),dict(positive_n=0.,negative_n=0.)
    _,inverse,counts = keys.unique(return_inverse=True,return_counts=True)
    weights = counts[inverse].float().reciprocal()
    terms,stats = [],{}
    for positive in (True,False):
        mask = truth if positive else ~truth
        denominator = weights[mask].sum()
        n = (F.softplus(-logits[mask] if positive else logits[mask])*weights[mask]).sum()
        terms.append(n/denominator.clamp_min(1))
        stats['positive_n' if positive else 'negative_n'] = float(denominator)
    return tuple(terms),stats


def auxiliary_objectives(result, legacy, inputs, targets, cfg, teacher=None):
    return static_auxiliary_objectives([p.output for p in result.candidates],
                                      legacy, inputs, targets, cfg, teacher=teacher)


def static_auxiliary_objectives(outputs, legacy, inputs, targets, cfg, teacher=None,
                                global_objective=None, retrieval_objective=None):
    """Shared legacy objectives; also usable by a single-region Trunk."""
    batch = bind_static_heavy_targets(legacy,inputs,targets,complete_heavy_residues_only=True)
    endpoint = build_static_endpoint_labels(batch,device=inputs['prot_res_pos'].device)
    if endpoint is None or not endpoint.valid:
        raise ValueError('SC53_STATIC_ENDPOINT_UNAVAILABLE')
    first = outputs[0]
    eligible = endpoint.ligand_complex_valid & endpoint.same_frame_contract_valid
    labels = build_static_heavy_pocket_labels(batch=batch,endpoint=endpoint,complex_eligible=eligible,
        positive_cutoff=float(getattr(cfg,'static_pocket_positive_cutoff',6.)),
        core_cutoff=float(getattr(cfg,'static_pocket_core_cutoff',4.5)),
        far_cutoff=float(getattr(cfg,'static_pocket_far_cutoff',10.)))
    centers = first.global_distance_bin_centers
    global_loss,global_stats = (global_objective if global_objective is not None else
        pair_balanced_distance([(first.global_distance_logits,
        first.global_edge_lig_index,first.global_edge_res_index)],endpoint,centers))
    pf_loss,pf_stats = pair_balanced_distance([(o.pairformer_distance_logits,
        o.pairformer_edge_lig_index,o.pairformer_edge_res_index) for o in outputs],endpoint,centers)
    sparse_loss,sparse_stats = pair_balanced_distance([(o.selected_global_distance_logits,
        o.edge_lig_index,o.edge_res_index) for o in outputs],endpoint,centers)
    retrieval = (retrieval_objective if retrieval_objective is not None else
        _static_pocket_losses(static=first,endpoint=endpoint,labels=labels,
        complex_weights=torch.ones_like(endpoint.ligand_complex_valid,dtype=torch.float),cfg=cfg)[0])
    pair_parts,res_parts = [],[]
    for o in outputs:
        ws = build_static_workspace8_targets(static=o,batch=batch,endpoint=endpoint,
            heavy_labels=labels,complex_eligible=eligible,cutoff=8.)
        pair_parts.append((o.workspace8_pair_logits,ws.pair_target,ws.pair_target_valid,
            o.pairformer_edge_lig_index*len(labels.mapped_mask)+o.pairformer_edge_res_index))
        keep = o.broad_res_mask
        res_parts.append((o.workspace8_residue_logits[keep],ws.residue_target[keep],ws.residue_target_valid[keep],
                          torch.nonzero(keep).flatten()))
    pair_terms,pair_stats = _deduplicated_binary(pair_parts,len(labels.mapped_mask))
    res_terms,res_stats = _deduplicated_binary(res_parts,len(labels.mapped_mask))
    preservation = first.global_distance_logits.sum()*0
    if teacher is not None:
        li,ri = first.global_edge_lig_index,first.global_edge_res_index
        distance = (endpoint.ligand_pos[li]-endpoint.residue_pos[ri]).norm(dim=-1)
        teacher_prob = teacher.global_distance_logits.float().softmax(-1).detach()
        error = ((teacher_prob*centers).sum(-1)-distance).abs()
        good = endpoint.ligand_valid[li] & endpoint.residue_valid[ri] & (distance <= 10) & (error <= 1)
        if good.any():
            preservation = F.kl_div(first.global_distance_logits[good].float().log_softmax(-1),
                                    teacher_prob[good],reduction='batchmean')
    terms = dict(distance=.5*(global_loss+.25*pf_loss+.05*sparse_loss),
        retrieval=.02*retrieval,workspace8=.01*.25*sum(pair_terms+res_terms),near_preservation=.1*preservation)
    stats = dict(global_distance=global_stats,pf_distance=pf_stats,sparse_distance=sparse_stats,
                 workspace_pair=pair_stats,workspace_residue=res_stats)
    return terms,stats


def interface_preservation(result, target, teacher, positions, matched_indices):
    """Protect only parent interfaces supported by the authoritative reference."""
    zero=result.candidates[0].score*0
    with torch.no_grad():
        teacher_center=center_from_logits(teacher.center_logits_res,positions,
            torch.zeros(len(positions),device=positions.device,dtype=torch.long),1)[0]
        coverage=(teacher.broad_res_mask & target.role).sum().float()/target.role.sum()
        qualified=bool((teacher_center-target.center).norm()<=2 and coverage>=.95)
        correct=(teacher.broad_res_mask==target.role)&target.role_known
        soft=teacher.final_pocket_logits_res.float().sigmoid().detach()
    if not qualified:
        return dict(center_preservation=zero,role_preservation=zero),dict(parent_interface_qualified=False)
    center_terms,role_terms=[],[]
    for i in matched_indices:
        p=result.candidates[i]
        if p.valid:
            center_terms.append(F.huber_loss((p.center-teacher_center).norm()/4,zero,reduction='mean'))
        if correct.any():
            role_terms.append(F.binary_cross_entropy(p.role_probability[correct].clamp(1e-6,1-1e-6),soft[correct]))
    mean=lambda values:torch.stack(values).mean() if values else zero
    return dict(center_preservation=.1*mean(center_terms),role_preservation=.1*mean(role_terms)),dict(
        parent_interface_qualified=True,parent_interface_center_n=len(center_terms),
        parent_interface_role_n=int(correct.sum()))
