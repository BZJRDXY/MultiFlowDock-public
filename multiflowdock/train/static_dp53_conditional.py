"""Reference-set Global supervision and one coherent post-seed local target.

Only certified sample/build pairs may provide an input-derived permutation.
No loss selects or retries a forward seed, workspace, edge or model call.
"""
import copy
import torch

from .static_dp53 import (build_pocket_targets, PocketTargets, balanced_bce,
                         center_distance_loss, pocket_objectives)
from .static_sc53_loss import pair_balanced_distance, static_auxiliary_objectives

OBJECTIVE_ID = 'dp53-conditional-reference-set-v1'


def reference_targets(target, permutation, positions):
    if permutation is None:
        return [target]
    p = permutation.long()
    arange = torch.arange(len(positions), device=p.device)
    if p.shape != arange.shape or not torch.equal(p.sort().values, arange) or not torch.equal(p[p], arange):
        raise ValueError('CONDITIONAL_INVALID_INVOLUTION')
    other = target.pocket[p]
    if not bool(other.any()) or bool((other & target.pocket).any()):
        raise ValueError('CONDITIONAL_REFERENCES_MUST_BE_NONEMPTY_DISJOINT_INSTANCES')
    return [target, PocketTargets(other, target.known[p], positions[other].float().mean(0))]


@torch.no_grad()
def choose_reference(references, positions, seed):
    if len(references) == 1:
        return 0
    membership = [bool(t.pocket[seed]) for t in references]
    if sum(membership) == 1:
        return membership.index(True)
    distances = torch.stack([(positions[seed]-t.center).float().norm() for t in references])
    # A seed exactly between indistinguishable instances has no conditional
    # target: do not silently impose one arbitrary side's contradictory label.
    if abs(float(distances[0]-distances[1])) <= 1e-4:
        return None
    return int(distances.argmin())


def reference_output(output, permutation):
    """Loss-only index change, not a forward permutation or target mutation.

For reference k=1, predicted pair (lig,j) is scored against original (lig,pi[j]).
Dense residue vectors are moved into that same original-reference coordinate
indexing. Pair rows/logits remain aligned with their remapped indices.
"""
    if permutation is None:
        return output
    view = copy.copy(output)
    for name in ('global_edge_res_index', 'pairformer_edge_res_index', 'edge_res_index',
                 'final_broad_edge_res_index'):
        value = getattr(output, name, None)
        if value is not None:
            setattr(view, name, permutation[value])
    for name in ('s_res', 'route_logits_res', 'global_route_logits_res',
                 'local_pocket_logits_res', 'final_pocket_logits_res', 'pocket_logits_res',
                 'broad_res_mask', 'workspace8_residue_logits', 'workspace8_residue_shadow_keep',
                 'center_features_res', 'center_logits_res', 'global_summary_res'):
        value = getattr(output, name, None)
        if value is not None:
            setattr(view, name, value[permutation])
    return view


def loss_for(result, inputs, targets, weights, *, legacy=None, cfg=None):
    from .static_pt_v2_loss_adapter import bind_static_heavy_targets
    from multiflowdock.data.static_trunk_labels import build_static_endpoint_labels
    if legacy is None:
        raise ValueError('CONDITIONAL_ENDPOINT_REQUIRED')
    original = build_pocket_targets(inputs, targets)
    permutation = result.instance_permutation
    refs = reference_targets(original, permutation, inputs['prot_res_pos'])
    selected = choose_reference(refs, inputs['prot_res_pos'], result.seed_index)
    target = refs[selected] if selected is not None else original
    terms, stats = pocket_objectives(result, target)
    zero = result.pocket_logits.sum()*0
    terms['center'] = center_distance_loss(result.soft_center, target.center)
    if selected is None:
        terms = {k: zero for k in terms}
    stats.update(reference_index=selected, reference_count=len(refs),
        conditional_target_available=selected is not None,
        strict_original_center_error_A=(float((result.center-original.center).norm()) if result.valid else None),
        soft_center_error_A=(float((result.soft_center-target.center).norm().detach()) if selected is not None else None),
        center_loss_available=selected is not None and not result.global_only,
        center_readout='hard_P_mean', global_target='equal_weight_reference_losses_no_coordinate_average')
    if selected is None:
        for key in ('center_error_A', 'target_residues', 'known_residues',
                    'true_positive', 'false_positive', 'false_negative'):
            stats[key] = None
    batch = bind_static_heavy_targets(legacy, inputs, targets, complete_heavy_residues_only=True)
    endpoint = build_static_endpoint_labels(batch, device=inputs['prot_res_pos'].device)
    if endpoint is None or not endpoint.valid:
        raise ValueError('CONDITIONAL_ENDPOINT_UNAVAILABLE')
    o = result.static
    views = [o] if permutation is None else [o, reference_output(o, permutation)]
    distances = [pair_balanced_distance([(v.global_distance_logits, v.global_edge_lig_index,
        v.global_edge_res_index)], endpoint, o.global_distance_bin_centers) for v in views]
    global_loss = torch.stack([d[0] for d in distances]).mean()
    global_stats = dict(reference_count=len(refs), reference_metrics=[d[1] for d in distances])
    union = torch.stack([t.pocket for t in refs]).any(0)
    known = union | torch.stack([t.known for t in refs]).all(0)
    retrieval = balanced_bce(o.global_route_logits_res, union, known)
    if result.global_only:
        terms = dict(initial_pocket=terms['initial_pocket'], global_distance=.5*global_loss,
                     global_retrieval=.02*retrieval)
        total = weights.initial_pocket*terms['initial_pocket']+weights.auxiliary*(.5*global_loss+.02*retrieval)
        auxiliary = dict(global_distance=global_stats)
        stats.update(phase='global', center_loss_available=False)
    else:
        total = sum(getattr(weights, k)*v for k,v in terms.items())
        if selected is None:
            aux = dict(distance=.5*global_loss, retrieval=.02*retrieval)
            auxiliary = dict(global_distance=global_stats, local_targets_available=False)
        else:
            aux, auxiliary = static_auxiliary_objectives([views[selected]], legacy, inputs, targets, cfg,
                global_objective=(global_loss, global_stats), retrieval_objective=retrieval)
        total = total+weights.auxiliary*sum(aux.values())
        terms.update({'aux_'+k: v for k,v in aux.items()})
    if not torch.isfinite(total):
        raise ValueError('CONDITIONAL_NONFINITE_LOSS')
    return total, terms, stats, auxiliary
