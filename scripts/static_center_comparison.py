"""Experimental center extraction only; no targets, routing or Dynamic changes."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def prediction_centers(res_pos, broad_mask, workspace8_logits):
    x = res_pos.detach().double()
    mask = broad_mask.detach().bool()
    if x.ndim != 2 or x.shape[1] != 3 or mask.shape != x.shape[:1]:
        raise ValueError('CENTER_INPUT_SHAPE')
    if workspace8_logits.shape != mask.shape or not mask.any():
        raise ValueError('CENTER_SCORE_SHAPE_OR_EMPTY_BROAD')
    logits = workspace8_logits.detach().double()[mask]
    if not torch.isfinite(x).all() or not torch.isfinite(logits).all():
        raise ValueError('CENTER_NONFINITE_INPUT')
    points = x[mask]
    # Common scaling preserves sigmoid-relative weights and avoids underflow.
    logw = F.logsigmoid(logits)
    w = (logw - logw.max()).exp()
    kernel = (-(points[:, None] - points[None, :]).square().sum(-1) / (2 * 8.0**2)).exp()
    mass = kernel @ w
    mode = mass.argmax()  # deterministic first index for exact ties
    local_w = kernel[mode] * w
    return {'broad_mean': points.mean(0),
            'workspace8_spatial_mode_v1': (local_w[:, None] * points).sum(0) / local_w.sum()}


def score_centers(centers, ligand, oracle_center):
    ligand = ligand.double()
    oracle_center = oracle_center.double()
    return {name: {'centroid_a': float((c - ligand.mean(0)).norm()),
                   'nearest_atom_a': float((ligand - c).norm(dim=-1).min()),
                   'oracle_center_a': float((c - oracle_center).norm())}
            for name, c in centers.items()}


def paired_summary(rows):
    pairs = [r['metrics'] for r in rows if r['status'] == 'SUCCESS'
             and 'center_comparison' in r['metrics']]
    def counts(items):
        old = [m['center_comparison']['broad_mean']['centroid_a'] for m in items]
        new = [m['center_comparison']['workspace8_spatial_mode_v1']['centroid_a'] for m in items]
        return {'n': len(items), 'improved_n': sum(b < a - 1e-4 for a,b in zip(old,new)),
                'worsened_n': sum(b > a + 1e-4 for a,b in zip(old,new)),
                'unchanged_n': sum(abs(a-b) <= 1e-4 for a,b in zip(old,new)),
                'high_recall_bad_center_old_n': sum((m['broad']['recall'] or 0) >= .9 and a > 10 for m,a in zip(items,old)),
                'high_recall_bad_center_new_n': sum((m['broad']['recall'] or 0) >= .9 and b > 10 for m,b in zip(items,new)),
                'thresholds': {str(t): {'old_success_n': sum(a<=t for a in old),
                    'new_success_n': sum(b<=t for b in new),
                    'lost_n': sum(a<=t<b for a,b in zip(old,new)),
                    'rescued_n': sum(b<=t<a for a,b in zip(old,new))} for t in (4,6,8)}}
    result = counts(pairs)
    result['oracle_strata'] = {label: counts([m for m in pairs if lo < m['oracle_gt8_center_a'] <= hi])
        for label,lo,hi in [('le5',-1,5),('5to10',5,10),('gt10',10,float('inf'))]}
    return result
