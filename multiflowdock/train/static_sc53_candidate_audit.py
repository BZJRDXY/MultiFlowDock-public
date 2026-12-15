"""Read-only diagnostics of candidate coverage, duplication and selection.

All reference-dependent analysis is post-forward. Reduced-source rankings
reuse the saved full-candidate predictions; they are not retrained ablations.
"""
from collections import Counter
import torch
from multiflowdock.models.static_sc53 import rank_sites


def mask_quality(mask,truth,known):
    tp=int((mask & truth & known).sum());fn=int((~mask & truth & known).sum());fp=int((mask & ~truth & known).sum())
    return dict(recall=tp/max(tp+fn,1),precision=tp/max(tp+fp,1),F2=5*tp/max(5*tp+4*fn+fp,1),selected_n=int(mask.sum()))


@torch.no_grad()
def audit_candidates(result,target):
    predictions=result.candidates
    records=[];sources=Counter()
    for index,p in enumerate(predictions):
        sources.update(p.hypothesis.sources)
        role=mask_quality(p.role_mask,target.role,target.role_known)
        context=mask_quality(p.context_mask,target.context,target.context_known)
        error=float((p.center-target.center).norm())
        coverage=float((p.hypothesis.initial_support & target.role).sum()/target.role.sum())
        records.append(dict(index=index,sources=list(p.hypothesis.sources),scale_A=p.hypothesis.scale,
            initial_residue_n=int(p.hypothesis.initial_support.sum()),initial_GT8_recall=coverage,
            center=list(map(float,p.center)),center_target_error_A=error,score=float(p.score),valid=p.valid,
            role=role,context=context,top_tie=index in result.top_tie_indices,
            retained=index in result.retained_indices,global_multicomponent=p.hypothesis.global_multicomponent,
            descriptive_usable=bool(p.valid and error<=2 and role['recall']>=.8 and context['recall']>=.95)))
    initial=torch.stack([p.hypothesis.initial_support for p in predictions]).float()
    center=torch.stack([p.hypothesis.center for p in predictions]).float()
    with torch.autocast(device_type=center.device.type,enabled=False):
        inter=initial@initial.T;counts=initial.sum(-1)
        jac=inter/(counts[:,None]+counts[None,:]-inter).clamp_min(1)
        d=(center[:,None]-center[None,:]).norm(dim=-1)
        close=((d<=4)&(jac>=.7)).triu(1)
    duplicate_pairs=int(close.sum())
    duplicate_members=int((close.any(0)|close.any(1)).sum())
    valid=[r for r in records if r['valid']]
    best=min(valid,key=lambda r:r['center_target_error_A']) if valid else None
    selected=records[result.top_tie_indices[0]] if len(result.top_tie_indices)==1 else None
    field_indices=[i for i,p in enumerate(predictions)
        if p.hypothesis.global_multicomponent or any(s in ('global','center') for s in p.hypothesis.sources)]
    if field_indices:
        _,ties=rank_sites([predictions[i] for i in field_indices])
        field_ties=[field_indices[i] for i in ties]
    else:field_ties=[]
    field_selected=records[field_ties[0]] if len(field_ties)==1 else None
    best_field=min((records[i]['center_target_error_A'] for i in field_indices if records[i]['valid']),default=None)
    summary=dict(candidate_n=len(records),source_memberships=dict(sources),
        source_counts_are_not_disjoint=True,pure_cover_n=sum(r['sources']==['apo_cover'] for r in records),
        initial_near_duplicate_pairs=duplicate_pairs,initial_near_duplicate_candidates=duplicate_members,
        retained_n=len(result.retained_indices),selected_index=selected['index'] if selected else None,
        selected_sources=selected['sources'] if selected else None,
        selected_center_error_A=selected['center_target_error_A'] if selected else None,
        selected_role_F2=selected['role']['F2'] if selected else None,
        selected_context_F2=selected['context']['F2'] if selected else None,
        best_available_center_error_A=best['center_target_error_A'] if best else None,
        best_available_index=best['index'] if best else None,
        usable_candidate_n=sum(r['descriptive_usable'] for r in records),
        selected_usable=selected['descriptive_usable'] if selected else False,
        field_only_candidate_n=len(field_indices),field_only_top_tie_indices=field_ties,
        field_only_selected_error_A=field_selected['center_target_error_A'] if field_selected else None,
        field_only_best_error_A=best_field,
        source_restriction_scope='posthoc ranking of existing full-candidate outputs; no retraining or speed claim',
        classification=('HAS_USABLE_BUT_NOT_SELECTED' if any(r['descriptive_usable'] for r in records) and not (selected and selected['descriptive_usable'])
            else 'SELECTED_DESCRIPTIVELY_USABLE' if selected and selected['descriptive_usable'] else 'NO_DESCRIPTIVELY_USABLE_CANDIDATE'),
        descriptive_usable_is_not_a_denoiser_success_claim=True)
    return summary,records
