"""Frozen retained-mainline objective. Global union, one local reference."""
import torch
from .static_dp53 import build_pocket_targets,center_distance_loss
from .static_dp53_conditional import reference_targets,choose_reference,reference_output
from .static_dp53_pocket_v2 import pocket_set_loss
from .static_sc53_loss import pair_balanced_distance,static_auxiliary_objectives
from .static_pt_v2_loss_adapter import bind_static_heavy_targets
from multiflowdock.data.static_trunk_labels import build_static_endpoint_labels

OBJECTIVE_ID='retained-instance-pocket-set-v1'


def loss_for(result,inputs,targets,weights,*,legacy=None,cfg=None,without_center=False,reference_entries=None):
    if any(v!=1 for v in weights.__dict__.values()):raise ValueError('RETAINED_FIXED_LOSS_REQUIRES_UNIT_PLACEHOLDERS')
    original=build_pocket_targets(inputs,targets)
    o=result.static
    if reference_entries is None:
        refs=reference_targets(original,result.instance_permutation,inputs['prot_res_pos'])
        selected=choose_reference(refs,inputs['prot_res_pos'],result.seed_index)
        views=[o] if len(refs)==1 else [o,reference_output(o,result.instance_permutation)]
        reference_ids=['original'] if len(refs)==1 else ['original','C2_partner']
    else:
        if result.instance_permutation is not None:
            raise ValueError('MULTI_REFERENCE_AND_LEGACY_C2_CANNOT_BE_MIXED')
        from .static_instance_references import reference_plan
        plan,views,selected=reference_plan(original,inputs['prot_res_pos'],result.seed_index,o,reference_entries)
        refs=[r.target for r in plan]
        reference_ids=[r.id for r in plan]
    target=refs[selected] if selected is not None else None
    union=torch.stack([t.pocket for t in refs]).any(0)
    known=union|torch.stack([t.known for t in refs]).all(0)
    batch=bind_static_heavy_targets(legacy,inputs,targets,complete_heavy_residues_only=True)
    ep=build_static_endpoint_labels(batch,device=inputs['prot_res_pos'].device)
    if ep is None or not ep.valid:raise ValueError('RETAINED_ENDPOINT_UNAVAILABLE')
    distances=[pair_balanced_distance([(v.global_distance_logits,v.global_edge_lig_index,v.global_edge_res_index)],
                ep,o.global_distance_bin_centers) for v in views]
    groups=([[i for i,r in enumerate(plan) if r.site_id==site] for site in dict.fromkeys(r.site_id for r in plan)]
            if reference_entries is not None else [[i] for i in range(len(refs))])
    gd=torch.stack([torch.stack([distances[i][0] for i in group]).mean() for group in groups]).mean()
    gs=dict(reference_count=len(refs),reference_metrics=[v[1] for v in distances])
    global_p=pocket_set_loss(result.initial_pocket_logits,union,known)
    aux_stats={}
    if result.global_only:
        terms=dict(global_pocket=global_p,global_distance=.5*gd)
        scored_p,scored_k=union,known
    else:
        terms=dict(global_pocket=.25*global_p)
        if target is not None:
            group=next(g for g in groups if selected in g)
            terms['instance_pocket']=torch.stack([pocket_set_loss(result.pocket_logits,refs[i].pocket,refs[i].known) for i in group]).mean()
            if result.hard_center_surrogate is not None and not without_center:
                terms['center']=.1*center_distance_loss(result.hard_center_surrogate,target.center)
            aux=[static_auxiliary_objectives([views[i]],legacy,inputs,targets,cfg,
                global_objective=(gd,gs),retrieval_objective=gd*0) for i in group]
            aux_stats=aux[0][1] if len(aux)==1 else {'by_mapping':dict(zip((reference_ids[i] for i in group),(a[1] for a in aux)))}
            terms.update({'aux_'+k:torch.stack([a[0][k] for a in aux]).mean() for k in aux[0][0]})
        else:terms['global_distance']=.5*gd
        scored_p,scored_k=(target.pocket,target.known) if target is not None else (None,None)
    total=sum(terms.values())
    if not torch.isfinite(total):raise ValueError('RETAINED_NONFINITE_LOSS')
    stats=dict(valid=result.valid,phase='global' if result.global_only else 'joint',reference_index=selected,
        center_auxiliary_enabled=not without_center,
        reference_count=len(refs),conditional_target_available=result.global_only or target is not None,
        instance_target_available=target is not None,predicted_residues=int(result.pocket_res_mask.sum()),
        receptor_residues=len(union),seed_index=result.seed_index,seed_tie_count=len(result.seed_tie_indices),
        workspace_residues=int(result.workspace_res_mask.sum()),original_workspace_residues=int(result.original_broad_res_mask.sum()),
        center_error_A=(float((result.center-target.center).norm()) if not result.global_only and result.valid and target is not None else None),
        strict_original_center_error_A=(float((result.center-original.center).norm()) if result.valid else None))
    if reference_entries is not None:
        stats.update(site_count=len(groups),selected_site_id=plan[selected].site_id if selected is not None else None,
                     scoring_mapping_id=reference_ids[selected] if selected is not None else None)
        stats.update(reference_ids=reference_ids,selected_reference_id=(reference_ids[selected] if selected is not None else None),
            reference_selection='seed_membership_then_nearest_center; tie_unavailable',
            duplicate_pocket_references_ignored=len(reference_entries)-len(refs))
    if scored_p is not None:
        if reference_entries is not None and not result.global_only and len(group)>1:
            # Report only consensus labels for this reviewed site. Keep each
            # mapping's actual observations for training and diagnostics.
            per_map={}
            prediction=result.pocket_res_mask
            for i in group:
                t,k=refs[i].pocket,refs[i].known
                per_map[reference_ids[i]]=dict(tp=int((prediction&t&k).sum()),
                    fp=int((prediction&~t&k).sum()),fn=int((~prediction&t&k).sum()),
                    unknown=int((prediction&~k).sum()),
                    center_error_A=float((result.center-refs[i].center).norm()) if result.valid else None)
            masks=torch.stack([refs[i].pocket for i in group])
            scored_k=torch.stack([refs[i].known for i in group]).all(0)&(masks==masks[0]).all(0)
            scored_p=masks[0]&scored_k
            stats['site_mapping_metrics']=per_map
        p=result.pocket_res_mask;k=scored_k;t=scored_p
        tp=int((p&t&k).sum());fp=int((p&~t&k).sum());fn=int((~p&t&k).sum())
        stats.update(true_positive=tp,false_positive=fp,false_negative=fn,target_residues=int(t.sum()),
            known_residues=int(k.sum()),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),IoU=tp/max(1,tp+fp+fn),
            unknown_predicted_residues=int((p&~k).sum()))
    else:
        stats.update({k:None for k in ('true_positive','false_positive','false_negative','target_residues',
            'known_residues','precision','recall','IoU','unknown_predicted_residues')})
    return total,terms,stats,aux_stats
