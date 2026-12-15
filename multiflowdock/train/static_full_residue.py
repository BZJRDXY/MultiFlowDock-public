"""FR50 loss-only targets; no reference-selected forward support or edges."""
import torch
from .static_dp53 import build_pocket_targets,center_distance_loss
from .static_dp53_conditional import reference_targets,choose_reference
from .static_dp53_pocket_v2 import pocket_set_loss
from .static_pt_v2_loss_adapter import bind_static_heavy_targets
from .static_trunk_losses import _soft_distance_target
from multiflowdock.data.static_trunk_labels import build_static_endpoint_labels

OBJECTIVE_ID='fr50-full-residue-pocket-v1'


def loss_for(model,result,inputs,targets,legacy,*,distance_weight=.1,center_weight=.1):
    original=build_pocket_targets(inputs,targets)
    refs=reference_targets(original,result.instance_permutation,inputs['prot_res_pos'])
    union=torch.stack([t.pocket for t in refs]).any(0)
    known=union|torch.stack([t.known for t in refs]).all(0)
    terms={'global_pocket':pocket_set_loss(result.global_logits,union,known)}
    choice=choose_reference(refs,inputs['prot_res_pos'],result.seed_index)
    target=refs[choice] if choice is not None else None
    global_only=not result.recycle_logits
    if not global_only and target is not None:
        terms['pocket']=pocket_set_loss(result.pocket_logits,target.pocket,target.known)
        if len(result.recycle_logits)>1:
            terms['recycle']=.25*torch.stack([pocket_set_loss(z,target.pocket,target.known)
                                            for z in result.recycle_logits[:-1]]).mean()
        if result.center_surrogate is not None:
            terms['center']=center_weight*center_distance_loss(result.center_surrogate,target.center)
    if distance_weight:
        batch=bind_static_heavy_targets(legacy,inputs,targets,complete_heavy_residues_only=True)
        ep=build_static_endpoint_labels(batch,device=inputs['prot_res_pos'].device)
        if ep is None or not ep.valid:raise ValueError('FR50_ENDPOINT_UNAVAILABLE')
        sums=[result.global_logits.sum()*0 for _ in refs];counts=[0 for _ in refs]
        for start,logits in model.distance_chunks(result):
            ri=torch.arange(start,start+logits.shape[1],device=logits.device)
            for k in range(len(refs)):
                reference_ri=ri if k==0 else result.instance_permutation[ri]
                valid=ep.ligand_valid[:,None]&ep.residue_valid[reference_ri][None,:]
                distance=torch.cdist(ep.ligand_pos.float(),ep.residue_pos[reference_ri].float())
                valid=valid&torch.isfinite(distance)
                if bool(valid.any()):
                    truth,_=_soft_distance_target(distance[valid],model.distance_bin_centers)
                    sums[k]=sums[k]-(truth*logits[valid].float().log_softmax(-1)).sum()
                    counts[k]+=int(valid.sum())
        if not all(counts):raise ValueError('FR50_EMPTY_DISTANCE_REFERENCE')
        terms['distance']=distance_weight*torch.stack([s/n for s,n in zip(sums,counts)]).mean()
    total=sum(terms.values())
    if not torch.isfinite(total):raise ValueError('FR50_NONFINITE_LOSS')
    scored=type(original)(union,known,original.center) if global_only else target
    stats=dict(phase='global' if global_only else 'joint',reference_index=choice,
        reference_count=len(refs),conditional_target_available=global_only or choice is not None,
        instance_target_available=choice is not None,
        predicted_residues=int(result.pocket_res_mask.sum()),seed_index=result.seed_index,
        strict_original_center_error_A=float((result.center-original.center).norm()) if result.center is not None else None)
    if scored is not None:
        p=result.pocket_res_mask;t=scored.pocket;k=scored.known
        tp=int((p&t&k).sum());fp=int((p&~t&k).sum());fn=int((~p&t&k).sum())
        stats.update(TP=tp,FP=fp,FN=fn,unknown=int((p&~k).sum()),precision=tp/max(1,tp+fp),
            recall=tp/max(1,tp+fn),IoU=tp/max(1,tp+fp+fn),matched_center_error_A=(float((result.center-scored.center).norm())
            if not global_only and result.center is not None else None))
    else:stats.update(TP=None,FP=None,FN=None,unknown=None,precision=None,recall=None,IoU=None,matched_center_error_A=None)
    stats.update(true_positive=stats['TP'],false_positive=stats['FP'],false_negative=stats['FN'],
        target_residues=int(scored.pocket.sum()) if scored is not None else None,
        known_residues=int(scored.known.sum()) if scored is not None else None,
        receptor_residues=len(result.pocket_logits),center_error_A=stats['matched_center_error_A'],
        valid=result.center is not None)
    return total,terms,stats


def training_loss(model, *, distance_weight, center_weight):
    """Adapter to the existing natural-epoch/recovery loop; no new controller."""
    def wrapped(result,inputs,targets,weights,*,legacy=None,cfg=None):
        total,terms,stats=loss_for(model,result,inputs,targets,legacy,
            distance_weight=distance_weight,center_weight=center_weight)
        return total,terms,stats,{}
    return wrapped
