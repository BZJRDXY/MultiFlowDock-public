"""Pocket-first losses, unknown labels excluded. Lovasz hinge follows the
binary Jaccard extension of Berman et al., CVPR 2018, Algorithm 1:
https://openaccess.thecvf.com/content_cvpr_2018/papers/Berman_The_LovaSz-Softmax_Loss_CVPR_2018_paper.pdf
Independent implementation of the sorted-error Jaccard increments.
"""
import torch
from torch.nn import functional as F
from . import static_dp53_conditional as v1
from .static_dp53 import build_pocket_targets, center_distance_loss

OBJECTIVE_ID='dp53-pocket-first-v2'


def pocket_set_loss(logits, truth, known):
    z=logits[known].float();y=truth[known].float()
    if not z.numel():return logits.sum()*0
    errors=1.-(2*y-1)*z
    ranked,order=errors.sort(descending=True,stable=True)
    ranked_y=y[order]
    intersection=y.sum()-ranked_y.cumsum(0)
    union=y.sum()+(1.-ranked_y).cumsum(0)
    jaccard=1.-intersection/union.clamp_min(1)
    increments=torch.cat((jaccard[:1],jaccard[1:]-jaccard[:-1]))
    lovasz=(ranked.relu()*increments).sum()
    return .5*F.binary_cross_entropy_with_logits(z,y)+.5*lovasz


def loss_for(result,inputs,targets,weights,*,legacy=None,cfg=None):
    # Reuse the reference-consistent distance/W8 implementation, replacing only
    # the two membership losses and the center training surrogate.
    total,terms,stats,aux=v1.loss_for(result,inputs,targets,weights,legacy=legacy,cfg=cfg)
    refs=v1.reference_targets(build_pocket_targets(inputs,targets),result.instance_permutation,inputs['prot_res_pos'])
    selected=stats['reference_index']
    if selected is not None:
        target=refs[selected]
        names=('initial_pocket',) if result.global_only else ('initial_pocket','final_pocket')
        for name in names:
            logits=result.initial_pocket_logits if name=='initial_pocket' else result.pocket_logits
            replacement=pocket_set_loss(logits,target.pocket,target.known)
            total=total+getattr(weights,name)*(replacement-terms[name])
            terms[name]=replacement
        if not result.global_only:
            replacement=(center_distance_loss(result.hard_center_surrogate,target.center)
                         if result.hard_center_surrogate is not None else result.pocket_logits.sum()*0)
            total=total+weights.center*(replacement-terms['center'])
            terms['center']=replacement
            stats['center_loss_available']=result.hard_center_surrogate is not None
        p=result.pocket_res_mask;k=target.known;t=target.pocket
        tp=int((p&t&k).sum());fp=int((p&~t&k).sum());fn=int((~p&t&k).sum())
        stats.update(precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
            IoU=tp/max(1,tp+fp+fn),known_exact=(fp+fn==0),
            unknown_predicted_residues=int((p&~k).sum()))
    else:
        stats.update(precision=None,recall=None,IoU=None,known_exact=None,unknown_predicted_residues=None)
    stats.update(center_gradient='straight_through_hard_mean; empty_unavailable',
                 route_supervision='independent_ligand_conditioned_head',
                 pocket_objective='half_unweighted_BCE_half_Lovasz_hinge')
    if not torch.isfinite(total):raise ValueError('POCKET_V2_NONFINITE_LOSS')
    return total,terms,stats,aux
