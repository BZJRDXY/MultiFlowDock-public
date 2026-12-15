"""Post-forward capacity diagnostics; no alternative labels or forward route."""
import math
import torch
import torch.nn.functional as F


@torch.no_grad()
def add_fit_metrics(output,sample,device,cfg,existing):
    from multiflowdock.data_v2.collate import collate_strict_pt_v2
    from multiflowdock.train.static_center_loss import static_center_loss
    from multiflowdock.dynamic_v2.state import build_true_pocket_training_mask
    from multiflowdock.data.static_trunk_labels import build_static_endpoint_labels
    from multiflowdock.train.static_trunk_losses import _static_complex_coverage,_distance_branch,_soft_distance_target
    from multiflowdock.train.static_pt_v2_loss_adapter import bind_static_heavy_targets
    from evaluate_static_trunk_dynamic_init import frozen_item
    from evaluate_static_gate12_u8_decision import prepare_batch
    packed=collate_strict_pt_v2([sample])
    move=lambda d:{k:v.to(device) if torch.is_tensor(v) else v for k,v in d.items()}
    x,y=move(packed.inputs),move(packed.targets)
    terms=static_center_loss(output.center_logits_res,x,y)
    truth=build_true_pocket_training_mask(x,y);k=int(truth.sum())
    weights=output.center_logits_res.float().softmax(0)
    batch=prepare_batch(frozen_item(sample),device)
    bound=bind_static_heavy_targets(batch,x,y,complete_heavy_residues_only=True)
    endpoint=build_static_endpoint_labels(bound,device=device)
    if endpoint is None or not endpoint.valid:raise ValueError('FIT_ENDPOINT_UNAVAILABLE')
    eligible,cw,_=_static_complex_coverage(endpoint,cfg,int(endpoint.ligand_complex_valid.numel()))
    branches={}
    for name,prefix in [('global','global'),('pairformer','pairformer'),('sparse','')]:
        li=getattr(output,prefix+'_edge_lig_index' if prefix else 'edge_lig_index')
        ri=getattr(output,prefix+'_edge_res_index' if prefix else 'edge_res_index')
        pb=getattr(output,prefix+'_edge_batch' if prefix else 'edge_batch')
        logits=getattr(output,prefix+'_distance_logits' if prefix else 'selected_global_distance_logits')
        _,_,_,stats,vi,vr,_,distance,valid_logits=_distance_branch(static=output,
            logits=logits,lig_index=li,res_index=ri,pair_batch=pb,endpoint=endpoint,
            res_pos=endpoint.residue_pos.float(),complex_eligible=eligible,complex_weights=cw,
            centers=output.global_distance_bin_centers,cfg=cfg)
        if not distance.numel():
            branches[name]=dict(n=0,KL=None,in_range_n=0,in_range_MAE_A=None,overflow_n=0)
            continue
        centers=output.global_distance_bin_centers.float()
        target,_=_soft_distance_target(distance,centers)
        entropy=-(target*target.clamp_min(1e-30).log()).sum(-1)
        ce=-(target*valid_logits.float().log_softmax(-1)).sum(-1)
        inside=(distance>=centers[0])&(distance<=centers[-1])
        pred=(valid_logits.float().softmax(-1)*centers).sum(-1)
        regions={}
        for region,mask in [('near',distance<=10),('mid',(distance>10)&(distance<=20)),('far',distance>20)]:
            regions[region]=dict(n=int(mask.sum()),KL=float((ce-entropy)[mask].mean()) if mask.any() else None)
        branches[name]=dict(n=len(distance),KL=float((ce-entropy).mean()),target_entropy=float(entropy.mean()),
            in_range_n=int(inside.sum()),in_range_MAE_A=float((pred-distance).abs()[inside].mean()) if inside.any() else None,
            overflow_n=int((~inside).sum()),regions=regions)
        if name!='global':branches[name]['pair_ids']=torch.stack((vi,vr),-1).cpu().tolist()
    g=existing['pocket8_n'];b=existing['broad8']['count'];recall=existing['broad8']['recall']
    upper=min(1.,b/g) if g else None
    from run_trunk_utility_audit import reference
    _,heavy_truth,_=reference(sample,device)
    return dict(center_target_error_A=float(terms['center_error_a']),
        support_CE=float(terms['loss_support']),support_floor_logK=math.log(k),
        support_excess_CE=float(terms['loss_support'])-math.log(k),GT8_weight_mass=float(weights[truth].sum()),
        train_GT8_residues=k,heavy_eval_GT8_residues=g,
        center_target_vs_heavy_definition_same=bool(torch.equal(truth,heavy_truth[8])),
        center_target_vs_heavy_mask_differences=int((truth!=heavy_truth[8]).sum()),
        broad_budget_recall_upper=upper,broad_budget_normalized_recall=recall/upper if upper else None,
        partial_reference_unknown_residues=existing['reference']['GT8_unknown_residues'],
        auxiliary_partial_residues_omitted=bound.static_heavy_partial_residues_omitted,
        geometry=branches)


def summarize_fit(rows):
    def mean(key):return sum(r[key] for r in rows)/len(rows)
    center=[r['center_target_error_A'] for r in rows]
    keys=['support_excess_CE','GT8_weight_mass','broad_budget_normalized_recall']
    summary=dict(n=len(rows),center_target_mean_A=sum(center)/len(center),center_target_max_A=max(center),
        **{k+'_mean':mean(k) for k in keys})
    global_rows=[r['geometry']['global'] for r in rows]
    summary['global_KL_mean']=sum(r['KL'] for r in global_rows)/len(rows) if all(r['KL'] is not None for r in global_rows) else None
    summary['global_in_range_MAE_mean_A']=sum(r['in_range_MAE_A'] for r in global_rows)/len(rows) if all(r['in_range_MAE_A'] is not None for r in global_rows) else None
    summary['joint_diagnostic_gate']=bool(summary['center_target_mean_A']<=.5 and max(center)<=1.
        and summary['support_excess_CE_mean']<=.05 and summary['GT8_weight_mass_mean']>=.95
        and all(r['broad_budget_normalized_recall'] is not None and r['broad_budget_normalized_recall']>=.95 for r in rows)
        and summary['global_KL_mean'] is not None and summary['global_KL_mean']<=.05
        and summary['global_in_range_MAE_mean_A'] is not None and summary['global_in_range_MAE_mean_A']<=.5)
    return summary
