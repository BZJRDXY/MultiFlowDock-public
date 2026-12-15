"""Frozen Trunk prediction, endpoint scoring and Dynamic q0 geometry; no denoising."""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import sys
import traceback

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'scripts'))
import torch
from static_center_comparison import prediction_centers, score_centers
from multiflowdock.models.static_center import center_from_logits
from multiflowdock.data.cache_dataset import CacheGraph
from multiflowdock.data_v2.loader import StrictPTV2Loader, adapt_strict_pt_v2_for_frozen_trunk, adapt_input_only_graph_for_legacy_packed_batch
from multiflowdock.data_v2.collate import collate_strict_pt_v2
from multiflowdock.data_v2.contracts import BuildProfile
from multiflowdock.data.static_trunk_labels import build_static_endpoint_labels
from multiflowdock.dynamic_v2.state import build_true_pocket_training_mask, build_inference_state
from multiflowdock.dynamic_v2.local_selection import select_local_residues
from multiflowdock.train.static_trunk_losses import _soft_distance_target
from evaluate_static_gate12_u8_decision import prepare_batch, static_kwargs, resolve_clean_seed_contract, checkpoint_cfg_ns
from static_trunk_v5_audit_utils import (autocast_context, checkpoint_static_state,
    checkpoint_architecture, static_trunk_from_checkpoint_cfg, V6_ARCHITECTURE_ID, V6C_ARCHITECTURE_ID)


def load_model(checkpoint_path, device, input_item):
    checkpoint,state=checkpoint_static_state(checkpoint_path)
    if checkpoint.get('component') != 'static_trunk': raise ValueError('CHECKPOINT_COMPONENT_MISMATCH')
    if checkpoint_architecture(checkpoint) not in (V6_ARCHITECTURE_ID,V6C_ARCHITECTURE_ID):
        raise ValueError('STATIC_ARCHITECTURE_MISMATCH')
    cfg=checkpoint_cfg_ns(checkpoint)
    resolve_clean_seed_contract(checkpoint,checkpoint_path,cfg)
    model=static_trunk_from_checkpoint_cfg(checkpoint).to(device).eval()
    kwargs=static_kwargs(prepare_batch(input_item,device),device,cfg)
    materialize_state(model,state,kwargs,device)
    return model,cfg


def materialize_state(model,state,kwargs,device):
    with torch.no_grad(),autocast_context(device): model(**kwargs)
    result=model.load_state_dict(state,strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise ValueError(f'STATIC_STATE_MISMATCH:{result}')
    model.eval()


def write_json(path, value):
    temporary=path.with_suffix('.pending')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temporary,path)


def frozen_item(sample):
    graph=adapt_strict_pt_v2_for_frozen_trunk(sample)
    if sample.targets is None:
        graph=adapt_input_only_graph_for_legacy_packed_batch(graph)
    return CacheGraph(sample.complex_id,graph,sample.meta,sample.qc)


def mask_metrics(mask, truth, valid):
    mask,truth,valid=mask.bool(),truth.bool(),valid.bool()
    tp=int((mask & truth & valid).sum())
    n=int((truth & valid).sum()); selected=int((mask & valid).sum())
    return {'count':int(mask.sum()),'valid_selected':selected,'unknown_selected':int((mask & ~valid).sum()),
        'recall':tp/n if n else None,'precision':tp/selected if selected else 0.0}


def distance_metrics(logits, li, ri, endpoint, centers):
    if logits is None:
        return {'available':False}
    li,ri=li.long(),ri.long()
    if logits.ndim!=2 or logits.shape!=(li.numel(),centers.numel()) or ri.shape!=li.shape:
        raise ValueError('DISTOGRAM_EDGE_SHAPE')
    valid=endpoint.ligand_valid[li] & endpoint.residue_valid[ri]
    logits=logits[valid].float()
    distance=(endpoint.ligand_pos[li[valid]]-endpoint.residue_pos[ri[valid]]).norm(dim=-1)
    if not torch.isfinite(logits).all(): raise ValueError('NONFINITE_DISTOGRAM')
    if not distance.numel(): return {'available':True,'pair_n':0}
    prob=logits.softmax(-1)
    expected=(prob*centers).sum(-1)
    target,_=_soft_distance_target(distance,centers)
    ce=-(target*logits.log_softmax(-1)).sum(-1)
    error=(expected-distance).abs()
    out={'available':True,'pair_n':distance.numel(),'mae_a':float(error.mean()),
        'soft_target_ce':float(ce.mean()),'entropy':float(-(prob*prob.clamp_min(1e-12).log()).sum(-1).mean())}
    for name,mask in [('in_bin_range',(distance>=centers[0])&(distance<=centers[-1])),
                      ('overflow',distance>centers[-1]),('near',distance<10),
                      ('mid',(distance>=10)&(distance<20)),('far',distance>=20)]:
        out[name]={'n':int(mask.sum()),'mae_a':float(error[mask].mean()) if mask.any() else None,
                   'ce':float(ce[mask].mean()) if mask.any() else None}
    return out


def aligned_logits(logits, li, ri, selected_li, selected_ri, residue_n):
    keys=li.long()*residue_n+ri.long()
    keys,order=keys.sort()
    query=selected_li.long()*residue_n+selected_ri.long()
    index=torch.searchsorted(keys,query)
    if (index>=keys.numel()).any() or not torch.equal(keys[index],query):
        raise ValueError('MATCHED_PAIR_NOT_FOUND')
    return logits[order[index]]


def scalar_stats(value):
    if isinstance(value,dict): return {k:scalar_stats(v) for k,v in value.items() if not (torch.is_tensor(v) and v.numel()!=1)}
    if torch.is_tensor(value): return scalar_stats(value.item())
    if isinstance(value,float) and not math.isfinite(value): return None
    if isinstance(value,(str,int,float,bool)) or value is None: return value
    return str(value)


@torch.no_grad()
def score(output, sample, device, seed, draws, radius, centers_for_comparison=None):
    packed=collate_strict_pt_v2([sample])
    batch={k:v.to(device) if torch.is_tensor(v) else v for k,v in packed.inputs.items()}
    targets={k:v.to(device) if torch.is_tensor(v) else v for k,v in packed.targets.items()}
    truth=build_true_pocket_training_mask(batch,targets)
    pocket_valid=torch.zeros_like(truth)
    pocket_valid[batch['prot_atom_res_index'][targets['target_prot_atom_valid'].bool()].long()]=True
    endpoint=build_static_endpoint_labels(prepare_batch(frozen_item(sample),device),device=device)
    if endpoint is None or not endpoint.valid: raise ValueError('STATIC_ENDPOINT_UNAVAILABLE')
    broad=output.broad_res_mask.bool()
    if not broad.any(): raise ValueError('DYNAMIC_V2_EMPTY_POCKET')
    sparse=torch.zeros_like(broad); sparse[output.edge_res_index.long()]=True
    # Strict PT V2 ligand artifacts contain canonical heavy atoms only.
    lig=targets['target_lig_atom_pos_holo_apo'][targets['target_lig_atom_valid'].bool()]
    if not lig.numel() or not torch.isfinite(lig).all(): raise ValueError('INVALID_LIGAND_ENDPOINT')
    centroid=lig.mean(0); res=batch['prot_res_pos']
    center=res[broad].mean(0)
    route=output.global_route_logits_res
    global_mask=torch.zeros_like(broad)
    global_mask[route.topk(int(broad.sum())).indices]=True
    out={'center_to_centroid_a':float((center-centroid).norm()),
         'center_to_nearest_atom_a':float((lig-center).norm(dim=-1).min()),
         'baseline_allres_center_a':float((res.mean(0)-centroid).norm()),
         'oracle_gt8_center_a':float((res[truth].mean(0)-centroid).norm()),
         'residue_n':res.shape[0],'gt8_n':int(truth.sum()),
         'broad_fraction':float(broad.float().mean()),
         'global_top_same_budget':mask_metrics(global_mask,truth,pocket_valid),
         'broad':mask_metrics(broad,truth,pocket_valid),
         'sparse':mask_metrics(sparse,truth,pocket_valid),
         'sparse_pair_n':int(output.edge_res_index.numel()),
         'sparse_ligand_atom_coverage':float(output.edge_lig_index.unique().numel()/batch['lig_atom_pos_seed'].shape[0]),
         'workspace8_stage':output.workspace8_stage}
    out['dcc_le4a']=out['center_to_nearest_atom_a']<=4.0
    if getattr(output, 'center_logits_res', None) is not None:
        learned = center_from_logits(output.center_logits_res, res, batch['res_batch'], 1)
        out['learned_center'] = score_centers({'learned_single': learned[0]}, lig, res[truth].mean(0))['learned_single']
        out['learned_center']['position'] = learned[0].tolist()
        # Same random draws: only the deterministic translation center changes.
        learned_q0 = build_inference_state(batch, broad,
            generator=torch.Generator(device=device).manual_seed(seed), initial_center=learned)
        out['learned_center']['q0_local_residue_n'] = int(select_local_residues(batch, learned_q0, broad, radius).sum())
    if centers_for_comparison is not None:
        if not truth.any(): raise ValueError('EMPTY_ORACLE_POCKET')
        out['center_comparison']=score_centers(centers_for_comparison,lig,res[truth].mean(0))
    out['broad_to_sparse_recall_loss']=(out['broad']['recall']-out['sparse']['recall']
        if out['broad']['recall'] is not None else None)
    out['center_improvement_over_allres_a']=out['baseline_allres_center_a']-out['center_to_centroid_a']
    centers=output.global_distance_bin_centers.float()
    branches=[('global','global_distance_logits','global_edge_lig_index','global_edge_res_index'),
        ('pairformer','pairformer_distance_logits','pairformer_edge_lig_index','pairformer_edge_res_index'),
        ('sparse','selected_global_distance_logits','edge_lig_index','edge_res_index'),
        ('final_broad','final_broad_distance_logits','final_broad_edge_lig_index','final_broad_edge_res_index')]
    out['distance']={}
    for name,l,li,ri in branches:
        out['distance'][name]=distance_metrics(getattr(output,l),getattr(output,li),getattr(output,ri),endpoint,centers)
    for name,l,li,ri in branches[:2]:
        selected=aligned_logits(getattr(output,l),getattr(output,li),getattr(output,ri),
            output.edge_lig_index,output.edge_res_index,res.shape[0])
        out['distance'][name+'_on_sparse_pairs']=distance_metrics(selected,output.edge_lig_index,output.edge_res_index,endpoint,centers)
    out['selection_stats']={n:scalar_stats(getattr(output,n)) for n in ('pairformer_stats','global_distogram_stats','recycle_stats')}
    out['selected_provenance_counts']={n:int(getattr(output,n).sum()) for n in (
        'selected_pair_atomwise_mask','selected_pair_route_quota_mask','selected_pair_workspace8_mask',
        'selected_pair_workspace8_residue_anchor_mask','selected_pair_workspace8_ligand_anchor_mask',
        'selected_pair_workspace8_core_mask','selected_pair_workspace8_boundary_mask') if torch.is_tensor(getattr(output,n))}
    out['q0_geometry']=[]
    for i in range(draws):
        generator=torch.Generator(device=device).manual_seed(seed+i)
        state=build_inference_state(batch,broad,generator=generator)
        local=select_local_residues(batch,state,broad,radius)
        out['q0_geometry'].append({'center_error_a':float((state.lig_atom_pos.mean(0)-centroid).norm()),
            'local_residue_n':int(local.sum()),'local_atom_n':int(local[batch['prot_atom_res_index'].long()].sum()),
            'gt8_recall':float((local & truth).sum()/truth.sum())})
    out['q0_mean']={key:sum(row[key] for row in out['q0_geometry'])/draws
                    for key in out['q0_geometry'][0]}
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--sources',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--rank',type=int,default=0); p.add_argument('--world-size',type=int,default=1)
    p.add_argument('--q0-draws',type=int,default=8); p.add_argument('--local-radius',type=float,default=12.)
    p.add_argument('--seed',type=int,default=20260918)
    p.add_argument('--compare-centers',action='store_true',help='Fixed 8A Workspace8 mode versus Broad mean; save lightweight prediction diagnostics')
    a=p.parse_args()
    if not 0<=a.rank<a.world_size or a.q0_draws<1: p.error('Invalid shard or draws')
    device=torch.device('cuda:0')
    torch.manual_seed(a.seed)
    specs=json.loads(a.sources.read_text(encoding='utf-8'))
    a.output_dir.mkdir(parents=True,exist_ok=True)
    results=a.output_dir/'results'; results.mkdir(exist_ok=True)
    loaders={}; work=[]
    for source in specs['sources']:
        il=StrictPTV2Loader(source['root'],profile=BuildProfile.INPUT_ONLY)
        tl=StrictPTV2Loader(source['root'],profile=BuildProfile.GENERATOR_TRAINING)
        if len(il)!=source['count']: raise ValueError('SOURCE_COUNT_CHANGED')
        loaders[source['source']]=(il,tl)
        for i in range(len(il)):
            m=il._manifest(i)[1]
            work.append({'source':source['source'],'index':i,'sample_uid':m['sample_uid'],'sample_id':m['raw_sample_id']})
    if len(work)!=specs['total']: raise ValueError('TOTAL_COUNT_CHANGED')
    # Bind resumable results to actual checkpoint and published roots.
    config={'checkpoint':str(a.checkpoint.resolve()),'checkpoint_size':a.checkpoint.stat().st_size,
        'checkpoint_mtime_ns':a.checkpoint.stat().st_mtime_ns,'sources':specs,
        'seed':a.seed,'q0_draws':a.q0_draws,'local_radius_a':a.local_radius}
    if a.compare_centers:
        config['center_comparison']='workspace8_spatial_mode_v1_h8'
    cfg_path=a.output_dir/f'rank_{a.rank}_config.json'
    if cfg_path.exists() and json.loads(cfg_path.read_text(encoding='utf-8'))!=config:
        raise ValueError('RESUME_CONFIGURATION_CHANGED')
    write_json(cfg_path,config)
    model=cfg=None
    for index,row in enumerate(work):
        if index%a.world_size!=a.rank: continue
        path=results/f'{index:06d}.json'
        if path.exists():
            old=json.loads(path.read_text(encoding='utf-8'))
            if any(old.get(k)!=v for k,v in row.items()): raise ValueError('RESUME_SAMPLE_CHANGED')
            if old['status']=='SUCCESS': continue
        stage='INPUT_LOAD'
        try:
            il,tl=loaders[row['source']]
            sample=il.load_index(row['index'])
            item=frozen_item(sample)
            stage='CHECKPOINT'
            if model is None:
                model,cfg=load_model(a.checkpoint,device,item)
            stage='FORWARD'
            with torch.no_grad(),autocast_context(device):
                output=model(**static_kwargs(prepare_batch(item,device),device,cfg))
            comparison=None
            if a.compare_centers:
                stage='CENTER_PREDICTION'
                input_graph=sample.artifacts['input_graph']
                res_pos=input_graph['prot_res_pos'].to(device)
                comparison=prediction_centers(res_pos,output.broad_res_mask,output.workspace8_residue_logits)
                diagnostic={'centers':{k:v.cpu() for k,v in comparison.items()},
                    'prot_res_pos':res_pos.cpu(),'broad_res_mask':output.broad_res_mask.detach().cpu(),
                    'workspace8_residue_logits':output.workspace8_residue_logits.detach().cpu(),
                    'prot_res_ids':input_graph['prot_res_ids'],
                    'packed_res_index':torch.arange(res_pos.shape[0]),
                    'sample':row,'method':'workspace8_spatial_mode_v1_h8'}
                diagnostic_dir=a.output_dir/'center_predictions'; diagnostic_dir.mkdir(exist_ok=True)
                temporary=diagnostic_dir/f'{index:06d}.pending'
                torch.save(diagnostic,temporary)
                os.replace(temporary,diagnostic_dir/f'{index:06d}.pt')
            stage='TARGET_LOAD'
            target_sample=tl.load_index(row['index'])
            stage='SCORING'
            metrics=score(output,target_sample,device,a.seed+index*1000,a.q0_draws,a.local_radius,comparison)
            result=dict(row,status='SUCCESS',metrics=metrics)
        except Exception as exc:
            traceback.print_exc()
            result=dict(row,status='FAILED',failure_stage=stage,error=f'{type(exc).__name__}:{exc}')
            if stage=='CHECKPOINT':
                write_json(path,result)
                raise
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        write_json(path,result)
        print(f'[TRUNK_EVAL] rank={a.rank} index={index+1}/{len(work)} {row["source"]}:{row["sample_id"]} {result["status"]}',flush=True)

if __name__=='__main__': main()
