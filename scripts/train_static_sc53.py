"""Frozen rich100, ten natural epochs; SC53 standalone, Pro GPU2 only."""
from __future__ import annotations
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
import signal
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'tools')]
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')

import numpy as np
import torch
from pro_sc53_gpu2_runtime import GPU_UUID,lease
from static_trunk_v5_audit_utils import checkpoint_static_state,static_trunk_from_checkpoint_cfg,autocast_context
from evaluate_static_gate12_u8_decision import checkpoint_cfg_ns
from multiflowdock.models.static_sc53 import ARCHITECTURE_ID,ROUTING_PROTOCOL
from multiflowdock.models.static_center import center_from_logits
from multiflowdock.train.static_sc53_runtime import migrate_parent,make_optimizer,phase_for_epoch,set_epoch_learning_rates
from multiflowdock.train.static_sc53_data import FrozenSC53Data
from multiflowdock.train.static_sc53_loss import build_site_targets,site_objectives,auxiliary_objectives,interface_preservation
from multiflowdock.dynamic_v2.recovery import capture_rng_state,restore_rng_state

OBJECTIVE='sc53-instance-rolecontext-uidmean-v2'


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.pending')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False));temp.replace(path)


def append_json(path,value):
    with path.open('a') as f:f.write(json.dumps(value,allow_nan=False)+'\n')


def atomic_save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.pending')
    torch.save(value,temporary);temporary.replace(path)


def ratio(mask,truth,known):
    tp=int((mask & truth & known).sum())
    return dict(recall=tp/max(int((truth & known).sum()),1),
                precision=tp/max(int((mask & known).sum()),1),selected_n=int(mask.sum()))


def score_result(result,target,teacher,positions):
    old_center=center_from_logits(teacher.center_logits_res,positions,
        torch.zeros(len(positions),device=positions.device,dtype=torch.long),1)[0]
    base=dict(parent_center_error_A=float((old_center-target.center).norm()),
              parent_role=ratio(teacher.broad_res_mask,target.role,target.role_known),
              candidate_n=len(result.candidates),retained_n=len(result.retained_indices),
              abstain=result.abstain,ambiguous=result.ambiguous,top_tie_n=len(result.top_tie_indices))
    if result.selected is not None:
        p=result.selected
        base.update(center_error_A=float((p.center-target.center).norm()),
            role=ratio(p.role_mask,target.role,target.role_known),
            context=ratio(p.context_mask,target.context,target.context_known))
    else:base.update(center_error_A=None,role=None,context=None)
    if result.top_tie_indices:
        distances=[float((result.candidates[i].center-target.center).norm()) for i in result.top_tie_indices]
        base.update(tied_center_error_lower_A=min(distances),tied_center_error_upper_A=max(distances))
    return base


def evaluate(model,parent,data,output,epoch,device):
    path=output/f'evaluation_epoch{epoch:02d}.jsonl'
    existing=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    by_uid={r['UID']:r for r in existing}
    if len(by_uid)!=len(existing) or not set(by_uid)<={r['UID'] for r in data.rows}:
        raise ValueError('SC53_EVALUATION_UID_CONFLICT')
    if any(r['epoch']!=epoch for r in existing):raise ValueError('SC53_EVALUATION_EPOCH_CONFLICT')
    model.eval()
    results=existing
    data.prefetch_inputs([i for i,r in enumerate(data.rows) if r['UID'] not in by_uid])
    with torch.no_grad():
        for index,row in enumerate(data.rows):
            if row['UID'] in by_uid:continue
            kwargs,topology=data.forward_inputs(index)
            if index+1<len(data.rows):data.stage_next_input(index+1)
            with autocast_context(device):
                teacher=parent(**kwargs);result=model(**kwargs,**topology)
            _,inputs,targets=data.loss_inputs(index)
            target=build_site_targets(inputs,targets)
            record=dict(UID=row['UID'],id=row['id'],actual_chain_n=row['actual_chain_n'],epoch=epoch,
                        **score_result(result,target,teacher,inputs['prot_res_pos']))
            append_json(path,record);results.append(record)
            del result,teacher
    unique=[r for r in results if r['center_error_A'] is not None]
    summary=dict(epoch=epoch,UID_n=len(results),unique_top1_n=len(unique),
        abstain_n=sum(r['abstain'] for r in results),ambiguous_n=sum(r['ambiguous'] for r in results),
        parent_center_mean_A=sum(r['parent_center_error_A'] for r in results)/len(results),
        unique_top1_center_mean_A=sum(r['center_error_A'] for r in unique)/len(unique) if unique else None,
        unique_top1_center_le2_n=sum(r['center_error_A']<=2 for r in unique),
        mean_candidates=sum(r['candidate_n'] for r in results)/len(results),
        scope='training-panel fit, not independent generalization')
    write_json(output/f'evaluation_epoch{epoch:02d}_summary.json',summary)
    return summary


def checkpoint_payload(model,optimizer,contract,epoch,slot,updates,device,evaluation_pending=False):
    return dict(format='sc53-standalone-exact-resume-v1',architecture_id=ARCHITECTURE_ID,
        objective_id=OBJECTIVE,model=model.state_dict(),optimizer=optimizer.state_dict(),
        rng=capture_rng_state(device),epoch=epoch,sample_slot=slot,optimizer_updates=updates,
        contract=contract,precision='BF16; FP32 losses/probabilities/optimizer',scaler=None,
        evaluation_pending=evaluation_pending)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--panel',type=Path,required=True)
    p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint-dir',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--until-epoch',type=int,choices=(2,4,10),default=10,
        help='Execution boundary only; immutable total contract remains 10 natural epochs')
    p.add_argument('--seed',type=int,default=20261111)
    a=p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=GPU_UUID
    if not a.resume:a.output.mkdir(parents=True,exist_ok=False)
    elif not a.output.is_dir():raise ValueError('SC53_RESUME_OUTPUT_MISSING')
    rows=json.loads(a.panel.read_text())['training']
    if len(rows)!=100 or len({r['UID'] for r in rows})!=100 or sum(r['actual_chain_n']==1 for r in rows)!=50:
        raise ValueError('SC53_FROZEN100_50_50_REQUIRED')
    contract=dict(architecture_id=ARCHITECTURE_ID,routing_protocol=ROUTING_PROTOCOL,objective_id=OBJECTIVE,parent=str(a.parent),
        UID_builds=[(r['UID'],r['build_uid']) for r in rows],epochs=10,phases=[2,2,6],
        effective_batch=8,tail_batch=4,natural_updates_per_epoch=13,precision='bf16',deterministic_algorithms=True,seed=a.seed,
        Dynamic_updates=0,data_selection='frozen 50 single + 50 multi; no replacement')
    # JSON-list normalization makes saved/loaded contracts compare identically.
    contract=json.loads(json.dumps(contract))
    stopped=False
    def request_stop(*_):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    started=time.time();updates=0;last_saved_updates=0;epoch=0;slot=0
    try:
        with lease(a.output) as allocation:
            write_json(a.output/'resources.json',allocation)
            torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
            random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
            device=torch.device('cuda:0')
            checkpoint,state=checkpoint_static_state(a.parent)
            parent=static_trunk_from_checkpoint_cfg(checkpoint).eval()
            parent.load_state_dict(state,strict=True);parent.to(device).requires_grad_(False)
            model,migration=migrate_parent(parent)
            optimizer=make_optimizer(model)
            recovery=a.checkpoint_dir/'training_state_latest.pt'
            pending_evaluation=False
            if a.resume:
                saved=torch.load(recovery,map_location='cpu',weights_only=False)
                if saved['contract']!=contract or saved['format']!='sc53-standalone-exact-resume-v1':
                    raise ValueError('SC53_RESUME_CONTRACT_MISMATCH')
                model.load_state_dict(saved['model'],strict=True)
                optimizer.load_state_dict(saved['optimizer'])
                epoch,slot,updates=saved['epoch'],saved['sample_slot'],saved['optimizer_updates']
                restore_rng_state(saved['rng'],device);last_saved_updates=updates
                pending_evaluation=saved.get('evaluation_pending',False)
                del saved
            write_json(a.output/'contract.json',contract);write_json(a.output/'migration.json',migration)
            data=FrozenSC53Data(rows,device,checkpoint_cfg_ns(checkpoint))
            if pending_evaluation:
                model.set_phase(phase_for_epoch(epoch-1))
                evaluation=evaluate(model,parent,data,a.output,epoch,device)
                write_json(a.output/'latest_evaluation.json',evaluation)
                atomic_save(recovery,checkpoint_payload(model,optimizer,contract,epoch,0,updates,device))
            for current in range(epoch,a.until_epoch):
                epoch=current
                phase=phase_for_epoch(current);model.set_phase(phase)
                order=torch.randperm(100,generator=torch.Generator().manual_seed(a.seed+current)).tolist()
                start_slot=slot if current==epoch else 0
                data.prefetch_inputs(order[start_slot:])
                for group_start in range(start_slot,100,8):
                    indices=order[group_start:group_start+8]
                    set_epoch_learning_rates(optimizer,current,group_start//8,13)
                    optimizer.zero_grad(set_to_none=True)
                    records=[]
                    for micro,index in enumerate(indices):
                        item_started=time.perf_counter()
                        row=rows[index]
                        write_json(a.output/'state.json',dict(status='TRAINING',epoch=current+1,phase=phase,
                            sample_slot=group_start+micro,optimizer_updates=updates,id=row['id'],UID=row['UID']))
                        kwargs,topology=data.forward_inputs(index)
                        next_slot=group_start+micro+1
                        if next_slot<100:data.stage_next_input(order[next_slot])
                        input_ready=time.perf_counter()
                        with torch.no_grad(),autocast_context(device):teacher=parent(**kwargs)
                        with autocast_context(device):result=model(**kwargs,**topology)
                        forward_ready=time.perf_counter()
                        legacy,inputs,targets=data.loss_inputs(index)
                        target=build_site_targets(inputs,targets)
                        terms,site=site_objectives(result,target)
                        keep,keep_stats=interface_preservation(result,target,teacher,inputs['prot_res_pos'],site['matched_indices'])
                        terms.update(keep);site.update(keep_stats)
                        auxiliary,aux_stats=auxiliary_objectives(result,legacy,inputs,targets,data.cfg,teacher=teacher)
                        loss=sum(terms.values())+(sum(auxiliary.values()) if phase=='C' else 0)
                        if not torch.isfinite(loss):raise ValueError('SC53_NONFINITE_LOSS:'+row['id'])
                        (loss/len(indices)).backward()
                        records.append(dict(epoch=current+1,phase=phase,UID=row['UID'],id=row['id'],
                            loss=float(loss.detach()),terms={k:float(v.detach()) for k,v in dict(terms,**auxiliary).items()},
                            site=site,auxiliary=aux_stats,
                            timing_seconds=dict(input_wait=input_ready-item_started,forward=forward_ready-input_ready,
                                target_loss_backward=time.perf_counter()-forward_ready,total=time.perf_counter()-item_started),
                            completed_unix=time.time()))
                        del result,teacher,loss,terms,keep,auxiliary
                    norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
                    optimizer.step();updates+=1;slot=group_start+len(indices)
                    for record in records:
                        record.update(optimizer_update=updates,committed=True,grad_norm=float(norm))
                        append_json(a.output/'metrics.jsonl',record)
                    if updates%5==0 or slot==100 or stopped or (a.output/'stop.request').exists():
                        next_epoch,next_slot=(current+1,0) if slot==100 else (current,slot)
                        atomic_save(recovery,checkpoint_payload(model,optimizer,contract,next_epoch,next_slot,updates,device,
                            evaluation_pending=slot==100))
                        last_saved_updates=updates
                    if stopped or (a.output/'stop.request').exists():
                        write_json(a.output/'stopped.json',dict(status='GRACEFULLY_STOPPED',optimizer_updates=updates,
                            epoch=current+1,sample_slot=slot,checkpoint=str(recovery)));return
                # Independent full evaluation after each complete natural pass.
                evaluation=evaluate(model,parent,data,a.output,current+1,device)
                atomic_save(a.checkpoint_dir/f'epoch{current+1:02d}_weights.pt',dict(model=model.state_dict(),
                    architecture_id=ARCHITECTURE_ID,objective_id=OBJECTIVE,epoch=current+1,parent=str(a.parent)))
                write_json(a.output/'latest_evaluation.json',evaluation)
                atomic_save(recovery,checkpoint_payload(model,optimizer,contract,current+1,0,updates,device))
                slot=0
            final_name='completion.json' if a.until_epoch==10 else f'boundary_epoch{a.until_epoch:02d}.json'
            write_json(a.output/final_name,dict(status=('FIXED100_TEN_NATURAL_EPOCHS_COMPLETE' if a.until_epoch==10
                else 'SC53_PHASE_BOUNDARY_SAVED_AWAITING_NEXT_PHASE_QUALIFICATION'),
                UID_n=100,epochs=a.until_epoch,formal_exposures=a.until_epoch*100,optimizer_updates=updates,physical_GPU=2,
                elapsed_seconds=time.time()-started,checkpoint=str(recovery),Dynamic_updates=0))
    except BaseException as exc:
        write_json(a.output/'failure.json',dict(status='FAILED_PRESERVED_LAST_COMPLETE_RECOVERY',error=repr(exc),
            traceback=traceback.format_exc(),optimizer_updates=updates,last_saved_updates=last_saved_updates,
            epoch=epoch,sample_slot=slot,elapsed_seconds=time.time()-started))
        raise


if __name__=='__main__':main()
