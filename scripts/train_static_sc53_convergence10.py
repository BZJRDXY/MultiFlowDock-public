"""Fixed10 fitting/convergence diagnostic with complete candidate audit, GPU2."""
from __future__ import annotations
import argparse,json,os,random,signal,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'tools')]
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
import numpy as np
import torch
from pro_sc53_gpu2_runtime import GPU_UUID,lease
from train_static_sc53 import write_json,append_json,atomic_save
from static_trunk_v5_audit_utils import checkpoint_static_state,static_trunk_from_checkpoint_cfg,autocast_context
from evaluate_static_gate12_u8_decision import checkpoint_cfg_ns
from multiflowdock.train.static_sc53_runtime import migrate_parent,make_optimizer
from multiflowdock.train.static_sc53_data import FrozenSC53Data
from multiflowdock.train.static_sc53_loss import build_site_targets,site_objectives,auxiliary_objectives,interface_preservation
from multiflowdock.train.static_sc53_candidate_audit import audit_candidates
from multiflowdock.dynamic_v2.recovery import capture_rng_state,restore_rng_state


def capacity_mode(model,phase='C'):
    model.set_phase(phase)
    for module in model.modules():
        if isinstance(module,torch.nn.Dropout):module.p=0.
        if hasattr(module,'ligand_geometry_dropout'):module.ligand_geometry_dropout=0.


def losses_for(result,teacher,legacy,inputs,targets,cfg,phase='C'):
    target=build_site_targets(inputs,targets)
    terms,stats=site_objectives(result,target)
    keep,keep_stats=interface_preservation(result,target,teacher,inputs['prot_res_pos'],stats['matched_indices'])
    auxiliary,aux_stats=auxiliary_objectives(result,legacy,inputs,targets,cfg,teacher=teacher)
    terms.update(keep);stats.update(keep_stats)
    total=sum(terms.values())+(sum(auxiliary.values()) if phase=='C' else 0)
    terms.update(auxiliary)
    return total,terms,stats,aux_stats,target


def plateau(history):
    if len(history)<4 or history[-1]['epoch']<15:return False
    values=history[-4:]
    # Stable bad solutions are explicitly possible: this is not a success gate.
    for before,after in zip(values,values[1:]):
        if abs(after['objective_mean']-before['objective_mean'])>1e-3*max(1.,abs(before['objective_mean'])):return False
        if after['unique_top1_n']!=before['unique_top1_n']:return False
        for key,tol in [('selected_error_mean_A',.02),('role_F2_mean',.005),('context_F2_mean',.005)]:
            if before[key] is None or after[key] is None or abs(after[key]-before[key])>tol:return False
        if sum(before['selected_indices'].get(uid)==index for uid,index in after['selected_indices'].items())<9:return False
    return True


def diagnostic_phase(mode,epoch,warmup=5):
    return ('B' if epoch<warmup else 'C') if mode=='STAGED' else mode


def staged_plateau(history):
    if len(history)<4 or any(x.get('phase')!='C' for x in history[-4:]):return False
    values=history[-4:]
    for before,after in zip(values,values[1:]):
        if abs(after['objective_mean']-before['objective_mean'])>1e-3*max(1.,abs(before['objective_mean'])):return False
        if after['unique_top1_n']!=before['unique_top1_n']:return False
        for key,tol in [('selected_error_mean_A',.02),('role_F2_mean',.005),('context_F2_mean',.005)]:
            if before[key] is None or after[key] is None or abs(after[key]-before[key])>tol:return False
        stable=0
        for uid,center in after['selected_centers'].items():
            old=before['selected_centers'].get(uid)
            if center is None or old is None:stable+=int(center is None and old is None)
            elif sum((u-v)**2 for u,v in zip(center,old))<=.05**2:stable+=1
        if stable<9:return False
    return True


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('panel','parent','initial-state','output','checkpoint-dir'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--epochs',type=int,default=50);p.add_argument('--seconds',type=int,default=7200)
    p.add_argument('--phase',choices=('B','C','STAGED'),default='C',help='STAGED: short B warmup then C full fine-tuning')
    p.add_argument('--warmup-epochs',type=int,default=5)
    p.add_argument('--resume',action='store_true');a=p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=GPU_UUID
    if not a.resume:a.output.mkdir(parents=True,exist_ok=False)
    rows=json.loads(a.panel.read_text())['training']
    if len(rows)!=10 or len({r['UID'] for r in rows})!=10 or sum(r['actual_chain_n']==1 for r in rows)!=5:
        raise ValueError('FIXED10_FIVE_SINGLE_FIVE_MULTI_REQUIRED')
    if not 1<=a.epochs<=50 or not 1<=a.seconds<=7200:raise ValueError('FIXED10_BUDGET_LIMIT')
    if a.phase=='STAGED' and not 1<=a.warmup_epochs<min(a.epochs,11):raise ValueError('SHORT_WARMUP_REQUIRED')
    contract=dict(format='sc53-fixed10-convergence-v1',panel=rows,source_state=str(a.initial_state),
        epochs_max=a.epochs,GPU_seconds_max=a.seconds,batch_size=1,accumulation=2,
        phase=('B_then_C' if a.phase=='STAGED' else 'readout_B' if a.phase=='B' else 'all_trunk_C'),
        warmup_epochs=a.warmup_epochs if a.phase=='STAGED' else None,
        capacity_profile='dropout and geometry dropout off; unchanged targets/loss/weight_decay',
        seed=20261112,eval_every=5,objective='sc53-instance-rolecontext-uidmean-v2_observed-score-mask-v1',
        schedule='base LR constant first half then cosine to0.1; inherited Adam moments',
        candidate_rule='unchanged; no candidate pruning or GT-forward input',
        claim_boundary='small-panel fitability, not generalization or Dynamic docking success')
    stopped=False
    def stop(*_):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    history=[];updates=0;exposures=0;epoch=0;slot=0;elapsed_before=0.
    try:
        with lease(a.output) as allocation:
            begun=time.time();write_json(a.output/'resources.json',allocation)
            torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
            random.seed(20261112);np.random.seed(20261112);torch.manual_seed(20261112)
            device=torch.device('cuda:0')
            parent_checkpoint,parent_state=checkpoint_static_state(a.parent)
            parent=static_trunk_from_checkpoint_cfg(parent_checkpoint).eval()
            parent.load_state_dict(parent_state,strict=True);parent.to(device).requires_grad_(False)
            model,migration=migrate_parent(parent);optimizer=make_optimizer(model)
            recovery=a.checkpoint_dir/'training_state_latest.pt'
            source=torch.load(recovery if a.resume else a.initial_state,map_location='cpu',weights_only=False)
            model.load_state_dict(source['model'],strict=True);optimizer.load_state_dict(source['optimizer'])
            if a.resume:
                if source['contract']!=contract:raise ValueError('FIXED10_RESUME_CONTRACT_MISMATCH')
                epoch,slot,updates,exposures=source['epoch'],source['sample_slot'],source['local_updates'],source['local_exposures']
                history=source['history'];elapsed_before=source['elapsed_GPU_seconds']
                source_updates=source['source_formal_updates']
            else:
                source_updates=source.get('source_formal_updates',source.get('optimizer_updates'))
                prior_diagnostic_updates=source.get('local_updates',0)
                prior_diagnostic_exposures=source.get('local_exposures',0)
                elapsed_before=source.get('elapsed_GPU_seconds',0.) if source.get('format')=='sc53-fixed10-convergence-v1' else 0.
            restore_rng_state(source['rng'],device);del source
            active_phase=diagnostic_phase(a.phase,epoch,a.warmup_epochs)
            capacity_mode(model,active_phase)
            write_json(a.output/'contract.json',contract)
            write_json(a.output/'initialization.json',dict(source=str(a.initial_state),source_formal_updates=source_updates,
                model_strict_loaded=True,Adam_inherited=True,local_updates_start=updates,
                inherited_prior_diagnostic_updates=prior_diagnostic_updates if not a.resume else None,
                inherited_prior_diagnostic_exposures=prior_diagnostic_exposures if not a.resume else None,
                inherited_elapsed_GPU_seconds=elapsed_before,
                changed_population_is_not_exact_resume_of_fixed100=True,migration=migration))
            data=FrozenSC53Data(rows,device,checkpoint_cfg_ns(parent_checkpoint))
            data.prefetch_inputs(range(10))
            elapsed=lambda:elapsed_before+time.time()-begun
            def save(ep,sl):
                atomic_save(recovery,dict(format=contract['format'],contract=contract,model=model.state_dict(),
                    optimizer=optimizer.state_dict(),rng=capture_rng_state(device),epoch=ep,sample_slot=sl,
                    local_updates=updates,local_exposures=exposures,source_formal_updates=source_updates,
                    history=history,elapsed_GPU_seconds=elapsed(),precision='BF16/FP32 reductions',scaler=None))
            def evaluate(ep):
                model.eval();records=[]
                path=a.output/f'evaluation_epoch{ep:03d}.jsonl'
                if path.exists():raise ValueError('EVALUATION_EXISTS_NO_OVERWRITE')
                with torch.no_grad():
                    for i,row in enumerate(rows):
                        start=time.perf_counter();kwargs,topology=data.forward_inputs(i)
                        with autocast_context(device):teacher=parent(**kwargs);result=model(**kwargs,**topology)
                        legacy,inputs,targets=data.loss_inputs(i)
                        loss,terms,stats,aux,target=losses_for(result,teacher,legacy,inputs,targets,data.cfg,active_phase)
                        summary,candidates=audit_candidates(result,target)
                        record=dict(UID=row['UID'],id=row['id'],epoch=ep,phase=active_phase,local_updates=updates,
                            objective=float(loss),losses={k:float(v) for k,v in terms.items()},
                            supervision=stats,geometry=aux,candidate_audit=summary,candidates=candidates,
                            wall_seconds=time.perf_counter()-start)
                        append_json(path,record);records.append(record)
                        write_json(a.output/'state.json',dict(status='EVALUATING',epoch=ep,completed=len(records),
                            UID_n=10,local_updates=updates,elapsed_GPU_seconds=elapsed()))
                        del result,teacher,loss,terms
                selected=[r['candidate_audit'] for r in records if r['candidate_audit']['selected_index'] is not None]
                mean=lambda key:sum(x[key] for x in selected)/len(selected) if selected else None
                summary=dict(epoch=ep,phase=active_phase,local_updates=updates,local_exposures=exposures,
                    objective_mean=sum(r['objective'] for r in records)/10,unique_top1_n=len(selected),
                    selected_error_mean_A=mean('selected_center_error_A'),role_F2_mean=mean('selected_role_F2'),
                    context_F2_mean=mean('selected_context_F2'),
                    selected_indices={r['UID']:r['candidate_audit']['selected_index'] for r in records},
                    selected_centers={r['UID']:(r['candidates'][r['candidate_audit']['selected_index']]['center']
                        if r['candidate_audit']['selected_index'] is not None else None) for r in records},
                    descriptive_usable_n=sum(r['candidate_audit']['selected_usable'] for r in records),
                    has_usable_candidate_n=sum(r['candidate_audit']['usable_candidate_n']>0 for r in records),
                    mean_candidates=sum(r['candidate_audit']['candidate_n'] for r in records)/10,
                    elapsed_GPU_seconds=elapsed())
                history.append(summary);write_json(a.output/'latest_evaluation.json',summary)
                append_json(a.output/'evaluation_history.jsonl',summary)
                capacity_mode(model,active_phase)
                return summary
            if not history:
                evaluate(0);save(0,0)
                write_json(a.output/'baseline_ready.json',dict(status='FIXED10_BASELINE_COMPLETE',UID_n=10,
                    source_formal_updates=source_updates,elapsed_GPU_seconds=elapsed()))
            reason='MAX_EPOCHS_NOT_A_CONVERGENCE_CLAIM'
            for current in range(epoch,a.epochs):
                active_phase=diagnostic_phase(a.phase,current,a.warmup_epochs)
                capacity_mode(model,active_phase)
                order=torch.randperm(10,generator=torch.Generator().manual_seed(20261112+current)).tolist()
                begin_slot=slot if current==epoch else 0
                for group_start in range(begin_slot,10,2):
                    if stopped or elapsed()>=a.seconds:
                        reason='USER_STOP' if stopped else 'GPU_TIME_LIMIT_NOT_A_CONVERGENCE_CLAIM';save(current,group_start);break
                    scale=(1. if current<a.epochs/2 else .1+.9*(1+np.cos(np.pi*((current-a.epochs/2)+(group_start/10))/(a.epochs/2)))/2)
                    for group in optimizer.param_groups:group['lr']=group['base_lr']*scale
                    optimizer.zero_grad(set_to_none=True);batch_records=[]
                    group_rng=capture_rng_state(device)
                    for i in order[group_start:group_start+2]:
                        row=rows[i];started=time.perf_counter()
                        kwargs,topology=data.forward_inputs(i)
                        write_json(a.output/'state.json',dict(status='TRAINING',phase=active_phase,epoch=current+1,id=row['id'],
                            local_updates=updates,local_exposures=exposures,elapsed_GPU_seconds=elapsed()))
                        counts=dict(global_passes=0,local_pairformer_calls=0)
                        def global_count(*_):counts['global_passes']+=1
                        def local_count(*_):counts['local_pairformer_calls']+=1
                        hg=model.global_pair_mixer.register_forward_hook(global_count)
                        hl=model.local_pairformer.register_forward_hook(local_count)
                        torch.cuda.reset_peak_memory_stats()
                        with torch.no_grad(),autocast_context(device):teacher=parent(**kwargs)
                        def progress(index,total):
                            if index%10==0:
                                write_json(a.output/'state.json',dict(status='FORWARD',phase=active_phase,
                                    epoch=current+1,id=row['id'],candidate_index=index,candidate_n=total,
                                    local_updates=updates,local_exposures=exposures,elapsed_GPU_seconds=elapsed()))
                        with autocast_context(device):result=model(**kwargs,**topology,sc53_progress=progress)
                        hg.remove();hl.remove()
                        legacy,inputs,targets=data.loss_inputs(i)
                        loss,terms,stats,aux,target=losses_for(result,teacher,legacy,inputs,targets,data.cfg,active_phase)
                        if not torch.isfinite(loss):raise ValueError('NONFINITE_LOSS:'+row['id'])
                        write_json(a.output/'state.json',dict(status='BACKWARD',phase=active_phase,
                            epoch=current+1,id=row['id'],candidate_n=len(result.candidates),
                            local_updates=updates,local_exposures=exposures,elapsed_GPU_seconds=elapsed()))
                        (loss/2).backward();torch.cuda.synchronize()
                        record=dict(UID=row['UID'],id=row['id'],phase=active_phase,epoch=current+1,loss=float(loss.detach()),
                            losses={k:float(v.detach()) for k,v in terms.items()},candidate_n=len(result.candidates),
                            source_memberships=dict(__import__('collections').Counter(s for p in result.candidates for s in p.hypothesis.sources)),
                            forward_calls=counts,supervision=stats,geometry=aux,
                            wall_seconds=time.perf_counter()-started,peak_GPU_bytes=torch.cuda.max_memory_allocated())
                        batch_records.append(record);del result,teacher,loss,terms
                        if stopped:
                            # Do not invent a smaller effective batch on stop.
                            # Keep previous committed model/Adam and rewind the
                            # incomplete group's random tape for later replay.
                            optimizer.zero_grad(set_to_none=True)
                            restore_rng_state(group_rng,device);save(current,group_start)
                            write_json(a.output/'uncommitted_stop.json',dict(reason='USER_STOP_AFTER_MICRO',
                                attempted_records=batch_records,local_updates=updates,local_exposures=exposures))
                            write_json(a.output/'completion.json',dict(status='FIXED10_CONVERGENCE_DIAGNOSTIC_STOPPED',
                                reason='USER_STOP',source_formal_updates=source_updates,local_updates=updates,
                                local_exposures=exposures,elapsed_GPU_seconds=elapsed(),physical_GPU=2))
                            data._executor.shutdown(wait=True)
                            return
                    group_grad={}
                    for name,param in model.named_parameters():
                        if param.grad is None:continue
                        group='new' if name.startswith(('site_score.','site_membership.')) else 'center' if name.startswith('center_head.') else 'shared'
                        group_grad[group]=group_grad.get(group,0.)+float(param.grad.float().square().sum())
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    optimizer.step();updates+=1;exposures+=len(batch_records)
                    slot=group_start+len(batch_records)
                    for record in batch_records:
                        record.update(local_update=updates,source_formal_updates=source_updates,committed=True,
                            preclip_group_grad_sq=group_grad,preclip_grad_norm=float(norm))
                        append_json(a.output/'training_metrics.jsonl',record)
                    save(current+1,0) if group_start+2==10 else save(current,group_start+2)
                else:
                    slot=0
                    if (current+1)%5==0 or current+1==a.epochs or (a.phase=='STAGED' and active_phase=='C'):
                        evaluate(current+1);save(current+1,0)
                        converged=staged_plateau(history) if a.phase=='STAGED' else plateau(history)
                        if converged:reason='PLATEAU_STABILITY_NOT_NECESSARILY_SUCCESS';break
                    continue
                break
            final=dict(status='FIXED10_CONVERGENCE_DIAGNOSTIC_STOPPED',reason=reason,
                source_formal_updates=source_updates,local_updates=updates,local_exposures=exposures,
                elapsed_GPU_seconds=elapsed(),latest_evaluation=history[-1] if history else None,
                converged_by_declared_plateau=reason=='PLATEAU_STABILITY_NOT_NECESSARILY_SUCCESS',
                no_generalization_or_Dynamic_success_claim=True,physical_GPU=2)
            # Preserve the last in-budget state even when stop is mid-epoch.
            if reason=='MAX_EPOCHS_NOT_A_CONVERGENCE_CLAIM' or reason=='PLATEAU_STABILITY_NOT_NECESSARILY_SUCCESS':
                save(current+1,0)
            write_json(a.output/'completion.json',final)
            data._executor.shutdown(wait=True)
    except BaseException as exc:
        write_json(a.output/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),local_updates=updates,
            local_exposures=exposures,epoch=epoch,sample_slot=slot))
        raise


if __name__=='__main__':main()
