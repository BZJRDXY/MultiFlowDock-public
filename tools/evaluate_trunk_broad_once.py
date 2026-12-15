"""One Broad evaluation of a saved GPU3 state, without training."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import statistics
import sys
import time
from zoneinfo import ZoneInfo


def put(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.pending')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(path)


def coverage(selected,positive,known):
    selected,positive,known=map(set,(selected,positive,known))
    if not positive.issubset(known):raise ValueError('POSITIVE_REFERENCE_MUST_BE_KNOWN')
    hit=selected&positive
    return dict(target_n=len(positive),retained_target_n=len(hit),
        recall=len(hit)/len(positive) if positive else None,
        complete=(hit==positive) if positive else None,
        missed_indices=sorted(positive-selected),
        known_background_retained=len((selected&known)-positive),
        unknown_retained=len(selected-known))


def stable_link(source,destination):
    """Trainer publishes by replace; a hard link freezes that complete inode."""
    os.link(source,destination)
    st=destination.stat()
    return dict(source=str(source),snapshot=str(destination),bytes=st.st_size,
        inode=st.st_ino,device=st.st_dev,selection='latest complete saved state at execution time')


def freeze_latest(args):
    config=json.loads((args.run/'recipe_eval5.json').read_text())
    source=Path(config['component_checkpoint_root'])/'training_state_latest.pt'
    binding=stable_link(source,args.output/'checkpoint_readonly_link.pt')
    binding['selected_at']=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    put(args.output/'checkpoint_link_selection.json',binding)


def risk_cohort(rows, records):
    """Select the two disjoint epoch-9 risk classes in original population order."""
    if len(records)!=len(rows):raise ValueError('BASELINE_POPULATION_INCOMPLETE')
    chosen=[]
    for i,(row,old) in enumerate(zip(rows,records)):
        if (old['status']!='MEASURED' or (row['UID'],row['build_uid'])!=(old['UID'],old['build_uid'])):
            raise ValueError('BASELINE_UID_BUILD_OR_ORDER_CHANGED')
        ref=old['selected_reference']
        if not ref or ref['recall'] is None:raise ValueError('BASELINE_REFERENCE_UNAVAILABLE')
        chains=ref['target_chain_coverage']
        if ref['recall']<.8:
            chosen.append((i,'LOW_TOTAL_RECALL',row))
        elif len(chains)>1 and any(v['retained_n']==0 for v in chains.values()):
            chosen.append((i,'HIDDEN_CHAIN_MISS',row))
    return chosen


def summarize(records,population):
    measured=[r for r in records if r['status']=='MEASURED']
    result=dict(population=population,attempted=len(records),measured=len(measured),
        unavailable=len(records)-len(measured),NN_training_updates=0,Denoiser_calls=0,
        all_samples_measured=len(measured)==population)
    for field in ('original_reference','selected_reference','best_legal_reference','legal_union'):
        values=[r[field]['recall'] for r in measured if r.get(field) and r[field]['recall'] is not None]
        result[field]=dict(n=len(values),mean=statistics.mean(values) if values else None,
            median=statistics.median(values) if values else None,
            ge80=sum(v>=.8 for v in values),ge90=sum(v>=.9 for v in values),
            ge95=sum(v>=.95 for v in values),complete=sum(v==1 for v in values),
            lt50=sum(v<.5 for v in values),zero=sum(v==0 for v in values))
    if measured:
        total=sum(r['receptor_n'] for r in measured);kept=sum(r['broad_n'] for r in measured)
        pairs=sum(r['ligand_n']*r['receptor_n'] for r in measured)
        selected_pairs=sum(r['ligand_n']*r['broad_n'] for r in measured)
        result['workspace']=dict(mean_receptor_n=total/len(measured),mean_broad_n=kept/len(measured),
            mean_per_case_retained_fraction=statistics.mean(r['broad_n']/r['receptor_n'] for r in measured),
            total_residue_retained_fraction=kept/total,
            original_atom_residue_pairs=pairs,Broad_atom_residue_pairs=selected_pairs,
            pair_retained_fraction=selected_pairs/pairs)
        result['lowest_selected_coverage']=[dict(UID=r['UID'],id=r['id'],
            recall=r['selected_reference']['recall'],broad_n=r['broad_n'],receptor_n=r['receptor_n'])
            for r in sorted((r for r in measured if r.get('selected_reference') and r['selected_reference']['recall'] is not None),
                key=lambda r:r['selected_reference']['recall'])[:30]]
    return result


def execute(args):
    # GPU3 source/model is read-only. No imports/CUDA reservation during wait.
    sys.path[:0]=[str(args.source),str(args.source/'scripts'),str(args.source/'tools')]
    from train_retained_fit100_ddp import GPU_UUIDS
    from diagnose_trunk_global_information_flow import lease
    os.environ['CUDA_VISIBLE_DEVICES']=GPU_UUIDS[args.gpu]
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    while True:
        if (args.output/'cancel.request').exists():
            put(args.output/'completion.json',dict(status='CANCELLED_BEFORE_GPU',training_updates=0));return
        try:
            with lease(args.output,args.gpu,GPU_UUIDS[args.gpu]):
                evaluate(args)
            return
        except BlockingIOError:
            if args.risk_baseline:raise
            put(args.output/'state.json',dict(status='WAITING_FOR_GPU2_OR_COOPERATIVE_LOCK',time=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()))
        except ValueError as error:
            if str(error)!='DIAGNOSTIC_GPU_NOT_IDLE' or args.risk_baseline:raise
            put(args.output/'state.json',dict(status='WAITING_FOR_GPU2_IDLE',time=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()))
        # Never preempt another owner or use a different GPU.
        time.sleep(20)


def evaluate(args):
    import torch
    from static_trunk_v5_audit_utils import checkpoint_static_state,static_trunk_from_checkpoint_cfg
    from evaluate_static_gate12_u8_decision import checkpoint_cfg_ns
    from multiflowdock.models.static_retained_instance import migrate_parent
    from multiflowdock.train.static_instance_reference_data import InstanceReferenceData
    from multiflowdock.train.static_instance_policy import ORIGINAL_ONLY
    from multiflowdock.train.static_instance_references import reference_plan
    from multiflowdock.train.static_dp53 import build_pocket_targets
    from train_static_dp53 import configure_precision
    torch.set_num_threads(4);torch.manual_seed(20261118);torch.use_deterministic_algorithms(True)
    configure_precision('fp32');device=torch.device('cuda:0')
    started=time.monotonic();calls=0;data=None;records=[]
    try:
        snapshot=args.output/'checkpoint_readonly_link.pt'
        binding=json.loads((args.output/'checkpoint_link_selection.json').read_text())
        state=torch.load(snapshot,map_location='cpu',weights_only=False,mmap=True)
        recipe=state['contract']['recipe'];rows=state['contract']['rows']
        if recipe['output']!=str(args.run/'training'):
            raise ValueError('FOREIGN_TRAINING_STATE')
        if len(rows)!=4246 or len({r['UID'] for r in rows})!=4246:raise ValueError('EXPECTED_ALL4246_GPU3_TRAINING_POPULATION')
        full_n=len(rows);seed_epoch=state['epoch']
        cohort=[(i,None,row) for i,row in enumerate(rows)]
        if args.risk_baseline:
            if (state['updates']!=args.expected_update or state.get('evaluation_phase')!='global'
                    or state['contract']['precision']!='fp32'):
                raise ValueError('EXPECTED_STOPPED_GLOBAL_FP32_CHECKPOINT')
            base=json.loads((args.risk_baseline/'completion.json').read_text())
            if (base['status']!='COMPLETE_ALL4246' or base['checkpoint']['updates']!=38214):
                raise ValueError('EXPECTED_ORIGINAL_EPOCH9_BASELINE')
            with (args.risk_baseline/'results.jsonl').open() as stream:
                cohort=risk_cohort(rows,[json.loads(line) for line in stream])
            group_sizes={group:sum(g==group for _,g,_ in cohort) for group in ('LOW_TOTAL_RECALL','HIDDEN_CHAIN_MISS')}
            if group_sizes!={'LOW_TOTAL_RECALL':230,'HIDDEN_CHAIN_MISS':64}:
                raise ValueError('UNEXPECTED_EPOCH9_RISK_COHORT:'+str(group_sizes))
            seed_epoch=base['checkpoint']['epoch']
            put(args.output/'risk_cohort.json',dict(baseline=str(args.risk_baseline),group_sizes=group_sizes,
                tie_seed_epoch=seed_epoch,full_population=full_n,
                rows=[dict(original_index=i,group=g,UID=x['UID'],build_uid=x['build_uid'],id=x['id']) for i,g,x in cohort]))
        rows=[x for _,_,x in cohort];population=len(rows)
        binding.update(epoch=state['epoch'],updates=state['updates'],slot=state['slot'],
            checkpoint_format=state['contract']['recovery_protocol'],
            loaded_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),source_model_architecture=state['contract']['architecture_id'])
        put(args.output/'checkpoint_selection.json',binding)
        ck,sd=checkpoint_static_state(recipe['parent'])
        parent=static_trunk_from_checkpoint_cfg(ck);parent.load_state_dict(sd,strict=True)
        model,migration=migrate_parent(parent);del parent,sd
        if model.architecture_id!=state['contract']['architecture_id']:raise ValueError('LATEST_ARCHITECTURE_MISMATCH')
        model.load_state_dict(state['model'],strict=True);del state
        model.to(device);model.set_phase('global');model.eval()
        full_policies=recipe.get('instance_reference_policies',{})
        policies={row['UID']:full_policies[row['UID']] for row in rows if row['UID'] in full_policies}
        data=InstanceReferenceData(rows,device,checkpoint_cfg_ns(ck),workers=8,cache_entries=16,
            equivalent_samples={},instance_reference_policies=policies)
        put(args.output/'evaluation_contract.json',dict(population=population,GPU=args.gpu,precision='fp32',
            checkpoint=binding,architecture=migration,forward_scope='encoders + Global + actual two-route Broad only',
            primary_metric='coverage of reference consistent with predicted instance seed; ambiguity remains NA',
            auxiliary_metrics=['strict_original_reference','best_legal_reference_oracle','legal_union'],
            best_legal_is_oracle_diagnostic=True,reference_opens_after_forward=True,
            no_threshold_mask_gate=True,no_curriculum_or_training_writes=True,no_Denoiser=True,
            **({'GPU2_may_continue_after_0800':True} if args.gpu==2 else {'baseline_tie_seed_epoch':seed_epoch})))
        for i,row in enumerate(rows):
            if (args.output/'cancel.request').exists():
                put(args.output/'completion.json',dict(status='CANCELLED_PARTIAL',attempted=len(records),measured=sum(r['status']=='MEASURED' for r in records),population=population));return
            data.prefetch_inputs(range(i,min(len(rows),i+8)))
            kwargs,_=data.forward_inputs(i)
            original_index,group,_=cohort[i]
            seed=int(recipe['seed'])+int(seed_epoch)*full_n+original_index
            generator=torch.Generator(device=device).manual_seed(seed)
            put(args.output/'state.json',dict(status='EVALUATING_BROAD',index=i,done=len(records),population=population,id=row['id'],model_updates=binding['updates'],elapsed_seconds=time.monotonic()-started))
            def forward():
                nonlocal calls
                calls+=1
                with torch.no_grad():return model(**kwargs,seed_generator=generator)
            failure=None
            try:result=forward()
            except torch.OutOfMemoryError as error:failure=str(error)
            if failure is not None:
                import gc
                gc.collect();torch.cuda.empty_cache();generator.manual_seed(seed)
                try:result=forward();failure=None
                except torch.OutOfMemoryError as error:failure=str(error)
            if failure is not None:
                record=dict(UID=row['UID'],build_uid=row['build_uid'],id=row['id'],status='UNMEASURED_OOM',recall=None,error=failure)
                records.append(record)
                with (args.output/'results.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
                continue
            # Targets do not select seeds, TopK indices, routes or features.
            _,inputs,targets=data.loss_inputs(i)
            original=build_pocket_targets(inputs,targets)
            policy=inputs.get('_loss_instance_references')
            if policy and policy['status'] not in ORIGINAL_ONLY:
                plan,_,selected=reference_plan(original,inputs['prot_res_pos'],result.seed_index,result.static,policy['entries'])
                refs=[(p.id,p.site_id,p.target) for p in plan]
            else:refs=[('original','original',original)];selected=0
            ids=inputs.get('prot_res_ids',[])
            if len(ids)==1 and isinstance(ids[0],list):ids=ids[0]
            broad=set(result.workspace_res_mask.nonzero().flatten().cpu().tolist())
            prior=set(result.original_broad_res_mask.nonzero().flatten().cpu().tolist())
            ref_scores=[];union=set();union_known=None
            for ref_id,site_id,target in refs:
                positive=set(target.pocket.nonzero().flatten().cpu().tolist());known=set(target.known.nonzero().flatten().cpu().tolist())
                union|=positive;union_known=known if union_known is None else union_known&known
                score=coverage(broad,positive,known);score['reference_id']=ref_id;score['site_id']=site_id
                score['prior_Broad_recall']=coverage(prior,positive,known)['recall']
                by_chain={}
                if len(ids)==len(result.workspace_res_mask):
                    for index in positive:
                        chain=str(ids[index]).split(':',1)[0]
                        part=by_chain.setdefault(chain,dict(target_n=0,retained_n=0))
                        part['target_n']+=1;part['retained_n']+=index in broad
                    for part in by_chain.values():part['recall']=part['retained_n']/part['target_n']
                score['target_chain_coverage']=by_chain
                score['seed_in_reference']=result.seed_index in positive
                ref_scores.append(score)
            original_score=coverage(broad,original.pocket.nonzero().flatten().cpu().tolist(),original.known.nonzero().flatten().cpu().tolist())
            best=max((x for x in ref_scores if x['recall'] is not None),key=lambda s:s['recall'],default=None)
            record=dict(UID=row['UID'],build_uid=row['build_uid'],id=row['id'],status='MEASURED',
                receptor_n=len(result.workspace_res_mask),ligand_n=len(kwargs['atom_batch']),
                broad_n=len(broad),prior_broad_n=len(prior),broad_indices=sorted(broad),
                seed_index=result.seed_index,policy_status=policy['status'] if policy else 'original_only_no_policy',
                original_reference=original_score,selected_reference=ref_scores[selected] if selected is not None else None,
                best_legal_reference=best,legal_union=coverage(broad,union,(union_known or set())|union),
                all_references=ref_scores,reference_selection_ambiguous=selected is None)
            if group is not None:record['risk_cohort_group']=group
            records.append(record)
            with (args.output/'results.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
            if (i+1)%100==0:put(args.output/'summary_partial.json',summarize(records,population))
            del result,inputs,targets,original,kwargs
        report=summarize(records,population)
        report.update(status=f'COMPLETE_ALL{population}' if report['all_samples_measured'] else 'COMPLETE_WITH_UNMEASURED_CASES',
            main_forward_attempts=calls,elapsed_seconds=time.monotonic()-started,
            finished_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),checkpoint=binding)
        put(args.output/'summary.json',report);put(args.output/'completion.json',report)
    except Exception as error:
        put(args.output/'failure.json',dict(error=repr(error),attempted=len(records),main_forward_attempts=calls,training_updates=0));raise
    finally:
        if data is not None:data._executor.shutdown(wait=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--schedule-at',required=True)
    p.add_argument('--gpu',type=int,choices=(2,3),default=2)
    p.add_argument('--risk-baseline',type=Path)
    p.add_argument('--expected-update',type=int)
    args=p.parse_args()
    if (args.gpu==3)!=(args.risk_baseline is not None) or (args.risk_baseline and args.expected_update is None):
        p.error('GPU3 requires an explicit risk baseline and expected stopped update')
    args.output.mkdir(parents=True,exist_ok=True)
    import fcntl
    guard=(args.output/'schedule.lock').open('a')
    try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print('BROAD_EVALUATION_ALREADY_SCHEDULED_OR_RUNNING',flush=True);return
    if any((args.output/name).exists() for name in ('completion.json','failure.json','checkpoint_selection.json')):
        print('EXISTING_EXECUTION_RECEIPT_NO_AUTOMATIC_REPLAY',flush=True);return
    when=datetime.fromisoformat(args.schedule_at)
    if when.tzinfo is None:raise ValueError('SCHEDULE_REQUIRES_EXPLICIT_TIMEZONE')
    put(args.output/'schedule.json',dict(status='SCHEDULED',pid=os.getpid(),run_at=when.isoformat(),
        GPU=args.gpu,population=294 if args.risk_baseline else 4246,
        checkpoint_selection='latest complete saved GPU3 state at execution time',
        main_GPU3_untouched=True,source=str(args.source),run=str(args.run),
        **({'allowed_to_finish_after_0800':True,'quota_independent_server_timer':True} if args.gpu==2 else {})))
    while datetime.now(when.tzinfo)<when:
        if (args.output/'cancel.request').exists():
            put(args.output/'completion.json',dict(status='CANCELLED_BEFORE_START',training_updates=0));return
        time.sleep(min(20,max(.05,(when-datetime.now(when.tzinfo)).total_seconds())))
    try:
        # Freeze at 07:00 even if the GPU is temporarily occupied later.
        freeze_latest(args)
        execute(args)
    except Exception as error:
        if not (args.output/'failure.json').exists():
            put(args.output/'failure.json',dict(error=repr(error),stage='SCHEDULE_OR_ADMISSION',training_updates=0))
        raise


if __name__=='__main__':main()
