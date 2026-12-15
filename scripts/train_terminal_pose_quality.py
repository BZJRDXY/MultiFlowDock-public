"""GPU5-only independent online K4 pose-quality pilot; no generator updates."""
import argparse,json,hashlib,os,random,signal,sys,time,fcntl
from dataclasses import asdict
from types import SimpleNamespace
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parent)]
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
import torch
from multiflowdock.data_v2.loader import StrictPTV2Loader
from multiflowdock.data_v2.contracts import BuildProfile
from multiflowdock.data_v2.pose_quality import online_candidates,quality_labels,scorer_kwargs,LABEL_PROTOCOL,COMMON_LABEL_PROTOCOL
from multiflowdock.models.terminal_pose_quality import TerminalPoseQualityScorer,PoseQualityConfig,pose_quality_loss,SCHEMA
from evaluate_static_trunk_dynamic_init import load_model,frozen_item
from evaluate_static_gate12_u8_decision import prepare_batch,static_kwargs
from evaluate_dynamic_v2_fixed_subset import _load_bound_canonical_ligand
from multiflowdock.dynamic_v2.evaluation import ligand_automorphism_permutations


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for c in iter(lambda:f.read(8*1024*1024),b''):h.update(c)
    return h.hexdigest()


def save_pt(path,value):
    tmp=path.with_suffix('.pending');torch.save(value,tmp);os.replace(tmp,path)


def write_json(path,value):
    tmp=path.with_suffix('.pending');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)


def validate_pose_continuation(previous, current, *, allow_trainer_runtime_change=False,
                               allow_epoch_extension=False):
    ignored={'output_dir','checkpoint_dir','source_sha256'}
    if allow_epoch_extension:
        if current['epochs']<=previous['epochs']:
            raise ValueError('EPOCH_EXTENSION_MUST_INCREASE_TOTAL_BUDGET')
        ignored.add('epochs')
    if {k:v for k,v in previous.items() if k not in ignored}!={k:v for k,v in current.items() if k not in ignored}:
        raise ValueError('CONTINUATION_CHANGED_SCIENTIFIC_CONFIG')
    old,new=previous['source_sha256'],current['source_sha256']
    allowed={'scripts/train_terminal_pose_quality.py'} if allow_trainer_runtime_change else set()
    if set(old)!=set(new) or any(old[k]!=new[k] for k in old if k not in allowed):
        raise ValueError('CONTINUATION_CHANGED_MODEL_OR_LABEL_SOURCE')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('manifest','trunk-checkpoint','output-dir','checkpoint-dir','prior-cache'):
        ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--real-bank',type=Path,required=True)
    ap.add_argument('--epochs',type=int,default=5)
    ap.add_argument('--smoke-steps',type=int,default=0)
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--continue-state',type=Path)
    ap.add_argument('--allow-trainer-runtime-change',action='store_true')
    ap.add_argument('--allow-epoch-extension',action='store_true',
                    help='Explicitly increase total epochs in a new optimizer-preserving continuation')
    ap.add_argument('--init-checkpoint',type=Path,help='Weights-only initialization for a new population/run')
    ap.add_argument('--save-every',type=int,default=20)
    ap.add_argument('--allow-label-protocol-change',action='store_true',help='Explicit weights-only label migration; new optimizer and run')
    a=ap.parse_args()
    if a.resume and a.continue_state:raise ValueError('RESUME_AND_CONTINUATION_EXCLUSIVE')
    if a.init_checkpoint and a.continue_state:raise ValueError('INITIALIZATION_AND_CONTINUATION_EXCLUSIVE')
    if a.allow_epoch_extension and not (a.continue_state or a.resume):
        raise ValueError('EPOCH_EXTENSION_REQUIRES_RECOVERY_STATE')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='5':raise ValueError('ONLY_PHYSICAL_GPU5_AUTHORIZED')
    if a.epochs<=0:raise ValueError('INVALID_EPOCH_BUDGET')
    torch.set_num_threads(4);random.seed(20261004);torch.manual_seed(20261004);torch.cuda.manual_seed_all(20261004)
    device=torch.device('cuda:0')
    data=json.loads(a.manifest.read_text());rows=data['rows']
    if data['schema'] not in ('pose_quality_pilot_manifest_v1','pose_quality_all_pt_manifest_v1') or data['label_protocol'] not in (LABEL_PROTOCOL,COMMON_LABEL_PROTOCOL):
        raise ValueError('WRONG_MANIFEST_CONTRACT')
    label_protocol=data['label_protocol']
    fit_mode='apo_dense_common_core' if label_protocol==COMMON_LABEL_PROTOCOL else 'apo_dense_core'
    if data.get('fit_mode',fit_mode)!=fit_mode:raise ValueError('MANIFEST_FIT_MODE_MISMATCH')
    cfg=PoseQualityConfig();model=TerminalPoseQualityScorer(cfg).to(device)
    count=sum(p.numel() for p in model.parameters())
    if not 28_000_000<=count<=32_000_000:raise ValueError(f'POSE_PARAMETER_BUDGET:{count}')
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
    source_paths=['multiflowdock/models/terminal_pose_quality.py','multiflowdock/data_v2/pose_quality.py','scripts/train_terminal_pose_quality.py']
    config=dict(schema=SCHEMA,cfg=asdict(cfg),manifest=str(a.manifest),manifest_sha256=sha(a.manifest),
        trunk_checkpoint=str(a.trunk_checkpoint),trunk_sha256=sha(a.trunk_checkpoint),
        output_dir=str(a.output_dir),checkpoint_dir=str(a.checkpoint_dir),prior_cache=str(a.prior_cache),
        real_bank=str(a.real_bank),epochs=a.epochs,k=4,complex_batch=1,effective_complex_batch=1,
        parameters=count,seed=20261004,lr=1e-4,bin_ce=1.,interface_huber=.25,
        scaler='none_bf16',frozen=['Static','Dynamic'],initialization='random_no_affinity_weights',
        source_sha256={p:sha(Path(__file__).resolve().parents[1]/p) for p in source_paths},
        labels=label_protocol,smoke_steps=a.smoke_steps)
    if label_protocol==COMMON_LABEL_PROTOCOL:config['fit_mode']=fit_mode
    if a.init_checkpoint:
        config.update(initialization='weights_only_new_population_fresh_AdamW',
                      init_checkpoint=str(a.init_checkpoint),init_sha256=sha(a.init_checkpoint))
    if a.save_every!=20:
        if a.save_every<=0:raise ValueError('INVALID_SAVE_CADENCE')
        config['save_every']=a.save_every
    a.output_dir.mkdir(parents=True,exist_ok=a.resume)
    lock=(a.output_dir/'trainer.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    a.checkpoint_dir.mkdir(parents=True,exist_ok=a.resume);a.prior_cache.mkdir(parents=True,exist_ok=True)
    loaders={};inputs={};static_model=None;static_cfg=None
    def load(row):
        root=row['root']
        if root not in loaders:loaders[root]=StrictPTV2Loader(root,profile=BuildProfile.GENERATOR_TRAINING)
        s=loaders[root].load_index(row['index'])
        if s.meta['sample_uid']!=row['sample_uid']:raise ValueError('POSE_SAMPLE_UID_CHANGED')
        return s
    def prior(row):
        nonlocal static_model,static_cfg
        p=a.prior_cache/(row['sample_uid'].split(':')[-1]+'.pt')
        if p.exists():
            saved=torch.load(p,map_location='cpu',weights_only=True)
            if saved['trunk_sha256']!=config['trunk_sha256'] or saved['sample_uid']!=row['sample_uid']:
                raise ValueError('POSE_PRIOR_CACHE_PROVENANCE_CHANGED')
        else:
            root=row['root']
            if root not in inputs:inputs[root]=StrictPTV2Loader(root,profile=BuildProfile.INPUT_ONLY)
            s=inputs[root].load_index(row['index'])
            if s.targets is not None:raise ValueError('STATIC_TARGET_VISIBILITY')
            item=frozen_item(s)
            # A lazy frozen model constructor consumes random numbers. Isolate
            # its cache production so a resume at an uncached row does not
            # unexpectedly advance the scorer's restored dropout RNG stream.
            with torch.random.fork_rng(devices=[device.index or 0]):
                if static_model is None:
                    static_model,static_cfg=load_model(a.trunk_checkpoint,device,item)
                    static_model.requires_grad_(False);static_model.eval()
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                    out=static_model(**static_kwargs(prepare_batch(item,device),device,static_cfg))
            saved=dict(sample_uid=row['sample_uid'],trunk_sha256=config['trunk_sha256'],
                       s_lig=out.s_lig.detach().cpu(),s_res=out.s_res.detach().cpu())
            save_pt(p,saved)
        return SimpleNamespace(s_lig=saved['s_lig'].to(device),s_res=saved['s_res'].to(device))
    epoch=position=step=0
    if a.resume or a.continue_state:
        state=torch.load(a.continue_state or a.output_dir/'training_state_latest.pt',map_location='cpu',weights_only=False)
        # Preserve the original weights-only creation provenance; continuation
        # restores the saved model/optimizer, not the old initialization weights.
        if not a.init_checkpoint:
            for key in ('initialization','init_checkpoint','init_sha256'):
                if key in state['config']:config[key]=state['config'][key]
        if a.continue_state:
            previous=state['config']
            validate_pose_continuation(previous,config,
                allow_trainer_runtime_change=a.allow_trainer_runtime_change,
                allow_epoch_extension=a.allow_epoch_extension)
            old,new=previous['source_sha256'],config['source_sha256']
            write_json(a.output_dir/'continuation.json',dict(source_state=str(a.continue_state),
                source_config=previous,old_trainer_sha256=old['scripts/train_terminal_pose_quality.py'],
                new_trainer_sha256=new['scripts/train_terminal_pose_quality.py'],
                source_step=state['step'],source_epoch=state['epoch'],source_position=state['position'],
                previous_epoch_budget=previous['epochs'],target_epoch_budget=a.epochs,
                remaining_complete_epochs=a.epochs-state['epoch'],
                semantics=('model_AdamW_RNG_and_cursor_retained_explicit_epoch_extension'
                    if a.allow_epoch_extension else 'same_optimizer_cursor_objectives; frozen_cache_RNG_isolation_runtime_fix')))
            write_json(a.output_dir/'run_config.json',config)
        elif state['config']!=config:raise ValueError('EXACT_RESUME_CONFIG_CHANGED')
        model.load_state_dict(state['model'],strict=True);optimizer.load_state_dict(state['optimizer'])
        for value in optimizer.state.values():
            for k,v in value.items():
                if torch.is_tensor(v):value[k]=v.to(device)
        epoch,position,step=state['epoch'],state['position'],state['step']
        torch.set_rng_state(state['rng_cpu']);torch.cuda.set_rng_state(state['rng_cuda'],device)
    else:
        if a.init_checkpoint:
            initial=torch.load(a.init_checkpoint,map_location='cpu',weights_only=False)
            if initial['schema']!=SCHEMA or initial['config']['cfg']!=config['cfg']:
                raise ValueError('INITIALIZATION_ARCHITECTURE_CHANGED')
            if initial['config']['trunk_sha256']!=config['trunk_sha256']:
                raise ValueError('INITIALIZATION_LABEL_OR_STATIC_CHANGED')
            if initial['config']['labels']!=label_protocol and not a.allow_label_protocol_change:
                raise ValueError('LABEL_MIGRATION_REQUIRES_EXPLICIT_PERMISSION')
            model.load_state_dict(initial['model'],strict=True)
            write_json(a.output_dir/'initialization.json',dict(source=str(a.init_checkpoint),
                source_step=initial['step'],source_epoch=initial['epoch'],
                source_labels=initial['config']['labels'],new_labels=label_protocol,
                semantics='strict_model_weights; fresh_AdamW_new_population_epoch_cursor'))
        write_json(a.output_dir/'run_config.json',config)
    stopping=False
    def stop(signum,frame):
        nonlocal stopping
        stopping=True;print('[STOP_REQUEST] finish K4 optimizer boundary',flush=True)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def save(reason):
        component=dict(schema=SCHEMA,config=config,model=model.state_dict(),step=step,
                       epoch=epoch,position=position,save_reason=reason)
        save_pt(a.checkpoint_dir/'pose_quality_latest.pt',component)
        state=dict(component,optimizer=optimizer.state_dict(),rng_cpu=torch.get_rng_state(),
                   rng_cuda=torch.cuda.get_rng_state(device))
        save_pt(a.output_dir/'training_state_latest.pt',state)
        print('[SAVE]',reason,step,epoch,position,flush=True)
    def evaluate_real():
        root=data['real_bank_root']
        loader=StrictPTV2Loader(root,profile=BuildProfile.GENERATOR_TRAINING)
        aid=json.loads((a.real_bank/'eval_F070_live_part0/run_config.json').read_text())['aidocking_root']
        records=[];model.eval()
        with torch.no_grad():
            for i in range(20):
                sample=loader.load_index(i)
                perms,truncated=ligand_automorphism_permutations(_load_bound_canonical_ligand(sample,aid))
                if truncated:raise ValueError('REAL_BANK_SYMMETRY_TRUNCATED')
                row=dict(root=root,index=i,sample_uid=sample.meta['sample_uid'])
                static=prior(row)
                found=list(a.real_bank.glob(f'eval_F070_live_part*/sample_{i:03d}/candidate_*/prediction.pt'))
                if len(found)!=10:raise ValueError(f'REAL_BANK_COUNT:{i}:{len(found)}')
                for path in sorted(found):
                    pred=torch.load(path,map_location='cpu',weights_only=True)
                    if pred['sample_uid']!=row['sample_uid']:raise ValueError('REAL_BANK_UID_MISMATCH')
                    lig=pred['final_lig_atom_pos'];prot=pred['final_prot_atom_pos']
                    valid=torch.ones(len(prot),dtype=torch.bool)
                    # Fixed-gauge and core-fit are separate measurements, never
                    # silently change fitting when a core is incomplete.
                    label=quality_labels(sample.inputs,sample.targets,lig,prot,valid,perms,fit_mode='fixed_apo_gauge')
                    try:
                        core_label=quality_labels(sample.inputs,sample.targets,lig,prot,valid,perms,fit_mode=fit_mode)
                        core_rmsd=core_label['rmsd'];core_status='available'
                    except ValueError as e:
                        if str(e) not in ('POSE_CORE_MAPPING_INCOMPLETE','POSE_COMMON_CORE_TOO_SMALL','POSE_CANDIDATE_CORE_INCOMPLETE','POSE_CORE_TOO_SMALL','POSE_CORE_DEGENERATE'):
                            raise
                        core_rmsd=None;core_status=str(e)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        out=model(static,**scorer_kwargs(sample.inputs,lig,prot,valid,device))
                    records.append(dict(sample=i,path=str(path),score=float(out['pose_score']),
                        interface_pred=float(out['interface_quality']),core_fit_rmsd=core_rmsd,
                        core_fit_status=core_status,**label))
        selected=[max((r for r in records if r['sample']==i),key=lambda r:r['score']) for i in range(20)]
        scope=('all_PT_scorer_and_generator_training_exposed_not_independent_benchmark'
               if data['schema']=='pose_quality_all_pt_manifest_v1' else
               'scorer_holo_group_excluded_PT20_generator_training_exposed_not_independent_benchmark')
        report=dict(step=step,epoch=epoch,scope=scope,
            candidates=len(records),top1_under2=sum(r['rmsd']<2 for r in selected),
            top1_under2_fixed_gauge=sum(r['fixed_gauge_rmsd']<2 for r in selected),
            primary_gauge='fixed_apo_gauge',core_fit_candidates_available=sum(r['core_fit_rmsd'] is not None for r in records),
            oracle_under2=sum(any(r['rmsd']<2 for r in records if r['sample']==i) for i in range(20)),
            rows=records)
        write_json(a.output_dir/f'real_bank_epoch{epoch:03d}.json',report)
        print('[REAL_BANK]',{k:v for k,v in report.items() if k!='rows'},flush=True);model.train()
    print('[START]',json.dumps(dict(parameters=count,complexes=len(rows),k=4,epochs=a.epochs,
          gpu=5,step=step,epoch=epoch,position=position)),flush=True)
    if step==0:save('initial')
    elif a.continue_state:save('epoch_extension_initial' if a.allow_epoch_extension else 'runtime_continuation_initial')
    if not a.smoke_steps and step==0:evaluate_real()
    model.train();start=time.monotonic()
    while epoch<a.epochs:
        order=list(range(len(rows)));random.Random(20261004+epoch).shuffle(order)
        for slot in range(position,len(order)):
            row=rows[order[slot]];sample=load(row);static=prior(row)
            candidates=online_candidates(sample,20261004+epoch*1_000_003+order[slot]*1009)
            labels=[quality_labels(sample.inputs,sample.targets,l,p,v,row['permutations'],fit_mode=fit_mode) for l,p,v,_ in candidates]
            optimizer.zero_grad(set_to_none=True)
            ce=quality=0.;hist=[0]*5
            for (l,p,v,_),label in zip(candidates,labels):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    out=model(static,**scorer_kwargs(sample.inputs,l,p,v,device))
                    loss,parts=pose_quality_loss(out,torch.tensor([label['bin']],device=device),
                        torch.tensor([label['interface_quality']],device=device))
                if not torch.isfinite(loss):raise ValueError('POSE_NONFINITE_LOSS:'+row['sample_uid'])
                (loss/4).backward();ce+=float(parts['bin_ce'])/4;quality+=float(parts['interface_huber'])/4
                hist[label['bin']]+=1
            grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True))
            groups={name:float(sum((p.grad.detach().float().square().sum() for p in module.parameters() if p.grad is not None),
                         torch.tensor(0.,device=device)).sqrt()) for name,module in {
                'protein_local':model.protein_local,'pair':model.blocks,'rmsd_head':model.rmsd_bin_head,
                'interface_head':model.interface_head,'static_late':model.static_summary}.items()}
            optimizer.step();step+=1;position=slot+1
            # Frozen Static is an apo-safe cache producer, never an optimizer
            # member. Fail if a future edit accidentally creates that gradient.
            if static_model is not None and any(p.grad is not None for p in static_model.parameters()):
                raise ValueError('UNEXPECTED_STATIC_GRADIENT')
            record=dict(step=step,epoch=epoch+1,position=position,n=len(rows),bin_ce=ce,interface_huber=quality,
                grad=grad,group_grad=groups,bins=hist,sample_uid=row['sample_uid'],
                seconds_elapsed=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated(device)/2**20)
            with (a.output_dir/'metrics.jsonl').open('a') as f:f.write(json.dumps(record,allow_nan=False)+'\n')
            if step<=3 or step%10==0:print('[UPDATE]',json.dumps(record),flush=True)
            if step%a.save_every==0:save('periodic')
            if stopping or (a.smoke_steps and step>=a.smoke_steps):save('graceful_stop' if stopping else 'smoke_complete');return
        epoch+=1;position=0;save('epoch_complete')
        save_pt(a.checkpoint_dir/f'pose_quality_epoch{epoch:03d}.pt',dict(schema=SCHEMA,config=config,
            model=model.state_dict(),step=step,epoch=epoch,position=position,save_reason='epoch_complete'))
        if not a.smoke_steps:evaluate_real()
    save('complete');print('[ALL_COMPLETE]',flush=True)


if __name__=='__main__':main()
