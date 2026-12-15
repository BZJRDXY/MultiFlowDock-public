"""Matched small-panel causal probes; isolated weights, never formal promotion."""
import argparse
import json
import os
from pathlib import Path
import random
import signal
import sys
import time


def prepare(root,diagnosis):
    panel=json.loads((diagnosis/'panel.json').read_text());population=Path(panel['population'])
    policies=json.loads((population/'policies.json').read_text())
    eligible=[r for r in panel['training'] if r['UID'] not in policies and
              r['sizes']['residues']<=1500 and r['sizes']['pair_size']<=80000]
    training=[]
    for label in ('lost_high_recall','rescued_low_recall','stable_bad','stable_good'):
        picks=[r for r in eligible if r['diagnostic_stratum']==label][:3]
        if len(picks)!=3:raise ValueError('NOT_ENOUGH_MATCHED_TRAINING_CASES:'+label)
        training+=picks
    training_uids={r['UID'] for r in training}
    controls=[r for r in eligible if r['UID'] not in training_uids]
    random.Random(20261118).shuffle(controls);controls=controls[:16]
    root.mkdir(exist_ok=False)
    (root/'test_panel.json').write_text(json.dumps(dict(training=training,evaluation=training+controls,
        run=panel['run'],epochs=30,planned_updates=30*len(training),
        scope='selected_diagnostic_panel; not an independent generalization test',
        target_scope='original-only references identical across Global and joint'),indent=2))
    print(json.dumps(dict(training=len(training),heldout=len(controls),epochs=30,updates=30*len(training))))


def train(args):
    sys.path[:0]=[str(args.source),str(args.source/'scripts'),str(args.source/'tools')]
    from train_retained_fit100_ddp import GPU_UUIDS
    if args.gpu not in (0,1,2):raise ValueError('ONLY_GPU012_AUTHORIZED')
    os.environ['CUDA_VISIBLE_DEVICES']=GPU_UUIDS[args.gpu]
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    import torch
    import numpy as np
    from sklearn.metrics import average_precision_score
    from diagnose_trunk_global_information_flow import lease,put
    from train_static_dp53 import configure_precision,sample_with_oom_retry
    from static_trunk_v5_audit_utils import checkpoint_static_state,static_trunk_from_checkpoint_cfg
    from evaluate_static_gate12_u8_decision import checkpoint_cfg_ns
    from multiflowdock.models.static_retained_instance import migrate_parent
    from multiflowdock.train.static_instance_reference_data import InstanceReferenceData
    from multiflowdock.train.static_retained_multi_reference import loss_for
    from multiflowdock.train.static_dp53 import DP53LossWeights,build_pocket_targets
    from multiflowdock.dynamic_v2.recovery import capture_rng_state,restore_rng_state
    torch.set_num_threads(4);torch.manual_seed(20261118);np.random.seed(20261118);random.seed(20261118)
    torch.use_deterministic_algorithms(True);configure_precision('fp32')
    panel=json.loads((args.root/'test_panel.json').read_text());rows=panel['evaluation'];n=len(panel['training'])
    output=args.root/args.arm;output.mkdir(exist_ok=False)
    phase='joint' if args.arm=='joint' else 'global'
    stop_requested=False
    def request_stop(*_):
        nonlocal stop_requested
        stop_requested=True
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    started=time.monotonic();updates=0;calls=0;data=None;optimizer=None;model=None
    with lease(output,args.gpu,GPU_UUIDS[args.gpu]):
        try:
            run=Path(panel['run']);recipe=json.loads((run/'recipe_eval5.json').read_text())
            ck,sd=checkpoint_static_state(recipe['parent'])
            parent=static_trunk_from_checkpoint_cfg(ck);parent.load_state_dict(sd,strict=True)
            model,migration=migrate_parent(parent);del parent,sd
            state=torch.load(Path(recipe['component_checkpoint_root'])/'epoch0005.pt',map_location='cpu',mmap=True,weights_only=False)
            model.load_state_dict(state['model'],strict=True);del state
            model.cuda();model.set_phase(phase)
            for m in model.modules():
                if isinstance(m,torch.nn.Dropout):m.p=0.
                if hasattr(m,'ligand_geometry_dropout'):m.ligand_geometry_dropout=0.
            grouped={}
            for name,param in model.named_parameters():
                new=name.startswith(('global_pocket.','instance_adapter.','pocket_membership.'))
                lr=1e-4 if args.arm=='control' or new else 1e-5
                decay=param.ndim>1 and not name.endswith('.bias')
                grouped.setdefault((lr,decay),[]).append(param)
            optimizer=torch.optim.AdamW([dict(params=v,lr=k[0],weight_decay=.01 if k[1] else 0.) for k,v in grouped.items()])
            data=InstanceReferenceData(rows,torch.device('cuda:0'),checkpoint_cfg_ns(ck),workers=4,cache_entries=8,
                equivalent_samples={},instance_reference_policies={})
            weights=DP53LossWeights(1,1,1,1)
            config=dict(arm=args.arm,GPU=args.gpu,phase=phase,population=n,evaluation_population=len(rows),
                epochs=30,planned_updates=30*n,source_component='epoch0005.pt',fresh_Adam=True,
                old_parameter_lr=1e-4 if args.arm=='control' else 1e-5,new_parameter_lr=1e-4,
                capacity_profile=True,precision='fp32',clip=1.,formal_updates=0)
            put(output/'contract.json',config)
            def save(epoch,slot):
                tmp=output/'latest_state.pt.pending'
                torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),rng=capture_rng_state(torch.device('cuda:0')),
                    epoch=epoch,slot=slot,updates=updates,contract=config),tmp);tmp.replace(output/'latest_state.pt')
            def evaluate(label):
                nonlocal calls
                model.eval();records=[]
                for i,row in enumerate(rows):
                    if stop_requested:return None
                    data.prefetch_inputs(range(i,min(len(rows),i+4)))
                    x,_=data.forward_inputs(i)
                    generator=torch.Generator(device='cuda:0').manual_seed(20261118+row['original_index'])
                    with torch.no_grad():result=model(**x,seed_generator=generator);calls+=1
                    legacy,inputs,targets=data.loss_inputs(i)
                    with torch.no_grad():total,terms,stats,aux=loss_for(result,inputs,targets,weights,legacy=legacy,cfg=data.cfg)
                    t=build_pocket_targets(inputs,targets);known=t.known
                    stats['average_precision']=float(average_precision_score(t.pocket[known].cpu().numpy(),result.pocket_logits[known].detach().cpu().numpy()))
                    stats['broad_recall']=float((result.workspace_res_mask&t.pocket).sum()/t.pocket.sum().clamp_min(1))
                    records.append(dict(UID=row['UID'],id=row['id'],stratum=row['diagnostic_stratum'],trained=i<n,metrics=stats))
                    del result,legacy,inputs,targets,total,terms,aux,x
                put(output/(label+'.json'),records)
                return records
            if evaluate('initial') is None:
                save(0,0);put(output/'completion.json',dict(status='STOPPED_BEFORE_TRAINING',updates=0));return
            for epoch in range(30):
                model.train();order=torch.randperm(n,generator=torch.Generator().manual_seed(20261118+epoch)).tolist()
                for slot,index in enumerate(order):
                    if stop_requested:
                        save(epoch,slot);put(output/'completion.json',dict(status='STOPPED',updates=updates));return
                    data.prefetch_inputs(order[slot:slot+4]);x,_=data.forward_inputs(index)
                    rng=capture_rng_state(torch.device('cuda:0'));optimizer.zero_grad(set_to_none=True)
                    def attempt(offload):
                        from contextlib import nullcontext
                        for m in model.modules():
                            if hasattr(m,'recompute_messages'):m.recompute_messages=offload
                        context=torch.autograd.graph.save_on_cpu(pin_memory=False) if offload else nullcontext()
                        with context:
                            generator=torch.Generator(device='cuda:0').manual_seed(20261118+epoch*n+slot)
                            result=model(**x,seed_generator=generator)
                            legacy,inputs,targets=data.loss_inputs(index)
                            total,terms,stats,aux=loss_for(result,inputs,targets,weights,legacy=legacy,cfg=data.cfg)
                            total.backward()
                        return float(total.detach()),{k:float(v.detach()) for k,v in terms.items()},stats
                    def cleanup():
                        import gc
                        optimizer.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache();restore_rng_state(rng,torch.device('cuda:0'))
                    value,offload,errors=sample_with_oom_retry(attempt,cleanup)
                    if value is None:raise RuntimeError('CORRECTION_TEST_OOM; no training sample skipped')
                    if stop_requested:
                        cleanup();save(epoch,slot);put(output/'completion.json',dict(status='STOPPED',updates=updates));return
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    optimizer.step();updates+=1
                    with (output/'metrics.jsonl').open('a') as f:f.write(json.dumps(dict(epoch=epoch+1,update=updates,UID=rows[index]['UID'],loss=value[0],losses=value[1],metrics=value[2],grad_norm=float(norm),offload=offload))+'\n')
                    put(output/'state.json',dict(status='TRAINING',epoch=epoch+1,slot=slot,updates=updates,elapsed_seconds=time.monotonic()-started))
                if (epoch+1)%10==0:save(epoch+1,0)
            save(30,0)
            final=evaluate('final')
            put(output/'completion.json',dict(status='COMPLETE' if final is not None else 'STOPPED_DURING_EVALUATION',
                updates=updates,main_forwards=calls,epochs=30,training_population=n,elapsed_seconds=time.monotonic()-started,formal_updates=0))
        except Exception as error:
            put(output/'failure.json',dict(error=repr(error),updates=updates,formal_updates=0));raise
        finally:
            if data is not None:data._executor.shutdown(wait=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--source',type=Path);p.add_argument('--prepare',action='store_true');p.add_argument('--diagnosis',type=Path)
    p.add_argument('--gpu',type=int);p.add_argument('--arm',choices=('control','protected','joint'))
    a=p.parse_args()
    if a.prepare:prepare(a.root,a.diagnosis)
    else:train(a)


if __name__=='__main__':main()
