"""Frozen V6C + labeled-only experimental-holo affinity adaptation, one GPU.

New optimizer on legacy warm start; full natural epochs, safe step-boundary stop.
No missing-label imputation, silent OOM skipping, Trunk or Dynamic updates.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts')]
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import torch

from multiflowdock.data_v2.affinity import labeled_rows, AffinityPTDataset, measured_holo_batch_kwargs
from multiflowdock.data.collate import collate_packed
from multiflowdock.models.terminal_affinity_endpoints import (
    SCHEMA, ENDPOINTS, TerminalAffinityEndpointScorer, legacy_config, endpoint_loss, parameter_groups)
from multiflowdock.models.terminal_affinity_scorer import TerminalAffinityValueScorer, terminal_affinity_loss
from multiflowdock.models.terminal_affinity_typed import TerminalAffinityTypedScorer, SCHEMA as TYPED_SCHEMA, TYPE_CLASSES
from multiflowdock.models.terminal_affinity_structure import (
    TerminalAffinityStructureScorer, SCHEMA as STRUCTURE_SCHEMA, structure_affinity_loss)
from multiflowdock.models.terminal_affinity_scorer import TerminalAffinityScorerConfig
from evaluate_static_trunk_dynamic_init import load_model, frozen_item
from evaluate_static_gate12_u8_decision import prepare_batch, static_kwargs


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix+'.pending')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')
    os.replace(tmp, path)


def save_pt(path, value):
    tmp = path.with_suffix('.pending')
    torch.save(value, tmp)
    os.replace(tmp, path)


def initialize_structure_scorer(checkpoint, structure_hidden):
    scorer = TerminalAffinityStructureScorer(
        TerminalAffinityScorerConfig(**checkpoint['config']), structure_hidden=structure_hidden)
    if checkpoint.get('schema') == STRUCTURE_SCHEMA:
        if checkpoint.get('structure_hidden') != structure_hidden:
            raise ValueError('STRUCTURE_WARM_START_HIDDEN_CHANGED')
        if not all(torch.isfinite(v).all() for v in checkpoint['scorer'].values()):
            raise ValueError('STRUCTURE_WARM_START_NONFINITE')
        scorer.load_state_dict(checkpoint['scorer'], strict=True)
        migration = dict(source_step=checkpoint['global_step'], source_epoch=checkpoint['epoch'],
            loaded_tensors=len(checkpoint['scorer']), all_legacy_parameters_preserved=True,
            initialized_keys=[], optimizer_restored=False, schema=STRUCTURE_SCHEMA,
            initialization='strict_structure_weights_fresh_AdamW_new_cursor')
    elif checkpoint.get('schema') == TYPED_SCHEMA:
        migration = scorer.load_compatible(checkpoint)
    else:
        raise ValueError('STRUCTURE_SOURCE_MUST_BE_TYPED_OR_STRUCTURE_COMPONENT')
    return scorer, migration


def validate_batch_continuation(previous, current, *, allow_effective_batch_change=False,
                                allow_epoch_extension=False):
    """Allow only runtime packing changes, not data/objective/optimizer migration."""
    ignored = {'output_dir', 'checkpoint_dir', 'batch_size', 'batch_per_gpu',
               'accumulation', 'source_sha256', 'resume_state', 'effective_batch',
               'allow_effective_batch_change', 'atom_site_vectorized', 'allow_epoch_extension'}
    if allow_epoch_extension:
        if current['epochs'] <= previous['epochs']:
            raise ValueError('EPOCH_EXTENSION_MUST_INCREASE_TOTAL_BUDGET')
        ignored.add('epochs')
    old = {k:v for k,v in previous.items() if k not in ignored}
    new = {k:v for k,v in current.items() if k not in ignored}
    if old != new:
        changed = sorted(k for k in set(old)|set(new) if old.get(k) != new.get(k))
        raise ValueError('BATCH_CONTINUATION_CHANGED_SCIENTIFIC_CONFIG:'+','.join(changed))
    if previous['effective_batch'] != current['effective_batch'] and not allow_effective_batch_change:
        raise ValueError('BATCH_CONTINUATION_CHANGED_EFFECTIVE_BATCH')
    # Runtime helper/trainer changes only. Architecture source remains pinned.
    source = previous['source_sha256']; target = current['source_sha256']
    allowed = {'scripts/train_terminal_affinity_endpoints.py', 'multiflowdock/data_v2/affinity.py'}
    if current.get('atom_site_vectorized') and previous.get('schema') == STRUCTURE_SCHEMA:
        # Parameter-free runtime kernel change, separately parity-tested.
        allowed.update({'multiflowdock/models/terminal_affinity_structure.py',
                        'multiflowdock/models/affinity_atom_site_packed.py'})
    if (set(source)^set(target))-allowed or any(source[k] != target.get(k) for k in source if k not in allowed):
        raise ValueError('BATCH_CONTINUATION_CHANGED_MODEL_SOURCE')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','legacy-checkpoint','trunk-checkpoint','output-dir','checkpoint-dir'):
        ap.add_argument('--'+name, type=Path, required=True)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--accumulation', type=int, default=16)
    ap.add_argument('--batch-size', type=int, default=1)
    ap.add_argument('--seed', type=int, default=20261003)
    ap.add_argument('--interface-lr', type=float, default=1e-4)
    ap.add_argument('--body-lr', type=float, default=2e-5)
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--save-every', type=int, default=20)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--resume-state', type=Path,
                    help='New run, preserve optimizer/cursor; only runtime batch packing may change')
    ap.add_argument('--allow-effective-batch-change', action='store_true',
                    help='Explicit optimizer continuation, not exact resume, when effective batch changes')
    ap.add_argument('--allow-epoch-extension', action='store_true',
                    help='Explicitly extend total epochs in a new run while retaining optimizer/cursor')
    ap.add_argument('--smoke-steps', type=int, default=0)
    ap.add_argument('--geometry-audit', type=Path)
    ap.add_argument('--mode', choices=('endpoint_split', 'legacy_typed_all_train', 'structure_all_train'), default='endpoint_split')
    ap.add_argument('--scorer-checkpoint', type=Path)
    ap.add_argument('--structure-hidden', type=int, default=1152)
    ap.add_argument('--train-diagnostic-samples', type=int, default=256)
    ap.add_argument('--atom-site-vectorized', action='store_true')
    a = ap.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '4':
        raise RuntimeError('THIS_LAUNCH_IS_AUTHORIZED_FOR_PHYSICAL_GPU4_ONLY')
    if min(a.epochs,a.accumulation,a.batch_size,a.save_every) <= 0:
        raise ValueError('INVALID_TRAINING_BUDGET')
    if a.resume and a.resume_state:
        raise ValueError('RESUME_AND_CONTINUATION_ARE_EXCLUSIVE')
    if a.allow_epoch_extension and not (a.resume_state or a.resume):
        raise ValueError('EPOCH_EXTENSION_REQUIRES_RECOVERY_STATE')
    torch.set_num_threads(4)
    random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    device = torch.device('cuda:0')
    meta, rows = labeled_rows(a.manifest)
    structure = a.mode == 'structure_all_train'
    if a.atom_site_vectorized and not structure:
        raise ValueError('ATOM_SITE_VECTORIZATION_REQUIRES_STRUCTURE_MODE')
    typed = a.mode in ('legacy_typed_all_train', 'structure_all_train')
    if structure and a.scorer_checkpoint is None:
        raise ValueError('STRUCTURE_RUN_REQUIRES_WEIGHTS_ONLY_SOURCE')
    if structure and (a.structure_hidden <= 0 or a.train_diagnostic_samples <= 0):
        raise ValueError('INVALID_STRUCTURE_DIAGNOSTIC_CONFIG')
    all_train_labels = meta.get('identity_policy') == 'pdb_id_only' or meta.get('schema') == 'terminal_affinity_multisource_labeled_v1'
    if typed != all_train_labels:
        raise ValueError('TRAINING_MODE_MANIFEST_POLICY_MISMATCH')
    if typed:
        a.patience = 0
    if not a.smoke_steps and (not typed or a.geometry_audit is not None):
        if a.geometry_audit is None:
            raise ValueError('FORMAL_TRAINING_REQUIRES_GEOMETRY_AUDIT')
        audit=json.loads(a.geometry_audit.read_text())
        if not audit.get('all_passed') or audit.get('samples') != len(rows):
            raise ValueError('GEOMETRY_AUDIT_FAILED_OR_MANIFEST_CHANGED')
        if 'manifest_sha256' in audit and audit['manifest_sha256'] != sha(a.manifest):
            raise ValueError('GEOMETRY_AUDIT_MANIFEST_HASH_MISMATCH')
    train = AffinityPTDataset([r for r in rows if r['split']=='train'])
    val = AffinityPTDataset([r for r in rows if r['split']=='validation'])
    if not len(train) or (not typed and not len(val)):
        raise ValueError('EMPTY_TRAIN_OR_VALIDATION')
    a.output_dir.mkdir(parents=True, exist_ok=a.resume)
    a.checkpoint_dir.mkdir(parents=True, exist_ok=a.resume)
    config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items() if k not in ('resume','resume_state')}
    if not a.allow_effective_batch_change:
        config.pop('allow_effective_batch_change')
    if not a.allow_epoch_extension:
        config.pop('allow_epoch_extension')
    if not a.atom_site_vectorized:
        config.pop('atom_site_vectorized')
    if not structure:
        for key in ('scorer_checkpoint','structure_hidden','train_diagnostic_samples'):
            config.pop(key)
    config.update(schema=SCHEMA, endpoints=list(ENDPOINTS), physical_gpus=[4],
        world_size=1, batch_per_gpu=a.batch_size, effective_batch=a.accumulation*a.batch_size, natural_full_epochs=True,
        active_objectives={'endpoint_huber':1.0,'endpoint_nll_after_first_epoch':0.01},
        inactive_objectives=['type_classification','IC50','Dynamic_FM','pose_ranking','Trunk_loss'],
        grad_clip=1.0,weight_decay=1e-4,amp='bf16',grad_scaler=False,oom_policy='fail_without_sample_skipping',
        train_samples=len(train), validation_samples=len(val), split_scope=meta['split_scope'],
        manifest_sha256=sha(a.manifest), legacy_sha256=sha(a.legacy_checkpoint), trunk_sha256=sha(a.trunk_checkpoint),
        static_frozen=True, dynamic_used=False, target_geometry='measured_experimental_holo',
        optimizer_mode='fresh_AdamW_on_initialization', sigma_semantics='exp_log_standard_deviation_uncalibrated',
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),
            ROOT/'multiflowdock/models/terminal_affinity_scorer.py',ROOT/'multiflowdock/models/terminal_affinity_endpoints.py',
            ROOT/'multiflowdock/data_v2/affinity.py']})
    config['geometry_audit_sha256'] = sha(a.geometry_audit) if a.geometry_audit else None
    if typed:
        config.update(schema=TYPED_SCHEMA, endpoints=['Kd','Ki','IC50'],
            active_objectives={'value_huber':1.0,'binary_type_classification':0.03,'nll_after_first_epoch':0.01},
            inactive_objectives=['Dynamic_FM','pose_ranking','Trunk_loss','validation','early_stopping'],
            identity_policy=meta['identity_policy'], duplicate_policy=('retain_remaining_rows_after_recorded_holo_conflict_review' if meta.get('holo_duplicate_policy') else meta['duplicate_policy']),
            holo_duplicate_policy=meta.get('holo_duplicate_policy'),
            classification_classes=list(TYPE_CLASSES), validation_samples=0, test_samples=0,
            checkpoint_selection='latest_only_no_validation_best',
            geometry_audit_policy='per_sample_strict_loader_and_measured_geometry',
            sigma_semantics='exp_log_standard_deviation_uncalibrated',
            label_value_policy=meta['label_value_policy'])
        config['source_sha256']['multiflowdock/models/terminal_affinity_typed.py'] = sha(ROOT/'multiflowdock/models/terminal_affinity_typed.py')
    if structure:
        config.update(schema=STRUCTURE_SCHEMA, sigma_semantics='absent',
            active_objectives={'value_huber':1.0,'binary_type_classification':0.03},
            inactive_objectives=['sigma','NLL','Dynamic_FM','pose_ranking','Trunk_loss','validation','early_stopping'],
            scorer_sha256=sha(a.scorer_checkpoint),
            ligand_geometry='absolute_current_bond_angle_torsion_no_seed_reference',
            atom_structure_prior_independent=True,
            diagnostic_scope='fixed_training_subset_eval_mode_not_held_out')
        config['source_sha256']['multiflowdock/models/terminal_affinity_structure.py'] = sha(ROOT/'multiflowdock/models/terminal_affinity_structure.py')
        if a.atom_site_vectorized:
            config['source_sha256']['multiflowdock/models/affinity_atom_site_packed.py'] = sha(ROOT/'multiflowdock/models/affinity_atom_site_packed.py')
    state = None
    if a.resume_state:
        state = torch.load(a.resume_state, map_location='cpu', weights_only=True)
        validate_batch_continuation(state['provenance'], config,
                                   allow_effective_batch_change=a.allow_effective_batch_change,
                                   allow_epoch_extension=a.allow_epoch_extension)
    if a.resume:
        previous = json.loads((a.output_dir/'run_config.json').read_text())
        # Older single-sample commands predate these no-op runtime defaults.
        previous.setdefault('batch_size', 1)
        if previous != config:
            raise ValueError('RESUME_CONFIG_CHANGED')
    else:
        write_json(a.output_dir/'run_config.json', config)
    _, first_input, _ = train[0]
    trunk, trunk_cfg = load_model(a.trunk_checkpoint, device, frozen_item(first_input))
    trunk.requires_grad_(False); trunk.eval()
    legacy = torch.load(a.scorer_checkpoint if structure else a.legacy_checkpoint, map_location='cpu', weights_only=True)
    cfg = TerminalAffinityScorerConfig(**legacy['config']) if structure else legacy_config(legacy)
    if structure:
        scorer, migration = initialize_structure_scorer(legacy, a.structure_hidden)
        cfg = scorer.cfg
        parameter_n = sum(p.numel() for p in scorer.parameters())
        if not 29_500_000 <= parameter_n <= 30_500_000:
            raise ValueError('AFFINITY_PARAMETER_BUDGET:'+str(parameter_n))
        migration['trainable_parameters'] = parameter_n
    elif typed:
        if legacy.get('schema') != 'coflowdock_terminal_affinity_scorer_v1':
            raise ValueError('NOT_LEGACY_AFFINITY_CHECKPOINT')
        scorer = TerminalAffinityTypedScorer(cfg)
        scorer.load_state_dict(legacy['scorer'], strict=True)
        if cfg.type_num_classes != 2 or not all(torch.isfinite(v).all() for v in scorer.state_dict().values()):
            raise ValueError('INVALID_LEGACY_TYPED_CHECKPOINT')
        migration = dict(source_schema=legacy['schema'],schema=config['schema'],
            source_step=legacy.get('global_step'),loaded_tensors=len(scorer.state_dict()),
            all_legacy_parameters_preserved=True,optimizer_restored=False)
    else:
        scorer = TerminalAffinityEndpointScorer(cfg)
        migration = scorer.load_legacy(legacy)
    del legacy
    scorer.to(device)
    if structure:
        scorer.atom_site_vectorized = a.atom_site_vectorized
    optimizer = torch.optim.AdamW(parameter_groups(scorer, interface_lr=a.interface_lr, body_lr=a.body_lr), weight_decay=1e-4)
    epoch, position, step, best, stale = 0, 0, 0, math.inf, 0
    if a.resume or a.resume_state:
        if a.resume:
            state = torch.load(a.output_dir/'training_state_latest.pt', map_location='cpu', weights_only=True)
        scorer.load_state_dict(state['scorer'], strict=True); optimizer.load_state_dict(state['optimizer'])
        epoch,position,step,best,stale = [state[k] for k in ('epoch','position','step','best','stale')]
        torch.set_rng_state(state['rng_cpu']); torch.cuda.set_rng_state(state['rng_cuda'],device)
        if a.resume_state:
            migration.update(optimizer_restored=True, source_resume_state=str(a.resume_state),
                source_step=step, source_epoch=epoch, source_position=position,
                previous_effective_batch=state['provenance']['effective_batch'],
                effective_batch=config['effective_batch'],
                resume_semantics=('same_sample_cursor_optimizer_and_rng_changed_effective_batch_not_exact'
                    if state['provenance']['effective_batch'] != config['effective_batch'] else
                    'same_sample_order_and_update_boundaries_new_runtime_packing_not_bitwise'))
            if a.allow_epoch_extension:
                migration.update(previous_epoch_budget=state['provenance']['epochs'],
                    target_epoch_budget=a.epochs, remaining_complete_epochs=a.epochs-epoch,
                    resume_semantics='model_AdamW_RNG_and_sample_cursor_retained_explicit_epoch_extension')
            write_json(a.output_dir/'migration.json', migration)
    else:
        write_json(a.output_dir/'migration.json', migration)
    stopping = False
    def request_stop(signum, frame):
        nonlocal stopping
        stopping = True
        print('[STOP_REQUEST] finish current optimizer boundary', flush=True)
    signal.signal(signal.SIGTERM,request_stop); signal.signal(signal.SIGINT,request_stop)

    def save(reason, best_component=False):
        component = dict(schema=config['schema'], config=asdict(cfg), scorer=scorer.state_dict(), global_step=step,
                         epoch=epoch, position=position, endpoints=config['endpoints'], provenance=config, save_reason=reason)
        if structure:
            component['structure_hidden'] = a.structure_hidden
        save_pt(a.checkpoint_dir/'affinity_latest.pt',component)
        if best_component:
            save_pt(a.checkpoint_dir/'affinity_best.pt',component)
        save_pt(a.output_dir/'training_state_latest.pt',dict(component,optimizer=optimizer.state_dict(),
            step=step,best=best,stale=stale,rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state(device)))
        write_json(a.output_dir/'status.json',dict(status=reason,epoch=epoch,position=position,step=step,time=time.time()))

    def forward(dataset,indices):
        records = [dataset[index] for index in indices]
        rows = [record[0] for record in records]
        # No full/target sample is ever passed to Static preparation.
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            batch = collate_packed([frozen_item(record[1]) for record in records]).to(device)
            prior = trunk(**static_kwargs(batch,device,trunk_cfg))
        kwargs = measured_holo_batch_kwargs([record[2] for record in records],device)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out = scorer(static_prior=prior, **kwargs, return_aux=True)
        if not (out['aux']['n_edges'] > 0).all():
            raise ValueError('AFFINITY_EMPTY_TERMINAL_CONTACT_GRAPH:'+','.join(r['sample_uid'] for r in rows))
        if typed:
            if not torch.isfinite(out['p_affinity']).all() or not torch.isfinite(out['affinity_type_logits']).all():
                raise ValueError('NONFINITE_AFFINITY_OUTPUT:'+','.join(r['sample_uid'] for r in rows))
            return out,torch.tensor([row['p_value'] for row in rows],device=device),torch.ones(len(rows),dtype=torch.bool,device=device),rows
        target = torch.full((len(rows),2),float('nan'),device=device)
        mask = torch.zeros((len(rows),2),dtype=torch.bool,device=device)
        for i,row in enumerate(rows):
            endpoint = ENDPOINTS.index(row['endpoint'])
            target[i,endpoint]=row['p_value']; mask[i,endpoint]=True
        return out,target,mask,rows

    def evaluate():
        scorer.eval(); errors = {e:[] for e in ENDPOINTS}
        with torch.no_grad():
            for i in range(len(val)):
                out,target,mask,rows=forward(val,[i])
                row=rows[0]
                error=float(out['p_endpoint'].float()[mask]-target[mask])
                if not math.isfinite(error): raise ValueError('NONFINITE_VALIDATION')
                errors[row['endpoint']].append(error)
        values=[x for v in errors.values() for x in v]
        return dict(mae=sum(abs(x) for x in values)/len(values),
            endpoints={e:dict(n=len(v),mae=sum(abs(x) for x in v)/len(v),rmse=math.sqrt(sum(x*x for x in v)/len(v))) if v else {'n':0} for e,v in errors.items()})

    # This is an exposed training subset, never a validation/test split.
    diagnostic_indices = list(range(len(train)))
    random.Random(a.seed).shuffle(diagnostic_indices)
    diagnostic_indices = diagnostic_indices[:min(a.train_diagnostic_samples,len(train))]
    def structure_diagnostic():
        scorer.eval()
        values = []
        with torch.no_grad():
            for start in range(0,len(diagnostic_indices),a.batch_size):
                indices = diagnostic_indices[start:start+a.batch_size]
                out,target,_,rows = forward(train,indices)
                for row,pred,truth in zip(rows,out['p_affinity'].float().cpu().tolist(),target.cpu().tolist()):
                    values.append(dict(sample_uid=row['sample_uid'],endpoint=row['endpoint'],
                        pred=pred,target=truth,error=pred-truth))
        def summarize(xs):
            return dict(n=len(xs),mae=sum(abs(x['error']) for x in xs)/len(xs),
                rmse=math.sqrt(sum(x['error']**2 for x in xs)/len(xs))) if xs else {'n':0}
        report=dict(step=step,completed_epochs=epoch,scope='fixed_exposed_training_subset',
            eval_mode=True,overall=summarize(values),
            endpoints={e:summarize([x for x in values if x['endpoint']==e]) for e in ('Kd','Ki','IC50')},
            rows=values)
        write_json(a.output_dir/f'train_diagnostic_epoch{epoch:03d}.json',report)
        scorer.train()
        print('[TRAIN_DIAGNOSTIC]',json.dumps({k:v for k,v in report.items() if k!='rows'}),flush=True)

    print('[START]',json.dumps(dict(step=step,epoch=epoch,position=position,train=len(train),validation=len(val),
        gpus=[4],batch_size=a.batch_size,accumulation=a.accumulation,effective_batch=config['effective_batch'])),flush=True)
    if a.resume_state:
        save('epoch_extension_initial' if a.allow_epoch_extension else 'batch_continuation_initial')
    if step == 0:
        save('initial')
        if structure and not a.smoke_steps:
            structure_diagnostic()
        if not a.smoke_steps and not typed:
            metrics=evaluate(); best=metrics['mae']
            write_json(a.output_dir/'baseline_validation.json',metrics); save('baseline',True)
    while epoch<a.epochs:
        order=list(range(len(train))); random.Random(a.seed+epoch).shuffle(order)
        scorer.train()
        while position<len(order):
            start=time.monotonic(); end=min(position+config['effective_batch'],len(order))
            optimizer.zero_grad(set_to_none=True); total=0.; window_stats={}
            for cursor in range(position,end,a.batch_size):
                indices=order[cursor:min(cursor+a.batch_size,end)]
                out,target,mask,rows=forward(train,indices)
                if structure:
                    loss,stats=structure_affinity_loss(out,target,
                        torch.tensor([row['type_class_id'] for row in rows],device=device))
                elif typed:
                    loss,stats=terminal_affinity_loss(out,target,mask,
                        type_class_id=torch.tensor([row['type_class_id'] for row in rows],device=device),
                        w_value=1.,w_type=.03,w_nll=0. if epoch==0 else .01)
                else:
                    loss,stats=endpoint_loss(out,target,mask,w_nll=0. if epoch==0 else .01)
                if not torch.isfinite(loss): raise ValueError('NONFINITE_LOSS:'+','.join(r['sample_uid'] for r in rows))
                weight=len(rows)/(end-position)
                (loss*weight).backward(); total+=float(loss.detach())*weight
                for key in ('loss_value','loss_nll','loss_type','mae','mse','type_acc'):
                    if key in stats:
                        window_stats[key]=window_stats.get(key,0.)+stats[key]*weight
                del out,loss
            grad=torch.nn.utils.clip_grad_norm_(scorer.parameters(),1.,error_if_nonfinite=True)
            if any(p.grad is not None for p in trunk.parameters()): raise ValueError('STATIC_GRADIENT_LEAK')
            optimizer.step(); step+=1; position=end
            record=dict(step=step,epoch=epoch+1,position=position,epoch_samples=len(train),loss=total,
                grad=float(grad),seconds=time.monotonic()-start,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
            record.update(window_stats)
            if typed:
                record['type_head_grad_norm']=float(scorer.type_head.weight.grad.float().norm())
            if structure:
                record['value_head_grad_norm']=float(scorer.value_head.weight.grad.float().norm())
                record['structure_encoder_grad_norm']=math.sqrt(sum(float(p.grad.float().square().sum()) for p in scorer.structure_encoder.parameters() if p.grad is not None))
                record['absolute_geometry_grad_norm']=math.sqrt(sum(float(p.grad.float().square().sum()) for p in scorer.bond_strain_encoder.parameters() if p.grad is not None))
            with (a.output_dir/'metrics.jsonl').open('a',encoding='utf8') as f: f.write(json.dumps(record)+'\n')
            print('[UPDATE]',json.dumps(record),flush=True)
            if stopping or (a.smoke_steps and step>=a.smoke_steps):
                save('graceful_stop' if stopping else 'smoke_complete'); return
            if step%a.save_every==0: save('running')
        if typed:
            epoch+=1; position=0; save('epoch_complete')
            print('[EPOCH_COMPLETE]',epoch,'all_training_samples=',len(train),flush=True)
            if structure and not a.smoke_steps:
                structure_diagnostic()
            continue
        metrics=evaluate(); improved=metrics['mae']<best
        best=min(best,metrics['mae']); stale=0 if improved else stale+1
        epoch+=1; position=0
        write_json(a.output_dir/f'validation_epoch{epoch:03d}.json',metrics)
        save('epoch_complete',improved)
        print('[VALIDATION]',epoch,json.dumps(metrics),flush=True)
        if a.patience and stale>=a.patience:
            save('early_stopped'); return
    save('complete')


if __name__ == '__main__': main()
