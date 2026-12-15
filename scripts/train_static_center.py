"""Fit the single-center readout, or jointly fine-tune with existing Static losses.

Dedicated weights-only training entry: source cfg/seed/routing are reused.
One complex/rank/update; each epoch covers every source row exactly once.
torchrun is optional. Padding on the final distributed step has zero loss.
No automatic data exclusion, no PT rebuild, no Dynamic training.
"""
from __future__ import annotations
import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import sys
import signal
import time
from datetime import datetime
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from evaluate_static_trunk_dynamic_init import frozen_item, write_json
from evaluate_static_gate12_u8_decision import prepare_batch, static_kwargs, checkpoint_cfg_ns, resolve_clean_seed_contract
from static_trunk_v5_audit_utils import checkpoint_static_state, static_trunk_from_checkpoint_cfg, checkpoint_architecture, V6C_ARCHITECTURE_ID, autocast_context
from multiflowdock.data_v2.loader import StrictPTV2Loader
from multiflowdock.data_v2.contracts import BuildProfile
from multiflowdock.data_v2.collate import collate_strict_pt_v2
from multiflowdock.train.static_center_loss import static_center_loss
from multiflowdock.train.static_pt_v2_loss_adapter import bind_static_heavy_targets
from multiflowdock.train.static_trunk_losses import compute_static_trunk_losses
from multiflowdock.train.trainer_se3torsion_fm import _ddp_static_loss_terms, _static_uses_global_ddp_weighting
from multiflowdock.dynamic_v2.recovery import capture_rng_state, restore_rng_state


CURRENT_SAMPLE_UIDS: list[str] = []


def parse_stop_at(value: str | None) -> float | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError('CENTER_STOP_AT_REQUIRES_TIMEZONE')
    return parsed.timestamp()


def read_uid_list(path: Path | None) -> set[str]:
    if path is None or not path.is_file():
        return set()
    return {
        line.split('#', 1)[0].strip()
        for line in path.read_text(encoding='utf-8').splitlines()
        if line.split('#', 1)[0].strip()
    }


def atomic_torch_save(payload, path: Path) -> None:
    temporary = path.with_name(path.name + '.pending')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def item_sample_uid(item, source: str, index: int) -> str:
    meta = getattr(item, 'meta', None)
    if isinstance(meta, dict) and meta.get('sample_uid'):
        return str(meta['sample_uid'])
    complex_id = getattr(item, 'complex_id', None)
    return str(complex_id) if complex_id else f'{source}:{index}'


def load_center_model(checkpoint, state, kwargs, device):
    """Only a wholly absent center prefix may cold-start; partial heads fail."""
    source_enabled = bool(checkpoint.get('cfg', {}).get('static_center_enabled', False))
    has_center = any(k.startswith('center_head.') for k in state)
    if source_enabled != has_center:
        raise ValueError('CENTER_CHECKPOINT_CONFIG_STATE_MISMATCH')
    updated = dict(checkpoint, cfg=dict(checkpoint['cfg'], static_center_enabled=True))
    model = static_trunk_from_checkpoint_cfg(updated).to(device).eval()
    with torch.no_grad(), autocast_context(device):
        model(**kwargs)  # materialize legacy lazy input projections
    result = model.load_state_dict(state, strict=False)
    allowed = {k for k in model.state_dict() if k.startswith('center_head.')} if not has_center else set()
    if set(result.missing_keys) != allowed or result.unexpected_keys:
        raise ValueError(f'CENTER_STATE_MISMATCH:{result}')
    return model, updated


LEGACY_LOSSES = {
    'w_static_distance': 'distance',
    'w_static_pocket_retrieval': 'pocket_retrieval',
    'w_static_pocket_local_rank': 'pocket_local_rank',
    'w_static_pocket_calibration': 'pocket_calibration',
    'w_static_workspace8': 'workspace8',
    'w_static_workspace8_rank': 'workspace8_rank',
}


def legacy_objective(output, batch, cfg, step, real=True, *,
                     skip_ineligible=False, return_info=False,
                     heavy_target_mode='legacy_alias', strict_inputs=None, strict_targets=None):
    if heavy_target_mode in ('strict_pt_v2', 'strict_pt_v2_complete_heavy'):
        if strict_inputs is None or strict_targets is None:
            raise ValueError('CENTER_STRICT_HEAVY_BINDING_REQUIRES_TARGETS_AFTER_FORWARD')
        batch = bind_static_heavy_targets(batch, strict_inputs, strict_targets,
            complete_heavy_residues_only=heavy_target_mode == 'strict_pt_v2_complete_heavy')
    elif heavy_target_mode != 'legacy_alias':
        raise ValueError('CENTER_UNKNOWN_HEAVY_TARGET_MODE')
    if not _static_uses_global_ddp_weighting(cfg):
        raise ValueError('CENTER_JOINT_REQUIRES_GLOBAL_DDP_OBJECTIVE')
    result = compute_static_trunk_losses(static=output, batch=batch, cfg=cfg,
                                         optimizer_step=step, static_arch_update_step=step)
    stats = result['stats']
    info = {
        'static_labels_available': bool(stats.get('static_labels_available', 0.0)),
        'static_mapping_mode': stats.get('static_mapping_mode', 'unknown'),
        'static_complex_eligible_n': stats.get('static_complex_eligible_n'),
        'static_holo_res_valid_frac_mean_by_complex': stats.get(
            'static_holo_res_valid_frac_mean_by_complex'),
        'static_valid_pair_n_sum': stats.get('static_valid_pair_n_sum'),
        'static_heavy_target_mode': heavy_target_mode,
        # Keep the objective helper usable with lightweight test/mocking batches.
        # Real training batches always carry this field; a missing field only
        # means that the optional audit count is unavailable, not that loss
        # reduction should fail before it runs.
        'static_heavy_atom_target_n': int(
            getattr(getattr(batch, 'coflow_cold_protein_atom_valid', None), 'numel', lambda: 0)()),
        'static_heavy_partial_residues_omitted': getattr(batch, 'static_heavy_partial_residues_omitted', 0),
        'static_heavy_evaluable_n': stats.get('static_pocket_evaluable_n', 0.),
        'static_retrieval_active_n': stats.get('static_pocket_retrieval_active_n', 0.),
        'static_workspace8_valid_complex_n': stats.get('static_workspace8_valid_complex_n', 0.),
    }
    ineligible = not info['static_labels_available']
    if ineligible and not skip_ineligible:
        raise ValueError('CENTER_JOINT_STATIC_LABELS_UNAVAILABLE')
    if not real or ineligible:
        # Every rank must enter the same DDP reductions, including ranks whose
        # sample has no usable Static labels. Their local numerators and
        # denominators contribute zero, while other ranks retain valid losses.
        result = {k: v * 0. if torch.is_tensor(v) else v for k, v in result.items()}
    terms = _ddp_static_loss_terms(result, cfg=cfg)
    info['static_loss_components'] = {name: float(value.detach()) for name, value in terms.items()
                                     if name in ('distance', 'pocket_retrieval', 'workspace8')}
    weights = [(float(getattr(cfg, k, 0.)), v) for k, v in LEGACY_LOSSES.items()]
    if not any(w > 0 for w, _ in weights):
        raise ValueError('CENTER_JOINT_NO_ORIGINAL_OBJECTIVE')
    pocket_scale = result['stats']['static_pocket_loss_warmup_scale']
    # Phase B disables the legacy PF selector rank loss in production too.
    value = sum(w * terms[name] * (pocket_scale if name.startswith('pocket_') else 1.)
                for w, name in weights if w > 0)
    if ineligible:
        value = value * 0.
        info['status'] = 'quarantined_static_ineligible' if not real else 'static_ineligible'
    else:
        info['status'] = 'quarantined_oom' if not real else 'trained'
    return (value, info) if return_info else value


def append_sample_status(path, *, status: str, uid: str, source: str,
                         sample_index: int, epoch: int, slot: int, update: int,
                         **details: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'status': status, 'sample_uid': uid, 'source': source,
        'sample_index': int(sample_index), 'epoch': int(epoch),
        'slot': int(slot), 'update': int(update), **details,
    }
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(payload, sort_keys=True, ensure_ascii=False) + '\n')
        stream.flush()


def epoch_slots(n, world, rank, seed, epoch):
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed + epoch)).tolist()
    for start in range(0, n, world):
        index = start + rank
        yield order[index] if index < n else order[0], index < n, min(world, n - start)


def selected_source_indices(source, root_count):
    """Allow a durable source manifest to select rows without changing the PT root."""
    if 'indices' not in source:
        if root_count != source['count']:
            raise ValueError('CENTER_SOURCE_COUNT_CHANGED')
        return range(root_count)
    indices = source['indices']
    if source.get('root_count') != root_count:
        raise ValueError('CENTER_SOURCE_ROOT_COUNT_CHANGED')
    if not isinstance(indices, list) or len(indices) != source['count'] or not indices:
        raise ValueError('CENTER_SOURCE_SELECTION_COUNT')
    if any(type(i) is not int or not 0 <= i < root_count for i in indices):
        raise ValueError('CENTER_SOURCE_SELECTION_INDEX')
    if len(set(indices)) != len(indices):
        raise ValueError('CENTER_SOURCE_SELECTION_DUPLICATE')
    return indices


def validate_resume_config(config, saved_config, *, allow_epoch_extension=False):
    for key in ('sources', 'world_size', 'mode', 'seed', 'epochs', 'lr', 'trunk_lr', 'center_weight', 'support_weight', 'grad_accum_steps'):
        if config[key] != saved_config[key]:
            if key == 'epochs' and allow_epoch_extension and config[key] > saved_config[key]:
                continue
            raise ValueError(f'CENTER_RESUME_CHANGED:{key}')
    if config.get('static_heavy_target_mode', 'legacy_alias') != saved_config.get('static_heavy_target_mode', 'legacy_alias'):
        raise ValueError('CENTER_RESUME_CHANGED:static_heavy_target_mode')
    if config.get('fit_capacity_profile', False) != saved_config.get('fit_capacity_profile', False):
        raise ValueError('CENTER_RESUME_CHANGED:fit_capacity_profile')
    if config.get('fit_capacity_profile', False) and config.get('fit_schedule_epochs') != saved_config.get('fit_schedule_epochs'):
        raise ValueError('CENTER_RESUME_CHANGED:fit_schedule_epochs')


def capacity_lr_scale(completed_updates, samples, schedule_epochs):
    """A fixed exposure-based half-constant/half-cosine diagnostic schedule."""
    if samples < 1 or schedule_epochs < 2 or completed_updates < 0:
        raise ValueError('CENTER_CAPACITY_SCHEDULE_ARGUMENTS')
    phase = max(0., min(1., (completed_updates / samples - schedule_epochs / 2) / (schedule_epochs / 2)))
    return .01 + .99 * (1 + math.cos(math.pi * phase)) / 2


def disable_capacity_randomness(model):
    """Do not call eval(): preserve the production train/gradient pathway."""
    changed = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Dropout):
            changed.append(dict(module=name, kind='Dropout', previous=module.p))
            module.p = 0.
        if hasattr(module, 'ligand_geometry_dropout'):
            changed.append(dict(module=name, kind='ligand_geometry_dropout',
                                previous=float(module.ligand_geometry_dropout)))
            module.ligand_geometry_dropout = 0.
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--checkpoint-dir', type=Path,
                        help='Protected checkpoint directory; defaults to output-dir for local tests')
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--mode', choices=('head', 'joint'), default='head')
    parser.add_argument('--static-heavy-target-mode', choices=('legacy_alias', 'strict_pt_v2', 'strict_pt_v2_complete_heavy'),
                        default='legacy_alias', help='Explicit post-forward loss-only heavy labels; changes effective objective, not forward or PT')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--trunk-lr', type=float, default=1e-5)
    parser.add_argument('--support-weight', type=float, default=1.)
    parser.add_argument('--center-weight', type=float, default=1.)
    parser.add_argument('--seed', type=int, default=20260919)
    parser.add_argument('--resume', action='store_true', help='Restore this run, including optimizer/RNG/position')
    parser.add_argument('--allow-epoch-extension', action='store_true',
                        help='Explicitly allow increasing total epochs on resume; all other resume checks remain')
    parser.add_argument('--save-every-steps', type=int, default=50)
    parser.add_argument('--grad-accum-steps', type=int, default=1)
    parser.add_argument('--fit-capacity-profile', action='store_true',
                        help='Explicit bounded diagnostic: disable dropout/geometry dropout/AdamW decay; do not change labels, routing budgets or gradient topology')
    parser.add_argument('--fit-schedule-epochs', type=int, default=256,
                        help='Fixed total natural epochs of capacity LR schedule, independent of stage-resume epoch target')
    parser.add_argument('--stop-at', help='Timezone-aware ISO-8601 deadline; save and stop at the next update boundary')
    parser.add_argument('--sample-exclude-ids-file', type=Path,
                        help='Sample UIDs to replace with zero-weight healthy placeholders')
    parser.add_argument('--skip-ineligible-static-labels', action='store_true',
                        help='Skip the legacy Static loss when endpoint coverage is below its configured gate')
    parser.add_argument('--sample-status-dir', type=Path,
                        help='Per-rank JSONL sample ledger; defaults to OUTPUT_DIR/sample_status')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--static-schedule-step', type=int,
                        help='Explicit original-loss schedule position if absent from checkpoint (joint only)')
    args = parser.parse_args()
    if args.allow_epoch_extension and not args.resume:
        parser.error('--allow-epoch-extension requires --resume')
    if args.epochs < 1 or args.lr <= 0 or args.trunk_lr <= 0 or args.center_weight <= 0 or args.support_weight < 0 or args.save_every_steps < 1 or args.grad_accum_steps < 1:
        parser.error('Invalid training budget or loss weights')
    stop_at = parse_stop_at(args.stop_at)
    quarantine_uids = read_uid_list(args.sample_exclude_ids_file)
    if quarantine_uids and args.grad_accum_steps != 1:
        parser.error('--sample-exclude-ids-file currently requires --grad-accum-steps 1')
    world, rank = int(os.environ.get('WORLD_SIZE', '1')), int(os.environ.get('RANK', '0'))
    if args.fit_capacity_profile and (world != 1 or args.mode != 'joint' or args.grad_accum_steps != 1 or args.fit_schedule_epochs < 2 or args.epochs > args.fit_schedule_epochs):
        parser.error('Capacity diagnostic requires one rank, joint Trunk, accum1 and valid fixed schedule horizon')
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    device = torch.device(f'cuda:{local_rank}' if args.device == 'cuda' else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo')
    torch.manual_seed(args.seed)
    if args.fit_capacity_profile:
        import random
        import numpy as np
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.use_deterministic_algorithms(True)
    stop_requested = False
    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, request_stop)
    checkpoint_dir = args.checkpoint_dir or args.output_dir
    component_latest = checkpoint_dir / 'center_latest.pt'
    training_latest = checkpoint_dir / 'training_state_latest.pt'
    resume_path = training_latest if training_latest.is_file() else component_latest
    if args.resume and not resume_path.is_file():
        raise FileNotFoundError(training_latest)
    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=args.resume)
        if args.checkpoint_dir is not None:
            args.checkpoint_dir.mkdir(parents=True, exist_ok=args.resume)
    if world > 1:
        dist.barrier()
    status_dir = args.sample_status_dir or (args.output_dir / 'sample_status')
    status_path = status_dir / f'rank_{rank}.jsonl'
    status_dir.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()
    specs = json.loads(args.sources.read_text(encoding='utf-8'))
    loaders, work = {}, []
    for source in specs['sources']:
        key = source['source']
        if key in loaders:
            raise ValueError('CENTER_DUPLICATE_SOURCE')
        il = StrictPTV2Loader(source['root'], profile=BuildProfile.INPUT_ONLY)
        tl = StrictPTV2Loader(source['root'], profile=BuildProfile.GENERATOR_TRAINING)
        if len(tl) != len(il):
            raise ValueError('CENTER_SOURCE_COUNT_CHANGED')
        indices = selected_source_indices(source, len(il))
        loaders[key] = il, tl
        work.extend((key, i) for i in indices)
    if not work or len(work) != specs['total']:
        raise ValueError('CENTER_TOTAL_COUNT_CHANGED')
    placeholder_work = work[0]
    if quarantine_uids:
        placeholder_work = None
        for candidate_source, candidate_index in work:
            candidate_uid = str(loaders[candidate_source][0]._manifest(candidate_index)[1]['sample_uid'])
            if candidate_uid not in quarantine_uids:
                placeholder_work = (candidate_source, candidate_index)
                break
        if placeholder_work is None:
            raise ValueError('CENTER_NO_TRAINABLE_SAMPLES_REMAIN')
    checkpoint, state = checkpoint_static_state(resume_path if args.resume else args.checkpoint)
    if checkpoint.get('component') != 'static_trunk' or checkpoint_architecture(checkpoint) != V6C_ARCHITECTURE_ID:
        raise ValueError('CENTER_SOURCE_CHECKPOINT_UNSUPPORTED')
    cfg = checkpoint_cfg_ns(checkpoint)
    resolve_clean_seed_contract(checkpoint, args.checkpoint, cfg)
    capacity_parent_regularization = {}
    if args.fit_capacity_profile:
        prior_regularization = checkpoint.get('center_training', {}).get('capacity_diagnostic', {}).get('source_regularization', {})
        for key in ('static_ligand_geometry_dropout', 'static_global_recycle_feedback_dropout', 'static_global_pair_mixer_dropout'):
            capacity_parent_regularization[key] = prior_regularization.get(key, getattr(cfg, key, None))
            setattr(cfg, key, 0.)
    # Persist the resolved INPUT seed contract, including the legacy args.json case.
    checkpoint = dict(checkpoint, cfg=vars(cfg).copy())
    if getattr(cfg, 'static_workspace8_stage', '') not in ('B', 'B_PROBATION'):
        raise ValueError('CENTER_REQUIRES_FULL_STATIC_PHASE2')
    first = loaders[work[0][0]][0].load_index(work[0][1])
    kwargs = static_kwargs(prepare_batch(frozen_item(first), device), device, cfg)
    model, checkpoint = load_center_model(checkpoint, state, kwargs, device)
    capacity_randomness = disable_capacity_randomness(model) if args.fit_capacity_profile else []
    cfg = checkpoint_cfg_ns(checkpoint)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(args.mode == 'joint' or name.startswith('center_head.'))
    groups = [{'params': list(model.center_head.parameters()), 'lr': args.lr}]
    if args.mode == 'joint':
        groups.append({'params': [p for n, p in model.named_parameters() if not n.startswith('center_head.')],
                       'lr': args.trunk_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=0. if args.fit_capacity_profile else .01)
    wrapped = DDP(model, device_ids=[local_rank] if device.type == 'cuda' else None,
                  find_unused_parameters=True) if world > 1 else model
    config = dict(vars(args), sources=specs, world_size=world, samples=len(work),
                  initialization=('exact_run_resume' if args.resume else 'weights_only_fresh_optimizer'), pt_rebuild=False,
                  stop_at=args.stop_at, quarantine_file=(str(args.sample_exclude_ids_file)
                                                         if args.sample_exclude_ids_file else None),
                  center_parameters=sum(p.numel() for p in model.center_head.parameters()),
                  source_cfg=checkpoint['cfg'])
    config['effective_static_objective'] = dict(
        configured_objective=getattr(cfg, 'static_training_objective_id', None),
        heavy_target_binding=args.static_heavy_target_mode,
        original_forward_and_PT_unchanged=not args.fit_capacity_profile,
        PT_unchanged=True,
        diagnostic_forward_change='training_dropout_disabled' if args.fit_capacity_profile else None,
    )
    if args.fit_capacity_profile:
        config['capacity_diagnostic'] = dict(randomness_disabled=capacity_randomness,
            source_regularization=capacity_parent_regularization,
            weight_decay=0., architecture_shapes_unchanged=True,
            recycle_gradient_policy_unchanged=True, schedule='half_constant_half_cosine_to_1percent')
    continuation = checkpoint.get('continuation_provenance') or checkpoint.get('center_training', {}).get('continuation_provenance')
    if continuation is not None:
        config['continuation_provenance'] = continuation
    if checkpoint.get('declared_migration'):
        config['initialization'] = 'declared_hardware_path_objective_transition'
    config = {k: str(v) if isinstance(v, Path) else v for k, v in config.items()}
    if args.resume:
        saved_config = checkpoint['center_training']
        validate_resume_config(config, saved_config, allow_epoch_extension=args.allow_epoch_extension)
        optimizer.load_state_dict(checkpoint['optimizer'])
    if rank == 0:
        if args.resume and config['epochs'] != saved_config['epochs']:
            previous_config = args.output_dir / f'run_config_before_extension_{time.time_ns()}.json'
            previous_config.write_bytes((args.output_dir / 'run_config.json').read_bytes())
            write_json(args.output_dir / 'run_config.json', config)
            print(f'[CENTER_EPOCH_EXTENSION] old={saved_config["epochs"]} new={config["epochs"]} '
                  f'update={checkpoint["global_step"]} optimizer=restored', flush=True)
        if not args.resume:
            write_json(args.output_dir / 'run_config.json', config)
        print(f'[CENTER_TRAIN] mode={args.mode} samples={len(work)} parameters={config["center_parameters"]} '
              f'quarantined={len(quarantine_uids)} stop_at={args.stop_at or "none"}', flush=True)
    step = 0
    # Source schedule position is preserved for existing objectives only.
    source_step = args.static_schedule_step
    if source_step is None:
        source_step = checkpoint.get('static_arch_update_step')
    if args.mode == 'joint' and source_step is None:
        raise ValueError('CENTER_JOINT_NEEDS_SOURCE_STATIC_SCHEDULE_STEP')
    known_source_step = source_step
    source_step = int(source_step or 0)
    if source_step < 0:
        raise ValueError('CENTER_NEGATIVE_SCHEDULE_STEP')
    start_epoch, start_slot = 0, 0
    resumed_totals = None
    if args.resume:
        recovery = checkpoint['center_recovery']
        step = checkpoint['global_step']
        source_step = recovery['source_schedule_step']
        start_epoch, start_slot = recovery['epoch'], recovery['slot']
        resumed_totals = recovery['totals_by_rank'][rank].to(device)
        if resumed_totals.numel() == 5:
            resumed_totals = torch.cat((resumed_totals, resumed_totals.new_zeros(1)))
        if resumed_totals.numel() != 6:
            raise ValueError('CENTER_RECOVERY_TOTALS_SHAPE_MISMATCH')
        restore_rng_state(recovery['rng_by_rank'][rank], device)
        print(f'[CENTER_RESUMED] epoch={start_epoch} slot={start_slot} update={step}', flush=True)

    def save_state(epoch, slot, totals, reason):
        local = {'rng': capture_rng_state(device), 'totals': totals.detach().cpu()}
        states = [None] * world
        if world > 1:
            dist.all_gather_object(states, local)
        else:
            states = [local]
        if rank == 0:
            shared = {'component': 'static_trunk', 'cfg': checkpoint['cfg'],
                      'static_architecture_id': checkpoint_architecture(checkpoint),
                      'model': {'static_trunk.'+k: v.detach().cpu() for k, v in model.state_dict().items()},
                      'epoch': epoch, 'global_step': step,
                      'static_arch_update_step': (source_step + (step if args.mode == 'joint' else 0)
                                                 if known_source_step is not None else None),
                      'center_training': config, 'source_checkpoint': str(args.checkpoint),
                      'save_reason': reason}
            if config.get('continuation_provenance') is not None:
                shared['continuation_provenance'] = config['continuation_provenance']
            saved = dict(shared, optimizer=optimizer.state_dict(),
                         center_recovery={'epoch': epoch, 'slot': slot,
                                          'source_schedule_step': source_step,
                                          'rng_by_rank': [s['rng'] for s in states],
                                          'totals_by_rank': [s['totals'] for s in states]})
            atomic_torch_save(saved, training_latest)
            atomic_torch_save(shared, component_latest)
            print(f'[CENTER_SAVED] update={step} epoch={epoch} slot={slot} reason={reason} '
                  f'training_state={training_latest} component={component_latest}', flush=True)
        if world > 1:
            dist.barrier()

    zero_totals = torch.zeros(6, device=device, dtype=torch.float64)
    if not args.resume:
        save_state(0, 0, zero_totals, 'initial')
    window = torch.zeros(8, device=device, dtype=torch.float64)
    window_started = time.perf_counter()
    window_start_step = step
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(start_epoch, args.epochs):
        model.train(args.mode == 'joint')
        model.center_head.train()
        totals = resumed_totals if epoch == start_epoch and resumed_totals is not None else zero_totals.clone()
        for slot, (index, real, real_n) in enumerate(epoch_slots(len(work), world, rank, args.seed, epoch)):
            if epoch == start_epoch and slot < start_slot:
                continue
            group_start = slot // args.grad_accum_steps * args.grad_accum_steps
            update_boundary = (slot + 1) % args.grad_accum_steps == 0 or (slot + 1) * world >= len(work)
            deadline_reached = stop_at is not None and time.time() >= stop_at
            stopping = torch.tensor(int(slot == group_start and (
                stop_requested or deadline_reached or (args.output_dir/'graceful_stop.request').exists()
            )), device=device)
            if world > 1:
                dist.all_reduce(stopping, op=dist.ReduceOp.MAX)
            if stopping.item():
                save_state(epoch, slot, totals,
                           'scheduled_deadline' if deadline_reached else 'graceful_stop')
                if world > 1:
                    dist.destroy_process_group()
                return
            source, sample_index = work[index]
            il, tl = loaders[source]
            item = frozen_item(il.load_index(sample_index))
            sample_uid = item_sample_uid(item, source, sample_index)
            active = bool(real and sample_uid not in quarantine_uids)
            original_source, original_index = source, sample_index
            append_sample_status(status_path, status='started', uid=sample_uid,
                                 source=original_source, sample_index=original_index,
                                 epoch=epoch, slot=slot, update=step,
                                 active=active)
            active_n = torch.tensor(int(active), device=device)
            if world > 1:
                dist.all_reduce(active_n, op=dist.ReduceOp.SUM)
            active_global_n = int(active_n.item())
            if not active:
                source, sample_index = placeholder_work
                il, tl = loaders[source]
                item = frozen_item(il.load_index(sample_index))
            global CURRENT_SAMPLE_UIDS
            CURRENT_SAMPLE_UIDS = [sample_uid] if active else []
            kwargs = static_kwargs(prepare_batch(item, device), device, cfg)
            if slot == group_start:
                if args.fit_capacity_profile:
                    factor = capacity_lr_scale(step, len(work), args.fit_schedule_epochs)
                    for group, base_lr in zip(optimizer.param_groups, (args.lr, args.trunk_lr)):
                        group['lr'] = base_lr * factor
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext():
                output = wrapped(**kwargs)
                # Targets are read only after the prediction; never used for routing.
                sample = tl.load_index(sample_index)
                packed = collate_strict_pt_v2([sample])
                inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in packed.inputs.items()}
                targets = {k: v.to(device) if torch.is_tensor(v) else v for k, v in packed.targets.items()}
                if not torch.equal(inputs['prot_res_pos'], kwargs['prot_res_pos']):
                    raise ValueError('CENTER_PACKED_RESIDUE_ORDER_MISMATCH')
                terms = static_center_loss(output.center_logits_res, inputs, targets)
                loss = (args.center_weight * terms['loss_center'] + args.support_weight * terms['loss_support']) * (
                    world / active_global_n if active and active_global_n else 0.)
                old_loss = loss.new_zeros(())
                old_info = {'status': 'quarantined_oom' if not active else 'trained'}
                if args.mode == 'joint':
                    if args.skip_ineligible_static_labels:
                        old_loss, old_info = legacy_objective(
                            output, prepare_batch(frozen_item(sample), device),
                            cfg, source_step + step, active,
                            skip_ineligible=True, return_info=True,
                            heavy_target_mode=args.static_heavy_target_mode,
                            strict_inputs=inputs, strict_targets=targets)
                    else:
                        old_loss = legacy_objective(output, prepare_batch(frozen_item(sample), device),
                                                    cfg, source_step + step, active,
                                                    heavy_target_mode=args.static_heavy_target_mode,
                                                    strict_inputs=inputs, strict_targets=targets)
                    loss = loss + old_loss
                    if args.fit_capacity_profile and old_info.get('status') != 'trained':
                        raise ValueError('CENTER_CAPACITY_REQUIRES_ALL_SELECTED_STATIC_LABELS')
                append_sample_status(
                    status_path, status=old_info.get('status', 'trained'), uid=sample_uid,
                    source=original_source, sample_index=original_index,
                    epoch=epoch, slot=slot, update=step, active=active,
                    **{key: value for key, value in old_info.items()
                       if key != 'status'})
            if not torch.isfinite(loss):
                raise ValueError(f'CENTER_NONFINITE_LOSS:{source}:{sample_index}')
            # DDP averages gradients: compensate for zero-weight padding without
            # repeating a real sample's contribution at the end of an epoch.
            loss.backward()
            gradient = loss.new_zeros(())
            if update_boundary:
                CURRENT_SAMPLE_UIDS = []
                gradient = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1., error_if_nonfinite=True)
                if active_global_n:
                    optimizer.step()
            if active:
                totals += torch.tensor([1., float(terms['center_error_a']), float(terms['loss_support'].detach()),
                                        float(old_loss.detach()), 0., 0.], device=device)
                window[:4] += torch.tensor([1., float(terms['center_error_a']),
                                            float(terms['loss_support'].detach()),
                                            float(old_loss.detach())], device=device)
            elif real:
                totals[5] += 1.
                window[5] += 1.
            if old_info.get('status') in ('static_ineligible', 'quarantined_static_ineligible'):
                window[6] += 1.
            if update_boundary:
                totals[4] += float(gradient) * active_global_n / world
                window[4] += float(gradient)
                window[7] += 1.
                step += 1
            deadline_reached = stop_at is not None and time.time() >= stop_at
            stop_after_update = stop_requested or deadline_reached or (args.output_dir/'graceful_stop.request').exists()
            if world > 1:
                flag = torch.tensor(int(stop_after_update), device=device)
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                stop_after_update = bool(flag.item())
            if update_boundary and stop_after_update:
                save_state(epoch, slot + 1, totals,
                           'scheduled_deadline' if deadline_reached else 'graceful_stop')
                if world > 1:
                    dist.destroy_process_group()
                return
            if update_boundary and step % args.save_every_steps == 0:
                save_state(epoch, slot + 1, totals, 'periodic')
            if update_boundary and step % 10 == 0:
                reduced = window.clone()
                if world > 1:
                    dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
                values = reduced.cpu().tolist()
                active_count, update_count = int(values[0]), int(values[7])
                report = {
                    'scope': 'all_ranks_all_active_samples_since_last_report',
                    'epoch': epoch + 1, 'slot': slot + 1, 'update': step,
                    'active_samples': active_count, 'quarantined_samples': int(values[5]),
                    'static_ineligible_samples': int(values[6]),
                    'center_error_a': values[1] / active_count if active_count else None,
                    'support_loss': values[2] / active_count if active_count else None,
                    'original_loss': values[3] / active_count if active_count else None,
                    'grad_norm': values[4] / update_count if update_count else None,
                    'window_seconds': time.perf_counter() - window_started,
                    'cuda_peak_allocated_bytes': (int(torch.cuda.max_memory_allocated(device))
                                                  if device.type == 'cuda' and rank == 0 else None),
                    'cuda_peak_reserved_bytes': (int(torch.cuda.max_memory_reserved(device))
                                                 if device.type == 'cuda' and rank == 0 else None),
                }
                if args.fit_capacity_profile:
                    report['capacity_learning_rates'] = [g['lr'] for g in optimizer.param_groups]
                if rank == 0:
                    with (args.output_dir/'metrics.jsonl').open('a', encoding='utf-8') as stream:
                        stream.write(json.dumps(report, sort_keys=True)+'\n')
                    print('[CENTER_PROGRESS] '+json.dumps(report, sort_keys=True), flush=True)
                window.zero_()
                window_started = time.perf_counter()
                window_start_step = step
                if device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats(device)
        if world > 1:
            dist.all_reduce(totals)
        if int(totals[0] + totals[5]) != len(work):
            raise ValueError('CENTER_EPOCH_COVERAGE_MISMATCH')
        if rank == 0:
            trained = int(totals[0])
            report = dict(scope='epoch', epoch=epoch+1, samples=trained,
                          quarantined_samples=int(totals[5]), updates=step,
                          center_error_a=float(totals[1]/trained) if trained else None,
                          support_loss=float(totals[2]/trained) if trained else None,
                          original_loss=float(totals[3]/trained) if trained else None,
                          grad_norm=float(totals[4]/trained) if trained else None)
            with (args.output_dir/'metrics.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(report)+'\n')
            print('[CENTER_EPOCH] '+json.dumps(report), flush=True)
        save_state(epoch + 1, 0, zero_totals, 'epoch_complete')
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        if isinstance(exc, torch.OutOfMemoryError) or 'CUDA out of memory' in str(exc):
            print('[CENTER_OOM] sample_uids=' + json.dumps(CURRENT_SAMPLE_UIDS,
                  separators=(',', ':')), file=sys.stderr, flush=True)
        raise
