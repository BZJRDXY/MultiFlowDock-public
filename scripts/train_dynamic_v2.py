from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from multiflowdock.cuda_oom import is_cuda_oom_message


# Must be set before the first CUDA allocation.  Preserve explicit operator
# overrides for allocator debugging or compatibility work.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


PINNED_EQUIFORMER_V3_COMMIT = "a7300c58df683dc99cb48027d5bfd4c887486c48"
stop_requested = False


def _signal_handler(_signum, _frame):
    global stop_requested
    stop_requested = True


def _activate_upstream(root: Path) -> str:
    root = root.resolve()
    marker = root / "PINNED_UPSTREAM_COMMIT.txt"
    if (root / ".git").exists() and shutil.which("git"):
        commit = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
    elif marker.is_file():
        commit = marker.read_text(encoding="utf-8").strip()
    else:
        raise RuntimeError("DYNAMIC_V2_EQUIFORMER_COMMIT_UNVERIFIABLE")
    if commit != PINNED_EQUIFORMER_V3_COMMIT:
        raise RuntimeError(f"DYNAMIC_V2_EQUIFORMER_COMMIT_MISMATCH:{commit}")
    sys.path[:0] = [str(root), str(root / "packages/fairchem-core/src")]
    return commit


def _move(obj, device):
    import torch
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in obj.items()}


def _load_initial_weights(model, checkpoint_path: Path, *, payload=None) -> dict[str, object]:
    """Strictly reuse current weights or perform one documented scoped migration."""
    import torch
    from multiflowdock.dynamic_v2.contracts import (
        DYNAMIC_V2_ARCHITECTURE_ID, GEOMETRIC_DYNAMIC_V2_ARCHITECTURE_ID,
        LEGACY_DYNAMIC_V2_ARCHITECTURE_ID,
        DYNAMIC_V2_PROTEIN_STATE_PROTOCOL,
    )

    if payload is None:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    from multiflowdock.dynamic_v2.recovery import DYNAMIC_V2_RECOVERY_FORMAT
    if isinstance(payload, dict) and payload.get('checkpoint_format') == DYNAMIC_V2_RECOVERY_FORMAT:
        contract = payload['training_contract']
        if (contract['architecture_id'] != DYNAMIC_V2_ARCHITECTURE_ID
                or contract['equiformer_v3_upstream_commit'] != PINNED_EQUIFORMER_V3_COMMIT):
            raise ValueError('DYNAMIC_RECOVERY_WARM_START_ARCHITECTURE_MISMATCH')
        model.load_state_dict(payload['model'], strict=True)
        return {'mode': 'recovery-weights-only-new-dataset',
                'source_checkpoint': str(checkpoint_path.resolve()),
                'source_global_step': payload['global_step'],
                'source_architecture_id': contract['architecture_id'],
                'target_architecture_id': DYNAMIC_V2_ARCHITECTURE_ID,
                'loaded_tensor_n': len(payload['model']), 'rebuilt_prefixes': []}
    if not isinstance(payload, dict) or payload.get("component") != "dynamic_denoiser":
        raise ValueError("DYNAMIC_V2_INIT_CHECKPOINT_COMPONENT_INVALID")
    raw_source = payload.get("model")
    if not isinstance(raw_source, dict):
        raise ValueError("DYNAMIC_V2_INIT_CHECKPOINT_MODEL_MISSING")
    source = {}
    for key, value in raw_source.items():
        name = str(key)[len("module."):] if str(key).startswith("module.") else str(key)
        if name in source:
            raise ValueError(f"DYNAMIC_V2_INIT_CHECKPOINT_DUPLICATE:{name}")
        source[name] = value
    source_architecture = payload.get("architecture_id")
    if source_architecture is None and isinstance(payload.get("cfg"), dict):
        source_architecture = payload["cfg"].get("architecture_id")
    source_protocol = payload.get("training_protein_state_protocol")
    source_commit = payload.get("equiformer_v3_upstream_commit")
    if source_protocol != DYNAMIC_V2_PROTEIN_STATE_PROTOCOL:
        raise ValueError(f"DYNAMIC_V2_INIT_SOURCE_STATE_PROTOCOL:{source_protocol}")
    if source_commit != PINNED_EQUIFORMER_V3_COMMIT:
        raise ValueError(f"DYNAMIC_V2_INIT_SOURCE_UPSTREAM:{source_commit}")
    provenance = {
        "source_checkpoint": str(checkpoint_path.resolve()),
        "source_global_step": payload.get("global_step"),
        "source_training_protein_state_protocol": source_protocol,
        "source_equiformer_v3_upstream_commit": source_commit,
        "source_protein_source_policy": payload.get("protein_source_policy", "exact_apo"),
        "source_ligand_endpoint_target_policy": payload.get(
            "ligand_endpoint_target_policy", "measured_holo_minus_seed_v1"
        ),
    }

    if source_architecture == DYNAMIC_V2_ARCHITECTURE_ID:
        model.load_state_dict(source, strict=True)
        return {
            **provenance,
            "mode": "same-architecture-weights-only",
            "source_architecture_id": source_architecture,
            "target_architecture_id": DYNAMIC_V2_ARCHITECTURE_ID,
            "loaded_tensor_n": len(source),
            "rebuilt_prefixes": [],
            "frame_input_columns_reused": 11,
        }
    if source_architecture == GEOMETRIC_DYNAMIC_V2_ARCHITECTURE_ID:
        rebuilt_prefixes = ("lig_rotation_head.", "prot_chi_head.")
        for prefix in rebuilt_prefixes:
            if not any(key.startswith(prefix) for key in source):
                raise ValueError(
                    f"DYNAMIC_V2_INIT_SOURCE_REBUILT_PREFIX_MISSING:{prefix[:-1]}"
                )
        target = model.state_dict()
        reused = 0
        for key, value in target.items():
            if key.startswith(rebuilt_prefixes):
                continue
            if key not in source:
                raise ValueError(f"DYNAMIC_V2_INIT_UNAUTHORIZED_MISSING:{key}")
            if tuple(source[key].shape) != tuple(value.shape):
                raise ValueError(f"DYNAMIC_V2_INIT_UNAUTHORIZED_SHAPE:{key}")
            target[key] = source[key]
            reused += 1
        unexpected = [
            key for key in source
            if not key.startswith(rebuilt_prefixes) and key not in target
        ]
        if unexpected:
            raise ValueError(
                f"DYNAMIC_V2_INIT_UNAUTHORIZED_UNEXPECTED:{unexpected[:8]}"
            )
        model.load_state_dict(target, strict=True)
        return {
            **provenance,
            "mode": "geometric-v2-to-angular-v3-two-head-weights-only",
            "source_architecture_id": source_architecture,
            "target_architecture_id": DYNAMIC_V2_ARCHITECTURE_ID,
            "loaded_tensor_n": reused,
            "rebuilt_prefixes": [prefix[:-1] for prefix in rebuilt_prefixes],
            "frame_input_columns_reused": 11,
        }
    if source_architecture != LEGACY_DYNAMIC_V2_ARCHITECTURE_ID:
        raise ValueError(
            f"DYNAMIC_V2_INIT_CHECKPOINT_ARCHITECTURE_UNSUPPORTED:{source_architecture}"
        )

    rebuilt_prefixes = (
        "lig_rotation_head.",
        "prot_frame_translation_head.",
        "prot_frame_rotation_head.",
        "prot_chi_head.",
    )
    target = model.state_dict()
    reused = 0
    for key, value in target.items():
        if key == "frame_vector_input.weight" or key.startswith(rebuilt_prefixes):
            continue
        if key not in source:
            raise ValueError(f"DYNAMIC_V2_INIT_UNAUTHORIZED_MISSING:{key}")
        if tuple(source[key].shape) != tuple(value.shape):
            raise ValueError(f"DYNAMIC_V2_INIT_UNAUTHORIZED_SHAPE:{key}")
        target[key] = source[key]
        reused += 1
    unexpected = [
        key for key in source
        if key != "frame_vector_input.weight"
        and not key.startswith(rebuilt_prefixes)
        and key not in target
    ]
    if unexpected:
        raise ValueError(f"DYNAMIC_V2_INIT_UNAUTHORIZED_UNEXPECTED:{unexpected[:8]}")
    old_frame = source.get("frame_vector_input.weight")
    new_frame = target["frame_vector_input.weight"].clone()
    if (not torch.is_tensor(old_frame)
            or tuple(old_frame.shape) != (new_frame.shape[0], 7)
            or new_frame.shape[1] != 11):
        raise ValueError("DYNAMIC_V2_INIT_FRAME_INPUT_MIGRATION_SHAPE")
    new_frame[:, :7].copy_(old_frame.to(new_frame))
    new_frame[:, 7:].zero_()
    target["frame_vector_input.weight"] = new_frame
    model.load_state_dict(target, strict=True)
    return {
        **provenance,
        "mode": "legacy-v1-to-v2-scoped-weights-only",
        "source_architecture_id": source_architecture,
        "target_architecture_id": DYNAMIC_V2_ARCHITECTURE_ID,
        "loaded_tensor_n": reused + 1,
        "rebuilt_prefixes": [prefix[:-1] for prefix in rebuilt_prefixes],
        "frame_input_columns_reused": 7,
        "frame_input_columns_zero_initialized": 4,
    }


def _inherit_adamw_for_new_population(optimizer, payload, contract):
    """Carry compatible AdamW moments into a new stage without its old cursor or RNG."""
    from multiflowdock.dynamic_v2.recovery import DYNAMIC_V2_RECOVERY_FORMAT

    if payload.get("checkpoint_format") != DYNAMIC_V2_RECOVERY_FORMAT:
        raise ValueError("DYNAMIC_V2_INIT_ADAMW_REQUIRES_FULL_RECOVERY")
    saved = payload["training_contract"]
    immutable = ("architecture_id", "dynamic_config", "equiformer_v3_upstream_commit",
                 "lr", "weight_decay", "grad_clip", "loss_config", "time_sampling_policy",
                 "protein_source_policy", "ligand_endpoint_target_policy", "activation_checkpointing")
    mismatches = [key for key in immutable if saved.get(key) != contract.get(key)]
    if mismatches:
        raise ValueError(f"DYNAMIC_V2_INIT_ADAMW_CONTRACT_MISMATCH:{mismatches}")
    inherited = payload["optimizer"]
    if not inherited["state"] or len(inherited["param_groups"]) != len(optimizer.param_groups):
        raise ValueError("DYNAMIC_V2_INIT_ADAMW_STATE_OR_GROUPS_INVALID")
    for old_group, new_group in zip(inherited["param_groups"], optimizer.param_groups, strict=True):
        if ({k: v for k, v in old_group.items() if k != "params"}
                != {k: v for k, v in new_group.items() if k != "params"}
                or len(old_group["params"]) != len(new_group["params"])):
            raise ValueError("DYNAMIC_V2_INIT_ADAMW_GROUP_MISMATCH")
        for key, param in zip(old_group["params"], new_group["params"], strict=True):
            if key not in inherited["state"]:
                continue  # AdamW states are allocated lazily for previously used parameters.
            state = inherited["state"][key]
            if (state["step"].numel() != 1 or any(state[name].shape != param.shape
                    for name in ("exp_avg", "exp_avg_sq"))):
                raise ValueError(f"DYNAMIC_V2_INIT_ADAMW_MOMENT_SHAPE:{key}")
    optimizer.load_state_dict(inherited)


class PTDatasetView:
    """Module-level so DataLoader spawn workers can pickle the dataset."""

    def __init__(self, root):
        from multiflowdock.data_v2.contracts import BuildProfile
        from multiflowdock.data_v2.loader import StrictPTV2Loader
        self.loader = StrictPTV2Loader(root, profile=BuildProfile.GENERATOR_TRAINING)

    def __len__(self):
        return len(self.loader)

    def __getitem__(self, index):
        return self.loader.load_index(index)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt-root", action="append", required=True)
    ap.add_argument("--equiformer-root", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--allow-precreated-run", type=int, choices=(0, 1), default=0,
                    help="Allow only launcher/auto-OOM files in a new output directory")
    ap.add_argument("--component-checkpoint-root", required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument('--stop-at', help='Timezone-aware deadline; save at the next optimizer boundary')
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum-steps", type=int, default=1)
    ap.add_argument("--oom-quarantine-ids-file", help="Run-local temporary exclusions; preserves original sampler slots")
    ap.add_argument("--allow-world-size-transition", type=int, choices=(0, 1), default=0)
    ap.add_argument("--allow-global-batch-change", type=int, choices=(0, 1), default=0,
                    help="Explicit world transition with changed global batch; may replay boundary rows")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--prefetch-factor", type=int, default=2)
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--activation-checkpointing", type=int, choices=(0, 1), default=1)
    ap.add_argument("--activation-cpu-offload", type=int, choices=(0, 1), default=0)
    ap.add_argument(
        "--activation-cpu-offload-ids-file",
        help="Optional sample-UID list; only matching batches use activation CPU offload",
    )
    ap.add_argument("--activation-edge-tile-ids-file",
                    help="Opt in to S² edge tiling plus CPU offload for the listed sample UIDs")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--coordinate-aux-weight", type=float, default=0.0)
    ap.add_argument(
        "--time-sampling-policy",
        choices=("startup_mixture_v1", "uniform_v1"),
        default="startup_mixture_v1",
    )
    ap.add_argument(
        "--init-checkpoint",
        help="Denoiser-only weights initialization; this is never exact resume",
    )
    ap.add_argument(
        "--resume-state",
        help="Exact in-run recovery state; restores model, optimizer, RNG and batch position",
    )
    ap.add_argument("--protein-source-policy", choices=("apo_near_v1", "exact_apo"),
                    default="apo_near_v1")
    ap.add_argument(
        "--ligand-endpoint-target-policy",
        choices=("measured_holo_minus_seed_v1", "best_legal_reachable_v1"),
        default="measured_holo_minus_seed_v1",
        help=(
            "Legacy measured-angle endpoint, or strict per-sample selection of the "
            "stored legal reachable witness. Existing commands keep legacy behavior."
        ),
    )
    ap.add_argument("--seed", type=int, default=20260907)
    ap.add_argument("--save-every-steps", type=int, default=2000)
    ap.add_argument(
        "--recovery-save-every-steps",
        type=int,
        default=0,
        help="Overwrite one exact-resume state every N optimizer steps; 0 disables it",
    )
    ap.add_argument("--max-steps", type=int, default=0, help="0 means natural full epochs; positive is smoke/overfit only")
    ap.add_argument("--sample-limit", type=int, default=0,
                    help="positive selects the first N samples for an explicit smoke/overfit run")
    ap.add_argument("--subset-file", help="Root-bound train/validation selection JSON")
    ap.add_argument("--init-adamw-from-checkpoint", action="store_true",
                    help="For a new population, inherit AdamW from --init-checkpoint (full recovery); start a new cursor and RNG stream")
    args = ap.parse_args()
    stop_deadline = None
    if args.stop_at:
        deadline = datetime.fromisoformat(args.stop_at)
        if deadline.tzinfo is None or args.recovery_save_every_steps < 1:
            raise ValueError('TIMED_TRAINING_REQUIRES_TIMEZONE_AND_RECOVERY')
        stop_deadline = deadline.timestamp()
        if time.time() >= stop_deadline:
            print('[DEADLINE_PASSED] No training started', flush=True)
            return 0
    if args.grad_accum_steps < 1 or args.batch_size < 1:
        raise ValueError("DYNAMIC_V2_BATCH_CONFIG_INVALID")
    if args.cpu_threads < 1 or args.prefetch_factor < 1:
        raise ValueError("DYNAMIC_V2_CPU_PIPELINE_CONFIG_INVALID")
    if args.coordinate_aux_weight != 0:
        raise ValueError("DYNAMIC_V2_COORDINATE_AUX_REQUIRES_CONSTRAINED_ROLLOUT")
    os.environ.setdefault("OMP_NUM_THREADS", str(args.cpu_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(args.cpu_threads))
    upstream_commit = _activate_upstream(Path(args.equiformer_root))
    init_checkpoint = Path(args.init_checkpoint).resolve() if args.init_checkpoint else None
    if init_checkpoint is not None and not init_checkpoint.is_file():
        raise FileNotFoundError(init_checkpoint)
    if args.init_adamw_from_checkpoint and init_checkpoint is None:
        raise ValueError("DYNAMIC_V2_INIT_ADAMW_REQUIRES_CHECKPOINT")
    resume_state = Path(args.resume_state).resolve() if args.resume_state else None
    if resume_state is not None and not resume_state.is_file():
        raise FileNotFoundError(resume_state)
    if args.recovery_save_every_steps < 0:
        raise ValueError("DYNAMIC_V2_RECOVERY_SAVE_INTERVAL_INVALID")
    selective_offload_uids: set[str] = set()
    tiled_uids: set[str] = set()
    quarantine_uids: set[str] = set()
    if args.oom_quarantine_ids_file:
        if args.batch_size != 1:
            raise ValueError("QUARANTINE_REQUIRES_BATCH_SIZE_ONE")
        quarantine_uids = {
            line.split("#", 1)[0].strip()
            for line in Path(args.oom_quarantine_ids_file).read_text(encoding="utf-8").splitlines()
            if line.split("#", 1)[0].strip()
        }
    if args.activation_cpu_offload_ids_file:
        offload_ids_path = Path(args.activation_cpu_offload_ids_file).resolve()
        if not offload_ids_path.is_file():
            raise FileNotFoundError(offload_ids_path)
        selective_offload_uids = {
            line.split("#", 1)[0].strip()
            for line in offload_ids_path.read_text(encoding="utf-8").splitlines()
            if line.split("#", 1)[0].strip()
        }
    if args.activation_edge_tile_ids_file:
        if args.batch_size != 1 or not args.activation_checkpointing:
            raise ValueError("DYNAMIC_V2_EDGE_TILING_REQUIRES_BATCH1_AND_CHECKPOINTING")
        tiled_uids = {
            line.split("#", 1)[0].strip()
            for line in Path(args.activation_edge_tile_ids_file).read_text(encoding="utf-8").splitlines()
            if line.split("#", 1)[0].strip()
        }

    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import ConcatDataset, DataLoader, DistributedSampler, Subset
    from multiflowdock.data_v2.collate import collate_strict_pt_v2
    from multiflowdock.dynamic_v2.contracts import DynamicV2Config
    from multiflowdock.dynamic_v2.loss import DynamicV2LossConfig, dynamic_v2_flow_loss
    from multiflowdock.dynamic_v2.evaluation import (
        inter_residue_covalent_metrics,
        velocity_amplitude_alignment,
    )
    from multiflowdock.dynamic_v2.model import DynamicV2Denoiser
    from multiflowdock.dynamic_v2.recovery import (
        DYNAMIC_V2_RECOVERY_FORMAT,
        atomic_torch_save,
        capture_rng_state,
        convert_resume_batches,
        quarantine_batches,
        normalize_resume_position,
        restore_rng_state,
        validate_recovery_payload,
    )
    from multiflowdock.dynamic_v2.state import (
        build_fm_training_state, build_true_pocket_training_mask, PROTEIN_SOURCE_NOISE,
    )

    distributed = "RANK" in os.environ
    if distributed:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if distributed else 0
    world = dist.get_world_size() if distributed else 1
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda": torch.cuda.set_device(device)
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed + rank)
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    outdir = Path(args.outdir).resolve()
    component_base = Path(args.component_checkpoint_root).resolve()
    # The protected checkpoint root supplied by the launcher is the portable
    # authority for the installation's outputs directory.  This preserves the
    # original scope guard without binding training to one server mount path.
    outputs = component_base.parent
    if (not outdir.is_relative_to(outputs) or outdir == outputs
            or component_base != outputs / "ckpt"
            or outdir.is_relative_to(component_base)):
        raise ValueError("DYNAMIC_V2_OUTPUT_SCOPE_INVALID")
    component_root = component_base / "denoiser" / outdir.name
    if rank == 0:
        if resume_state is None:
            if args.allow_precreated_run:
                allowed = {"launcher.log", "auto_oom.log", "auto_oom_state.json", "auto_oom_attempts",
                           "activation_cpu_offload_sample_uids.txt", "oom_quarantine_sample_uids.txt",
                           "activation_edge_tile_sample_uids.txt"}
                if not outdir.is_dir() or not {entry.name for entry in outdir.iterdir()} <= allowed:
                    raise FileExistsError(f"DYNAMIC_V2_PRECREATED_OUTDIR_INVALID:{outdir}")
            else:
                outdir.mkdir(parents=True, exist_ok=False)
        elif not (outdir / "run_config.json").is_file():
            raise ValueError("DYNAMIC_V2_RECOVERY_OUTDIR_NOT_INITIALIZED")
        component_root.mkdir(parents=True, exist_ok=True)
    if distributed: dist.barrier()

    dataset = ConcatDataset([PTDatasetView(root) for root in args.pt_root])
    selected_indices = None
    if args.subset_file:
        if args.sample_limit:
            raise ValueError("SUBSET_FILE_AND_SAMPLE_LIMIT_ARE_EXCLUSIVE")
        from multiflowdock.dynamic_v2.subset import load_subset
        selected_indices = load_subset(args.subset_file, args.pt_root, "train")
        dataset = Subset(dataset, selected_indices)
    if args.sample_limit > 0:
        if args.max_steps <= 0:
            raise ValueError("DYNAMIC_V2_SAMPLE_LIMIT_REQUIRES_MAX_STEPS")
        if args.sample_limit > len(dataset):
            raise ValueError("DYNAMIC_V2_SAMPLE_LIMIT_EXCEEDS_DATASET")
        dataset = Subset(dataset, range(args.sample_limit))
    recovery_enabled = args.recovery_save_every_steps > 0 or resume_state is not None
    sampler = (
        DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True,
                           seed=args.seed, drop_last=False)
        if distributed or recovery_enabled else None
    )
    loader_generator = torch.Generator() if recovery_enabled else None
    if loader_generator is not None:
        loader_generator.manual_seed(args.seed + 100_000 + rank)
    loader_kwargs = {
        "batch_size": args.batch_size,
        "sampler": sampler,
        "shuffle": sampler is None,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "collate_fn": collate_strict_pt_v2,
        "persistent_workers": args.num_workers > 0,
    }
    if loader_generator is not None:
        loader_kwargs["generator"] = loader_generator
    if args.num_workers > 0:
        loader_kwargs.update(
            prefetch_factor=args.prefetch_factor,
            multiprocessing_context="spawn",
        )
    loader = DataLoader(dataset, **loader_kwargs)
    probe = next(iter(loader))
    cfg = DynamicV2Config(
        lig_atom_feat_dim=int(probe.inputs["lig_atom_feat"].shape[-1]),
        prot_res_feat_dim=int(probe.inputs["prot_res_feat"].shape[-1]),
        prot_atom_feat_dim=int(probe.inputs["prot_atom_feat"].shape[-1]),
        esm_dim=int(probe.inputs["esm_res_emb"].shape[-1]),
        activation_checkpointing=bool(args.activation_checkpointing),
    )
    model = DynamicV2Denoiser(cfg).to(device)
    if args.activation_edge_tile_ids_file:
        model.backbone.install_sample_edge_tiling()
    recovery_payload = (
        torch.load(resume_state, map_location="cpu", weights_only=False)
        if resume_state is not None else None
    )
    initial_payload = (torch.load(init_checkpoint, map_location="cpu", weights_only=False)
                       if recovery_payload is None and args.init_adamw_from_checkpoint else None)
    if recovery_payload is not None:
        saved_quarantine = set(recovery_payload.get("quarantined_sample_uids", []))
        if not saved_quarantine.issubset(quarantine_uids):
            raise ValueError("DYNAMIC_V2_RECOVERY_QUARANTINE_LIST_MISSING_ENTRIES")
        raw_model = recovery_payload.get("model")
        if not isinstance(raw_model, dict):
            raise ValueError("DYNAMIC_V2_RECOVERY_MODEL_MISSING")
        model.load_state_dict(raw_model, strict=True)
        initialization = recovery_payload.get("initialization")
        if not isinstance(initialization, dict):
            raise ValueError("DYNAMIC_V2_RECOVERY_INITIALIZATION_MISSING")
    else:
        initialization = (
            _load_initial_weights(model, init_checkpoint, payload=initial_payload)
            if init_checkpoint is not None else {
                "mode": "fresh-random-initialization",
                "source_architecture_id": None,
                "target_architecture_id": cfg.architecture_id,
            }
        )
    budget = model.parameter_budget()
    if not budget["within_70_80m"]:
        raise RuntimeError(f"DYNAMIC_V2_PARAMETER_BUDGET_FAILED:{budget}")
    # Optional context adapters may be absent from this forward graph.  They
    # must not leave the DDP reducer waiting for nonexistent gradients.
    train_model = DistributedDataParallel(model, device_ids=[local_rank],
                                          find_unused_parameters=True) if distributed else model
    optimizer = torch.optim.AdamW(train_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_cfg = DynamicV2LossConfig(coordinate_aux=args.coordinate_aux_weight)
    training_contract = {
        "architecture_id": cfg.architecture_id,
        "dynamic_config": asdict(cfg),
        "equiformer_v3_upstream_commit": upstream_commit,
        "pt_roots": [str(Path(x).resolve()) for x in args.pt_root],
        "subset_file": str(Path(args.subset_file).resolve()) if args.subset_file else None,
        "training_sample_indices": selected_indices,
        "dataset_sample_n": len(dataset),
        "world_size": world,
        "batch_size_per_rank": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "sample_limit": args.sample_limit,
        "seed": args.seed,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "loss_config": asdict(loss_cfg),
        "time_sampling_policy": args.time_sampling_policy,
        "protein_source_policy": args.protein_source_policy,
        "ligand_endpoint_target_policy": args.ligand_endpoint_target_policy,
            "activation_checkpointing": bool(args.activation_checkpointing),
        }
    if args.activation_edge_tile_ids_file:
        training_contract["sample_memory_policy"] = "s2_edge_tile_and_offload_v1"
    if initial_payload is not None:
        _inherit_adamw_for_new_population(optimizer, initial_payload, training_contract)
        initialization["mode"] = "recovery-weights-and-adamw-new-population"
        initialization["loaded_adamw_states"] = len(initial_payload["optimizer"]["state"])
        del initial_payload
    world_transition = False
    transition_details = {}
    if recovery_payload is not None:
        validate_recovery_payload(recovery_payload, training_contract, world,
                                  bool(args.allow_world_size_transition),
                                  bool(args.allow_global_batch_change))
        world_transition = recovery_payload["training_contract"]["world_size"] != world
        optimizer.load_state_dict(recovery_payload["optimizer"])
        global_step = int(recovery_payload["global_step"])
        start_epoch, resume_completed_batches = normalize_resume_position(
            recovery_payload["epoch"],
            (convert_resume_batches(recovery_payload, training_contract,
                                    bool(args.allow_global_batch_change)) if world_transition
             else recovery_payload["completed_batches_in_epoch"]),
            len(loader),
        )
        resume_rng_states = None if world_transition else recovery_payload["rng_states_by_rank"]
        if resume_completed_batches % args.grad_accum_steps:
            raise ValueError("DYNAMIC_V2_RECOVERY_NOT_AT_OPTIMIZER_BOUNDARY")
        if world_transition:
            saved_contract = recovery_payload["training_contract"]
            old_world = int(saved_contract["world_size"])
            old_batch = int(saved_contract["batch_size_per_rank"])
            old_prefix = int(recovery_payload["completed_batches_in_epoch"]) * old_world * old_batch
            new_prefix = resume_completed_batches * world * args.batch_size
            transition_details = {
                "old_world_size": old_world,
                "old_global_batch": old_world * old_batch * int(saved_contract.get("grad_accum_steps", 1)),
                "new_global_batch": world * args.batch_size * args.grad_accum_steps,
                "boundary_replayed_samples": max(0, min(len(dataset), old_prefix) - new_prefix)
                    if start_epoch == int(recovery_payload["epoch"]) else 0,
                "sampler_padding_samples_per_epoch": sampler.total_size - len(dataset),
            }
    else:
        global_step = 0
        start_epoch = 0
        resume_completed_batches = 0
        resume_rng_states = None
    time_bucket_counts = torch.zeros(3, dtype=torch.long, device=device)
    coverage = dict(recovery_payload.get("sample_coverage", {}) if recovery_payload else {})
    coverage.setdefault("tracked_from_optimizer_step", global_step)
    coverage.setdefault("trained_sample_exposures", 0)
    coverage.setdefault("quarantined_sample_exposures", 0)
    if recovery_payload is not None and rank == 0:
        saved_buckets = recovery_payload.get("time_bucket_counts_rank0", [0, 0, 0])
        time_bucket_counts.copy_(torch.as_tensor(saved_buckets, device=device))
    head_prefixes = (
        "lig_translation_head", "lig_rotation_head", "lig_torsion_head",
        "prot_frame_translation_head", "prot_frame_rotation_head", "prot_chi_head",
    )

    def save_checkpoint(name: str, reason: str) -> Path | None:
        if rank != 0: return None
        core = train_model.module if distributed else train_model
        payload = {
            "checkpoint_format": "coflowdock-training-component-v1",
            "component_contract": "coflowdock-training-component-v1",
            "component": "dynamic_denoiser",
            "checkpoint_scope": "denoiser-only",
            "weights_only": True,
            "architecture_id": cfg.architecture_id,
            "training_protein_state_protocol": cfg.protein_state_protocol,
            "equiformer_v3_upstream_commit": upstream_commit,
            "model": core.state_dict(), "cfg": asdict(cfg),
            "global_step": global_step, "save_reason": reason,
            "initialization": initialization,
            "time_sampling_policy": args.time_sampling_policy,
            "protein_source_policy": args.protein_source_policy,
            "ligand_endpoint_target_policy": args.ligand_endpoint_target_policy,
            "protein_source_noise": PROTEIN_SOURCE_NOISE if args.protein_source_policy == "apo_near_v1" else None,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "pt_roots": [str(Path(x).resolve()) for x in args.pt_root],
            "training_sample_indices": selected_indices,
            "quarantined_sample_uids": sorted(quarantine_uids),
            "sample_coverage": dict(coverage),
        }
        path = outdir / name.replace("denoiser__", "denoiser__denoiser-only__", 1)
        torch.save(payload, path)
        return path

    def publish_component(saved: Path | None) -> Path | None:
        if rank != 0 or saved is None:
            return None
        destination = component_root / saved.name
        shutil.copy2(saved, destination)
        return destination

    def reconcile_metrics_for_resume() -> None:
        if rank != 0 or resume_state is None:
            return
        metrics_path = outdir / "metrics.jsonl"
        if not metrics_path.is_file():
            return
        kept: list[str] = []
        discarded: list[str] = []
        for line_number, line in enumerate(
            metrics_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            try:
                step = int(json.loads(line)["step"])
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"DYNAMIC_V2_RECOVERY_METRICS_INVALID:line={line_number}"
                ) from exc
            (kept if step <= global_step else discarded).append(line)
        if not discarded:
            return
        recovery_dir = outdir / "recovery"
        recovery_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        archive = recovery_dir / f"discarded_metrics_after_step{global_step}_{stamp}.jsonl"
        archive.write_text("\n".join(discarded) + "\n", encoding="utf-8")
        temporary = metrics_path.with_name(metrics_path.name + ".tmp")
        temporary.write_text(
            ("\n".join(kept) + "\n") if kept else "", encoding="utf-8"
        )
        temporary.replace(metrics_path)
        print(
            "[DYNAMIC_V2_RECOVERY_METRICS_RECONCILED] "
            f"checkpoint_step={global_step} discarded_rows={len(discarded)} "
            f"archive={archive}",
            flush=True,
        )

    recovery_state_path = outdir / "recovery" / "training_state_latest.pt"

    def save_recovery_state(
        epoch: int,
        completed_batches_in_epoch: int,
        reason: str,
    ) -> None:
        if args.recovery_save_every_steps <= 0:
            return
        local_rng = capture_rng_state(device)
        if distributed:
            rng_states: list[object] = [None] * world
            dist.all_gather_object(rng_states, local_rng)
        else:
            rng_states = [local_rng]
        normalized_epoch, normalized_completed = normalize_resume_position(
            epoch, completed_batches_in_epoch, len(loader)
        )
        if rank == 0:
            core = train_model.module if distributed else train_model
            payload = {
                "checkpoint_format": DYNAMIC_V2_RECOVERY_FORMAT,
                "model": core.state_dict(),
                "optimizer": optimizer.state_dict(),
                "global_step": global_step,
                "epoch": normalized_epoch,
                "completed_batches_in_epoch": normalized_completed,
                "rng_states_by_rank": rng_states,
                "time_bucket_counts_rank0": time_bucket_counts.tolist(),
                "sample_coverage": coverage,
                "quarantined_sample_uids": sorted(quarantine_uids),
                "training_contract": training_contract,
                "initialization": initialization,
                "activation_cpu_offload": bool(args.activation_cpu_offload),
                "save_reason": reason,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            atomic_torch_save(payload, recovery_state_path)
            atomic_torch_save(payload, component_root / 'training_state_latest.pt')
            print(
                "[DYNAMIC_V2_RECOVERY_SAVED] "
                f"step={global_step} epoch={normalized_epoch} "
                f"completed_batches_in_epoch={normalized_completed} "
                f"path={recovery_state_path}",
                flush=True,
            )
        if distributed:
            dist.barrier()

    if rank == 0 and resume_state is None:
        (outdir / "run_config.json").write_text(json.dumps({
            "args": vars(args), "dynamic_config": asdict(cfg),
            "training_sample_indices": selected_indices,
            "parameter_budget": budget, "world_size": world,
            "optimizer_fresh": not args.init_adamw_from_checkpoint, "static_context": None,
            "initialization": initialization,
            "time_sampling_policy": args.time_sampling_policy,
            "protein_source_policy": args.protein_source_policy,
            "ligand_endpoint_target_policy": args.ligand_endpoint_target_policy,
            "protein_source_noise": PROTEIN_SOURCE_NOISE if args.protein_source_policy == "apo_near_v1" else None,
            "pocket_source": "target-derived training curriculum",
            "activation_cpu_offload": bool(args.activation_cpu_offload),
            "activation_cpu_offload_sample_uid_n": len(selective_offload_uids),
            **({"activation_edge_tile_sample_uid_n": len(tiled_uids)}
               if args.activation_edge_tile_ids_file else {}),
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if rank == 0 and resume_state is not None:
        reconcile_metrics_for_resume()
        with (outdir / "resume_events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "event": "world_size_transition_rng_reseeded" if world_transition else "exact_resume",
                **transition_details,
                "world_size": world,
                "grad_accum_steps": args.grad_accum_steps,
                "quarantined_sample_uids": sorted(quarantine_uids),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "resume_state": str(resume_state),
                "global_step": global_step,
                "epoch": start_epoch,
                "completed_batches_in_epoch": resume_completed_batches,
                "activation_cpu_offload": bool(args.activation_cpu_offload),
            }, sort_keys=True) + "\n")
    if rank == 0:
        print(
            "[DYNAMIC_V2_INITIALIZATION] "
            + json.dumps(initialization, sort_keys=True),
            flush=True,
        )
        if resume_state is not None:
            if world_transition:
                print("[DYNAMIC_V2_WORLD_TRANSITION_DETAILS] "
                      + json.dumps(transition_details, sort_keys=True), flush=True)
            print(
                ("[DYNAMIC_V2_WORLD_TRANSITION_RNG_RESEEDED] " if world_transition
                 else "[DYNAMIC_V2_EXACT_RESUME] ") +
                f"step={global_step} epoch={start_epoch} "
                f"completed_batches_in_epoch={resume_completed_batches} "
                f"activation_cpu_offload={int(bool(args.activation_cpu_offload))}",
                flush=True,
            )
        print(f"[DYNAMIC_V2_START] samples={len(dataset)} world={world} "
              f"grad_accum={args.grad_accum_steps} effective_batch={world * args.batch_size * args.grad_accum_steps} "
              f"budget={budget}", flush=True)

    if recovery_payload is not None:
        del recovery_payload
    if args.recovery_save_every_steps > 0 and resume_state is None:
        save_recovery_state(0, 0, "initial")

    finished = False
    resume_rng_pending = resume_rng_states is not None
    current_epoch = start_epoch
    completed_batches_in_epoch = resume_completed_batches
    current_sample_uids: list[str] = []
    # Sample-weighted window across all ranks/microbatches; no autograd history.
    window_keys = ("loss", "lig_translation", "lig_rotation", "lig_torsion",
                   "prot_frame_translation", "prot_frame_rotation", "prot_chi")
    window_sums = torch.zeros(len(window_keys) + 1, device=device, dtype=torch.float64)
    window_started = time.perf_counter()
    window_start_step = global_step
    try:
        for epoch in range(start_epoch, args.epochs):
            if args.max_steps > 0 and global_step >= args.max_steps:
                break
            current_epoch = epoch
            if sampler is not None:
                sampler.set_epoch(epoch)
            if loader_generator is not None:
                loader_generator.manual_seed(args.seed + 100_000 + rank + epoch * world)
            iterator = iter(loader)
            skipped = resume_completed_batches if epoch == start_epoch else 0
            for _ in range(skipped):
                try:
                    next(iterator)
                except StopIteration as exc:
                    raise RuntimeError("DYNAMIC_V2_RECOVERY_SKIP_EXCEEDS_LOADER") from exc
            completed_batches_in_epoch = skipped
            if resume_rng_pending:
                restore_rng_state(resume_rng_states[rank], device)
                resume_rng_pending = False
            if world_transition:
                import numpy as np
                transition_seed = args.seed + global_step * 1009 + rank
                random.seed(transition_seed)
                np.random.seed(transition_seed % (2 ** 32))
                torch.manual_seed(transition_seed)
                world_transition = False
            epoch_start_step = global_step
            batches = (quarantine_batches(iterator, skipped, args.grad_accum_steps,
                                          quarantine_uids, rank, world)
                       if args.batch_size == 1 else
                       ((i, p, None, [], []) for i, p in enumerate(iterator, start=skipped)))
            for batch_index, packed, sample_weight, active_uids, excluded_uids in batches:
                if stop_deadline is not None and time.time() >= stop_deadline:
                    if rank == 0:
                        (outdir / 'graceful_stop.request').write_text('scheduled_deadline\n', encoding='utf-8')
                group_start = batch_index // args.grad_accum_steps * args.grad_accum_steps
                group_size = min(args.grad_accum_steps, len(loader) - group_start)
                update_boundary = batch_index + 1 == group_start + group_size
                if packed is None:
                    current_sample_uids = []
                    completed_batches_in_epoch = batch_index + 1
                    coverage["quarantined_sample_exposures"] += len(excluded_uids)
                    if rank == 0:
                        print(f"[DYNAMIC_V2_QUARANTINE_GROUP_SKIPPED] epoch={epoch} position={completed_batches_in_epoch}", flush=True)
                    local_stop = stop_requested or (outdir / "graceful_stop.request").exists() or (stop_deadline is not None and time.time() >= stop_deadline)
                    if distributed:
                        flag = torch.tensor(int(local_stop), device=device)
                        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                        local_stop = bool(flag.item())
                    if local_stop:
                        save_recovery_state(epoch, completed_batches_in_epoch, "graceful_interrupt")
                        publish_component(save_checkpoint(f"denoiser__interrupt__step{global_step}.pt", "graceful_interrupt"))
                        return 0
                    continue
                current_sample_uids = [str(value) for value in packed.inputs["sample_uid"]]
                edge_tile_active = bool(set(current_sample_uids) & tiled_uids)
                selective_cpu_offload = any(
                    value in selective_offload_uids for value in current_sample_uids
                )
                activation_cpu_offload_active = bool(
                    args.activation_cpu_offload or selective_cpu_offload or edge_tile_active
                )
                if args.activation_edge_tile_ids_file and sample_weight == 0:
                    # A zero-weight DDP placeholder is not a real exposure of this UID.
                    current_sample_uids = []
                measure_step = rank == 0 and update_boundary and (global_step + 1) % 10 == 0
                if measure_step and device.type == "cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                step_started = time.perf_counter()
                inputs = _move(packed.inputs, device)
                if packed.targets is None: raise RuntimeError("DYNAMIC_V2_TRAIN_TARGETS_MISSING")
                targets = _move(packed.targets, device)
                pocket = build_true_pocket_training_mask(inputs, targets)
                state, teacher = build_fm_training_state(
                    inputs, targets, pocket,
                    time_sampling_policy=args.time_sampling_policy,
                    protein_source_policy=args.protein_source_policy,
                    ligand_endpoint_target_policy=args.ligand_endpoint_target_policy,
                )
                if rank == 0 and sample_weight != 0:
                    time_bucket_counts += torch.stack((
                        (state.t == 0).sum(),
                        ((state.t > 0) & (state.t <= .05)).sum(),
                        (state.t > .05).sum(),
                    ))
                if batch_index == group_start:
                    optimizer.zero_grad(set_to_none=True)
                core_model = train_model.module if distributed else train_model
                head_before = ({
                    name: parameter.detach().clone()
                    for name, parameter in core_model.named_parameters()
                    if name.startswith(head_prefixes)
                } if measure_step else {})
                offload_context = (
                    torch.autograd.graph.save_on_cpu(pin_memory=True)
                    if activation_cpu_offload_active and device.type == "cuda"
                    else nullcontext()
                )
                sync_context = train_model.no_sync() if distributed and not update_boundary else nullcontext()
                with sync_context:
                    if args.activation_edge_tile_ids_file:
                        core_model.backbone.tile_edge_activation = edge_tile_active
                    try:
                        with offload_context:
                            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                                enabled=device.type == "cuda"):
                                pred = train_model(inputs, state, pocket)
                                loss, terms = dynamic_v2_flow_loss(
                                    pred, teacher, targets, loss_cfg, inputs=inputs, state=state
                                )
                        (loss * (1 / group_size if sample_weight is None else sample_weight)).backward()
                    finally:
                        if args.activation_edge_tile_ids_file:
                            core_model.backbone.tile_edge_activation = False
                if sample_weight != 0:
                    batch_n = state.t.numel()
                    window_sums[:-1] += torch.stack(
                        [loss.detach()] + [terms[k].detach() for k in window_keys[1:]]
                    ).to(torch.float64) * batch_n
                    window_sums[-1] += batch_n
                if not update_boundary:
                    del pred, loss, terms, teacher, state, inputs, targets
                    current_sample_uids = []
                    continue
                head_grad_norm = {}
                if measure_step:
                    for prefix in head_prefixes:
                        squared = sum(
                            float(parameter.grad.detach().float().square().sum())
                            for name, parameter in core_model.named_parameters()
                            if name.startswith(prefix + ".") and parameter.grad is not None
                        )
                        head_grad_norm[prefix] = squared ** .5
                current_sample_uids = []  # Optimizer/reduction OOM is not a sample admission failure.
                grad_norm = torch.nn.utils.clip_grad_norm_(train_model.parameters(), args.grad_clip,
                                                          error_if_nonfinite=True)
                optimizer.step()
                head_update_norm = {}
                if measure_step:
                    for prefix in head_prefixes:
                        squared = sum(
                            float((parameter.detach() - head_before[name]).float().square().sum())
                            for name, parameter in core_model.named_parameters()
                            if name.startswith(prefix + ".")
                        )
                        head_update_norm[prefix] = squared ** .5
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                completed_batches_in_epoch = batch_index + 1
                if args.batch_size == 1:
                    coverage["trained_sample_exposures"] += len(active_uids)
                    coverage["quarantined_sample_exposures"] += len(excluded_uids)
                if rank == 0 and excluded_uids:
                    print(f"[DYNAMIC_V2_QUARANTINE_UPDATE] step={global_step} active={len(active_uids)} skipped={excluded_uids}", flush=True)
                if global_step % 10 == 0:
                    if distributed:
                        dist.all_reduce(window_sums, op=dist.ReduceOp.SUM)
                    window_values = window_sums.cpu().tolist()
                    window_n = int(window_values[-1])
                    window_report = {
                        "scope": "all_ranks_all_active_microbatches_since_last_report",
                        "start_step": window_start_step, "sample_exposures": window_n,
                        "elapsed_sec": time.perf_counter() - window_started,
                        "means": {k: v / window_n if window_n else None
                                  for k, v in zip(window_keys, window_values[:-1])},
                    }
                    window_sums.zero_()
                    window_started = time.perf_counter()
                    window_start_step = global_step
                if rank == 0 and global_step % 10 == 0:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    velocity_diagnostics = {
                        "lig_translation": velocity_amplitude_alignment(
                            pred.lig_translation_velocity, teacher.lig_translation_velocity,
                            torch.ones(state.t.numel(), dtype=torch.bool, device=device)),
                        "lig_rotation": velocity_amplitude_alignment(
                            pred.lig_rotation_velocity, teacher.lig_rotation_velocity,
                            teacher.lig_rotation_mask),
                        "lig_torsion": velocity_amplitude_alignment(
                            pred.lig_torsion_velocity, teacher.lig_torsion_velocity,
                            teacher.lig_torsion_mask),
                        "prot_frame_translation": velocity_amplitude_alignment(
                            pred.prot_frame_translation_velocity,
                            teacher.prot_frame_translation_velocity,
                            teacher.prot_frame_mask & (targets["target_res_frame_loss_weight"] > 0)),
                        "prot_frame_rotation": velocity_amplitude_alignment(
                            pred.prot_frame_rotation_velocity,
                            teacher.prot_frame_rotation_velocity,
                            teacher.prot_frame_mask & (targets["target_res_frame_loss_weight"] > 0)),
                        "prot_chi": velocity_amplitude_alignment(
                            pred.prot_chi_velocity, teacher.prot_chi_velocity,
                            teacher.prot_chi_mask & (targets["target_chi_loss_weight"] > 0)),
                    }
                    selected_mask = teacher.lig_endpoint_optimized_selected_mask
                    measured_rmsd = teacher.lig_endpoint_measured_rmsd_a
                    optimized_rmsd = teacher.lig_endpoint_optimized_rmsd_a
                    chosen_rmsd = teacher.lig_endpoint_chosen_rmsd_a
                    if any(value is None for value in (
                        selected_mask, measured_rmsd, optimized_rmsd, chosen_rmsd,
                    )):
                        raise RuntimeError("DYNAMIC_V2_LIGAND_ENDPOINT_DIAGNOSTICS_MISSING")
                    optimized_finite = torch.isfinite(optimized_rmsd)
                    endpoint_diagnostics = {
                        "policy": args.ligand_endpoint_target_policy,
                        "scope": "rank0_current_local_batch_every_10_updates",
                        "sample_n": int(selected_mask.numel()),
                        "optimized_selected_n": int(selected_mask.sum()),
                        "measured_selected_n": int((~selected_mask).sum()),
                        "measured_rmsd_mean_a": float(measured_rmsd.mean()),
                        "chosen_rmsd_mean_a": float(chosen_rmsd.mean()),
                        "optimized_rmsd_mean_a": (
                            float(optimized_rmsd[optimized_finite].mean())
                            if bool(optimized_finite.any()) else None
                        ),
                    }
                    row = {"epoch": epoch, "step": global_step, "loss": float(loss.detach()),
                           "training_window": window_report,
                           "grad_accum_steps": args.grad_accum_steps,
                           "loss_scope": "rank0_last_microbatch",
                           "last_microbatch_is_zero_weight_placeholder": sample_weight == 0,
                           "active_global_sample_n": len(active_uids) if args.batch_size == 1 else None,
                           "sample_coverage": dict(coverage),
                           "grad_norm": float(grad_norm),
                           "head_grad_norm": head_grad_norm,
                           "head_update_norm": head_update_norm,
                           "time_bucket_counts_rank0_cumulative": {
                               key: int(value) for key, value in zip(
                                   ("exact_zero", "positive_le_0p05", "above_0p05"),
                                   time_bucket_counts.tolist(),
                               )
                           },
                           "velocity_amplitude_alignment": velocity_diagnostics if sample_weight != 0 else None,
                           "ligand_endpoint_target": endpoint_diagnostics if sample_weight != 0 else None,
                           "state_covalent_geometry": inter_residue_covalent_metrics(
                               state, inputs
                           ),
                           "step_elapsed_sec": time.perf_counter() - step_started,
                           "node_n": pred.diagnostics.get("node_n") if pred.diagnostics else None,
                           "edge_n": pred.diagnostics.get("edge_n") if pred.diagnostics else None,
                           "cuda_peak_allocated_bytes": (
                               int(torch.cuda.max_memory_allocated(device))
                               if device.type == "cuda" else None
                           ),
                           "activation_cpu_offload_active": activation_cpu_offload_active,
                           **({"activation_edge_tile_active": edge_tile_active}
                              if args.activation_edge_tile_ids_file else {}),
                           **{k: float(v.detach()) for k, v in terms.items()}}
                    with (outdir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(row, sort_keys=True) + "\n")
                    means = window_report["means"]
                    parts = " ".join(f"{k}={means[k]:.4f}" for k in window_keys)
                    print(f"[DYNAMIC_V2] epoch={epoch + 1}/{args.epochs} "
                          f"batch={completed_batches_in_epoch}/{len(loader)} step={global_step} "
                          f"window_samples={window_n} {parts} grad={row['grad_norm']:.3f} "
                          f"window_sec={window_report['elapsed_sec']:.1f}", flush=True)
                    print("[DYNAMIC_V2_ALIGNMENT_LOCAL] " + " ".join(
                        f"{k}:n={v['valid_n']},cos={v['cosine']},sign={v['scalar_sign_agreement']}"
                        for k, v in velocity_diagnostics.items()
                    ) + " scope=rank0_last_microbatch", flush=True)
                if args.save_every_steps > 0 and global_step % args.save_every_steps == 0:
                    save_checkpoint(f"denoiser__periodic__step{global_step}.pt", "periodic")
                if (
                    args.recovery_save_every_steps > 0
                    and global_step % args.recovery_save_every_steps == 0
                ):
                    save_recovery_state(
                        epoch, completed_batches_in_epoch, "periodic_exact_resume"
                    )
                local_stop = stop_requested or (outdir / "graceful_stop.request").exists() or (stop_deadline is not None and time.time() >= stop_deadline)
                if distributed:
                    flag = torch.tensor(int(local_stop), device=device)
                    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                    local_stop = bool(flag.item())
                if local_stop:
                    save_recovery_state(
                        epoch, completed_batches_in_epoch, "graceful_interrupt"
                    )
                    saved = save_checkpoint(f"denoiser__interrupt__step{global_step}.pt", "graceful_interrupt")
                    if rank == 0 and saved is not None:
                        final = publish_component(saved)
                        print(f"[DYNAMIC_V2_STOPPED] {final}", flush=True)
                    return 0
                if args.max_steps > 0 and global_step >= args.max_steps:
                    save_recovery_state(epoch, completed_batches_in_epoch, "budget_complete")
                    finished = True; break
            if finished: break
            if global_step == epoch_start_step and skipped == 0:
                save_recovery_state(epoch + 1, 0, "no_active_samples")
                raise RuntimeError("DYNAMIC_V2_NO_TRAINABLE_SAMPLES_REMAIN")
            if args.recovery_save_every_steps > 0:
                save_recovery_state(epoch + 1, 0, "epoch_complete")
            resume_completed_batches = 0
        finished = True
    except BaseException as exc:
        if isinstance(exc, torch.OutOfMemoryError) or is_cuda_oom_message(exc):
            print(
                "[DYNAMIC_V2_OOM] "
                f"rank={rank} step={global_step} epoch={current_epoch} "
                f"completed_batches_in_epoch={completed_batches_in_epoch} "
                f"activation_cpu_offload={int(bool(args.activation_cpu_offload))} "
                f"sample_memory_route={getattr(exc, 'dynamic_v2_sample_memory_route', 'unverified')} "
                f"sample_uids={json.dumps(current_sample_uids, separators=(',', ':'))}",
                file=sys.stderr,
                flush=True,
            )
        if not distributed:
            publish_component(save_checkpoint(
                f"denoiser__emergency__step{global_step}.pt", "exception"
            ))
        raise
    finally:
        if distributed: dist.destroy_process_group()
    if rank == 0 and finished:
        print("[DYNAMIC_V2_COVERAGE] " + json.dumps(coverage, sort_keys=True), flush=True)
        saved = save_checkpoint(f"denoiser__final__step{global_step}.pt", "training_complete")
        final = publish_component(saved)
        print(f"[DYNAMIC_V2_DONE] {final}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
