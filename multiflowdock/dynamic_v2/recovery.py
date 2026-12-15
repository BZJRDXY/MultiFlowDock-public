from __future__ import annotations

import random
from itertools import islice
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch


DYNAMIC_V2_RECOVERY_FORMAT = "multiflowdock-dynamic-v2-exact-resume-v1"


def quarantine_batches(iterator, start, accumulation, quarantined, rank=0, world=1):
    """Keep sampler slots; dummy forwards have zero weight, never drop healthy peers.

    Only batch-size one is supported. Gather CPU UID metadata, and broadcast a
    healthy CPU batch only for groups containing excluded slots. DDP averages
    by world, so each real sample is weighted world / active_group_sample_n.
    """
    import torch.distributed as dist
    index = start
    while True:
        group = list(islice(iterator, accumulation))
        if not group:
            return
        local = []
        for packed in group:
            uids = packed.inputs["sample_uid"]
            if len(uids) != 1:
                raise ValueError("QUARANTINE_REQUIRES_BATCH_SIZE_ONE")
            local.append(str(uids[0]))
        if not quarantined:
            # No communication or CPU batch broadcast on the normal fast path.
            for i, packed in enumerate(group):
                yield index + i, packed, 1 / len(group), local * world, []
            index += len(group)
            continue
        rows = [local]
        if world > 1:
            rows = [None] * world
            dist.all_gather_object(rows, local)
        active = [uid for row in rows for uid in row if uid not in quarantined]
        excluded = [uid for row in rows for uid in row if uid in quarantined]
        if not active:
            yield index + len(group) - 1, None, 0.0, active, excluded
        else:
            fallback = None
            if excluded:
                source_rank, source_micro = next(
                    (r, i) for r, row in enumerate(rows) for i, uid in enumerate(row)
                    if uid not in quarantined
                )
                payload = [group[source_micro] if rank == source_rank else None]
                if world > 1:
                    dist.broadcast_object_list(payload, src=source_rank)
                fallback = payload[0]
            for i, packed in enumerate(group):
                allowed = local[i] not in quarantined
                yield index + i, packed if allowed else fallback, (
                    world / len(active) if allowed else 0.0
                ), active, excluded
        index += len(group)


def capture_rng_state(device: torch.device) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if device.type == "cuda":
        state["torch_cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng_state(state: Mapping[str, Any], device: torch.device) -> None:
    required = {"python", "numpy", "torch_cpu"}
    missing = sorted(required.difference(state))
    if device.type == "cuda" and "torch_cuda" not in state:
        missing.append("torch_cuda")
    if missing:
        raise ValueError(f"DYNAMIC_V2_RECOVERY_RNG_MISSING:{missing}")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["torch_cuda"], device=device)


def normalize_resume_position(
    epoch: int,
    completed_batches_in_epoch: int,
    batches_per_epoch: int,
) -> tuple[int, int]:
    epoch = int(epoch)
    completed = int(completed_batches_in_epoch)
    batches = int(batches_per_epoch)
    if epoch < 0 or completed < 0 or batches < 1:
        raise ValueError("DYNAMIC_V2_RECOVERY_POSITION_INVALID")
    if completed > batches:
        raise ValueError(
            "DYNAMIC_V2_RECOVERY_POSITION_EXCEEDS_EPOCH:"
            f"completed={completed}:batches={batches}"
        )
    if completed == batches:
        return epoch + 1, 0
    return epoch, completed


def validate_recovery_payload(
    payload: Mapping[str, Any],
    expected_contract: Mapping[str, Any],
    world_size: int,
    allow_world_size_transition: bool = False,
    allow_global_batch_change: bool = False,
) -> None:
    if payload.get("checkpoint_format") != DYNAMIC_V2_RECOVERY_FORMAT:
        raise ValueError("DYNAMIC_V2_RECOVERY_FORMAT_INVALID")
    actual_contract = payload.get("training_contract")
    if not isinstance(actual_contract, Mapping):
        raise ValueError("DYNAMIC_V2_RECOVERY_CONTRACT_MISSING")
    actual_contract = dict(actual_contract)
    expected_contract = dict(expected_contract)
    actual_contract.setdefault("grad_accum_steps", 1)
    expected_contract.setdefault("grad_accum_steps", 1)
    saved_config = actual_contract.get("dynamic_config")
    current_config = expected_contract.get("dynamic_config")
    if isinstance(saved_config, Mapping) and isinstance(current_config, Mapping):
        saved_config = dict(saved_config)
        if (saved_config.get("use_static_context") is False
                and current_config.get("use_static_context") is False):
            # Older Dynamic-only runs predate these optional Static adapter dims.
            for key in ("static_token_dim", "static_pair_dim"):
                if key not in saved_config and key in current_config and current_config[key] is None:
                    saved_config[key] = None
        actual_contract["dynamic_config"] = saved_config
    transition = actual_contract.get("world_size") != world_size
    ignored = set()
    # The trainer uses constant-LR AdamW: extending the loop horizon does not
    # change previous updates. Keep reductions and all semantic changes strict.
    if (isinstance(actual_contract.get("epochs"), int)
            and isinstance(expected_contract.get("epochs"), int)
            and expected_contract["epochs"] > actual_contract["epochs"]):
        ignored.add("epochs")
    if transition and allow_world_size_transition:
        convert_resume_batches(payload, expected_contract, allow_global_batch_change)
        ignored.update({"world_size", "grad_accum_steps"})
    mismatches = sorted(
        key
        for key in set(actual_contract) | set(expected_contract)
        if key not in ignored and actual_contract.get(key) != expected_contract.get(key)
    )
    if mismatches:
        detail = {
            key: {"saved": actual_contract.get(key), "current": expected_contract.get(key)}
            for key in mismatches
        }
        raise ValueError(f"DYNAMIC_V2_RECOVERY_CONTRACT_MISMATCH:{detail}")
    for key in ("model", "optimizer", "global_step", "epoch", "completed_batches_in_epoch"):
        if key not in payload:
            raise ValueError(f"DYNAMIC_V2_RECOVERY_FIELD_MISSING:{key}")
    rng_states = payload.get("rng_states_by_rank")
    rng_world = actual_contract.get("world_size", world_size) if transition and allow_world_size_transition else world_size
    if not isinstance(rng_states, list) or len(rng_states) != int(rng_world):
        raise ValueError(
            "DYNAMIC_V2_RECOVERY_WORLD_SIZE_MISMATCH:"
            f"saved={len(rng_states) if isinstance(rng_states, list) else None}:"
            f"current={world_size}"
        )


def convert_resume_batches(
    payload: Mapping[str, Any], current: Mapping[str, Any],
    allow_global_batch_change: bool = False,
) -> int:
    """Convert the sampler prefix; explicit batch changes may replay a small suffix.

    The default keeps the previous equal-batch/padding contract. With explicit
    permission, round down to the new optimizer boundary, never skip real rows.
    DistributedSampler may repeat its initial rows to pad the new world size.
    """
    saved = payload["training_contract"]
    old_world, new_world = int(saved["world_size"]), int(current["world_size"])
    batch = int(saved["batch_size_per_rank"])
    old_accum = int(saved.get("grad_accum_steps", 1))
    new_accum = int(current.get("grad_accum_steps", 1))
    effective = old_world * batch * old_accum
    completed = int(payload["completed_batches_in_epoch"])
    n = int(saved["dataset_sample_n"])
    if allow_global_batch_change:
        # This path is for the launcher's batch-one natural-length sampler.
        old_length = (n + old_world - 1) // old_world if old_world > 0 else 0
        if (min(old_world, new_world, old_accum, new_accum, n) < 1
                or batch != 1 or int(current["batch_size_per_rank"]) != 1
                or n != int(current["dataset_sample_n"])
                or completed < 0 or completed > old_length
                or (completed != old_length and completed % old_accum)):
            raise ValueError("DYNAMIC_V2_WORLD_TRANSITION_BATCH_OR_POSITION_INVALID")
        if completed == old_length:
            return (n + new_world - 1) // new_world
        return (completed * old_world // (new_world * new_accum)) * new_accum
    if (min(old_world, new_world, batch, old_accum, new_accum) < 1
            or batch != int(current["batch_size_per_rank"])
            or effective != new_world * batch * new_accum
            or ((n + old_world - 1) // old_world) * old_world
               != ((n + new_world - 1) // new_world) * new_world
            or completed < 0 or completed % old_accum
            or completed * old_world * batch > n):
        raise ValueError("DYNAMIC_V2_WORLD_TRANSITION_BATCH_OR_POSITION_INVALID")
    return completed * old_world // new_world


def atomic_torch_save(payload: Mapping[str, Any], path: Path) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(dict(payload), temporary)
    temporary.replace(path)
