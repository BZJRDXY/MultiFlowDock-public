from __future__ import annotations

"""Retirement contract for the removed compatibility-named low-rank response.

This module is intentionally narrow. It does not define a replacement protein
motion method and it does not remap retired values onto active full-residue
translation/rotation fields.
"""

from dataclasses import dataclass, asdict
from typing import Any, Mapping

import torch


from multiflowdock.utils.retired_lowrank_contract import (
    NO_LOWRANK_RUNTIME_CONTRACT_ID,
    RETIRED_LOW_RANK_CONFIG_KEYS,
    RETIRED_LOW_RANK_WEIGHT_PREFIXES,
    find_retired_lowrank_config_keys,
    find_retired_lowrank_weight_keys,
    is_retired_lowrank_weight_key,
    normalize_state_dict_key,
)


@dataclass(frozen=True)
class RetiredLowRankStateAudit:
    status: str
    partial: bool
    exact_resume_allowed: bool
    optimizer_restored: bool
    scaler_restored: bool
    input_tensor_count: int
    current_tensor_count: int
    loaded_tensor_count: int
    retired_weight_keys: tuple[str, ...]
    missing_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]
    shape_skipped: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...]
    nontensor_keys: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_retired_lowrank_state_dict(
    model: torch.nn.Module,
    old_state_dict: Mapping[str, Any],
) -> tuple[dict[str, torch.Tensor], RetiredLowRankStateAudit]:
    """Validate and strip only the retired response-head tensors.

    The contract is deliberately stricter than ``strict=False`` loading:
    every active model tensor must exist with the exact current shape, and the
    only extra old tensors may use a retired prefix. Any unrelated missing,
    unexpected, non-tensor, or shape-mismatched entry rejects migration.
    """

    if not isinstance(old_state_dict, Mapping):
        raise RuntimeError("RETIRED_LOWRANK_MIGRATION_FAILED: checkpoint model state is not a mapping")

    current_state = model.state_dict()
    normalized_old: dict[str, Any] = {}
    duplicate_keys: list[str] = []
    for raw_key, value in old_state_dict.items():
        key = normalize_state_dict_key(raw_key)
        if key in normalized_old:
            duplicate_keys.append(key)
        normalized_old[key] = value
    if duplicate_keys:
        raise RuntimeError(
            "RETIRED_LOWRANK_MIGRATION_FAILED: duplicate normalized keys: "
            + ", ".join(sorted(set(duplicate_keys))[:20])
        )

    retired_keys = sorted(key for key in normalized_old if is_retired_lowrank_weight_key(key))
    active_old = {key: value for key, value in normalized_old.items() if key not in retired_keys}

    missing = sorted(key for key in current_state if key not in active_old)
    unexpected = sorted(key for key in active_old if key not in current_state)
    nontensor = sorted(key for key, value in active_old.items() if not torch.is_tensor(value))
    shape_skipped: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
    cleaned: dict[str, torch.Tensor] = {}
    for key, current_value in current_state.items():
        old_value = active_old.get(key)
        if not torch.is_tensor(old_value):
            continue
        old_shape = tuple(int(x) for x in old_value.shape)
        new_shape = tuple(int(x) for x in current_value.shape)
        if old_shape != new_shape:
            shape_skipped.append((key, old_shape, new_shape))
            continue
        cleaned[key] = old_value

    if missing or unexpected or nontensor or shape_skipped:
        raise RuntimeError(
            "RETIRED_LOWRANK_MIGRATION_FAILED: only retired low-rank prefixes may differ; "
            f"missing={missing[:20]} unexpected={unexpected[:20]} "
            f"shape_skipped={shape_skipped[:10]} nontensor={nontensor[:20]}"
        )
    if not retired_keys:
        raise RuntimeError(
            "RETIRED_LOWRANK_MIGRATION_FAILED: migration mode requested but no retired weight prefix was found"
        )

    audit = RetiredLowRankStateAudit(
        status="PARTIAL_WEIGHTS_MIGRATION",
        partial=True,
        exact_resume_allowed=False,
        optimizer_restored=False,
        scaler_restored=False,
        input_tensor_count=sum(1 for value in normalized_old.values() if torch.is_tensor(value)),
        current_tensor_count=len(current_state),
        loaded_tensor_count=len(cleaned),
        retired_weight_keys=tuple(retired_keys),
        missing_keys=tuple(missing),
        unexpected_keys=tuple(unexpected),
        shape_skipped=tuple(shape_skipped),
        nontensor_keys=tuple(nontensor),
    )
    return cleaned, audit


def load_retired_lowrank_weights(
    model: torch.nn.Module,
    old_state_dict: Mapping[str, Any],
) -> RetiredLowRankStateAudit:
    cleaned, audit = audit_retired_lowrank_state_dict(model, old_state_dict)
    incompat = model.load_state_dict(cleaned, strict=True)
    if incompat.missing_keys or incompat.unexpected_keys:
        raise RuntimeError(
            "RETIRED_LOWRANK_MIGRATION_FAILED: strict load produced incompatibilities: "
            f"missing={list(incompat.missing_keys)} unexpected={list(incompat.unexpected_keys)}"
        )
    return audit

