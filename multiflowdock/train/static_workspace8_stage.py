from __future__ import annotations

"""Deterministic V6C Workspace8 promotion state and optimizer policy."""

from dataclasses import dataclass, field
from typing import Any, Dict

import torch
import torch.distributed as dist

from multiflowdock.train.static_trunk_losses import derive_static_retrieval_rates


WORKSPACE8_STAGES = ("DISABLED", "A1", "A2", "FRONT", "B_PROBATION", "B")

# Phase-I Front Consolidation trains the apo/ligand encoders, Global/Route,
# Pairformer and Workspace8 head while leaving the Sparse Cross stack frozen.
# Static-only training has already removed every non-Static optimizer group;
# this deny-list is therefore both minimal and fail-closed for the one module
# family that Phase I must not update.
FRONT_CONSOLIDATION_FROZEN_GROUPS = frozenset({"static_trunk_reused_sparse"})


@dataclass
class StaticWorkspace8StageState:
    stage: str = "DISABLED"
    stage_start_optimizer_step: int = 0
    readiness_consecutive_pass_n: int = 0
    readiness_window_n: int = 0
    takeover_done: bool = False
    threshold_logit: float = 0.0
    last_readiness_optimizer_step: int = 0
    pf_distance_baseline: float | None = None
    emergency_counter: int = 0
    window_raw: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.stage = str(self.stage).strip().upper()
        if self.stage not in WORKSPACE8_STAGES:
            raise ValueError(f"Invalid Workspace8 stage: {self.stage!r}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contract": "coflowdock-static-workspace8-stage-v1",
            "stage": self.stage,
            "stage_start_optimizer_step": int(self.stage_start_optimizer_step),
            "readiness_consecutive_pass_n": int(self.readiness_consecutive_pass_n),
            "readiness_window_n": int(self.readiness_window_n),
            "takeover_done": bool(self.takeover_done),
            "threshold_logit": float(self.threshold_logit),
            "last_readiness_optimizer_step": int(self.last_readiness_optimizer_step),
            "pf_distance_baseline": self.pf_distance_baseline,
            "emergency_counter": int(self.emergency_counter),
            "window_raw": {str(k): float(v) for k, v in self.window_raw.items()},
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any] | None, *, cfg: Any) -> "StaticWorkspace8StageState":
        payload = payload if isinstance(payload, dict) else {}
        return cls(
            stage=str(payload.get("stage", getattr(cfg, "static_workspace8_stage", "DISABLED"))),
            stage_start_optimizer_step=int(payload.get("stage_start_optimizer_step", getattr(cfg, "static_workspace8_stage_start_optimizer_step", 0))),
            readiness_consecutive_pass_n=int(payload.get("readiness_consecutive_pass_n", getattr(cfg, "static_workspace8_readiness_consecutive_pass_n", 0))),
            readiness_window_n=int(payload.get("readiness_window_n", getattr(cfg, "static_workspace8_readiness_window_n", 0))),
            takeover_done=bool(payload.get("takeover_done", getattr(cfg, "static_workspace8_takeover_done", False))),
            threshold_logit=float(payload.get("threshold_logit", getattr(cfg, "static_workspace8_threshold_logit", 0.0))),
            last_readiness_optimizer_step=int(payload.get("last_readiness_optimizer_step", 0)),
            pf_distance_baseline=(None if payload.get("pf_distance_baseline") is None else float(payload["pf_distance_baseline"])),
            emergency_counter=int(payload.get("emergency_counter", 0)),
            window_raw={str(k): float(v) for k, v in dict(payload.get("window_raw", {})).items()},
        )

    def bind_cfg(self, cfg: Any) -> None:
        cfg.static_workspace8_stage = self.stage
        cfg.static_workspace8_stage_start_optimizer_step = int(self.stage_start_optimizer_step)
        cfg.static_workspace8_readiness_consecutive_pass_n = int(self.readiness_consecutive_pass_n)
        cfg.static_workspace8_readiness_window_n = int(self.readiness_window_n)
        cfg.static_workspace8_takeover_done = bool(self.takeover_done)
        cfg.static_workspace8_threshold_logit = float(self.threshold_logit)


def configure_workspace8_optimizer_stage(
    optimizer: torch.optim.Optimizer,
    state: StaticWorkspace8StageState,
) -> Dict[str, float]:
    """Apply the checkpointed Workspace8/Front optimizer policy."""
    report: Dict[str, float] = {}
    for index, group in enumerate(optimizer.param_groups):
        name = str(group.get("group_name", index))
        target = float(group.get("target_lr", group.get("lr", 0.0)) or 0.0)
        if state.stage == "A1":
            lr = target if name == "static_workspace8_head" else 0.0
        elif state.stage == "FRONT":
            if name == "all":
                raise RuntimeError(
                    "FRONT consolidation requires explicit Static optimizer groups; "
                    "a single 'all' group cannot freeze Sparse Cross safely."
                )
            lr = 0.0 if name in FRONT_CONSOLIDATION_FROZEN_GROUPS else target
        else:
            lr = target
        group["lr"] = float(lr)
        report[name] = float(lr)
    if state.stage != "DISABLED" and "static_workspace8_head" not in report:
        raise RuntimeError("Workspace8 enabled but optimizer has no static_workspace8_head group.")
    if state.stage == "FRONT" and "static_trunk_reused_sparse" not in report:
        raise RuntimeError(
            "FRONT consolidation requires an explicit static_trunk_reused_sparse "
            "optimizer group so Sparse Cross cannot be updated accidentally."
        )
    return report


def _rate(metrics: Dict[str, float], key: str, default: float = float("nan")) -> float:
    value = metrics.get(key, default)
    try:
        return float(value)
    except Exception:
        return float(default)


def observe_workspace8_readiness(
    state: StaticWorkspace8StageState,
    *,
    stats: Dict[str, Any],
    optimizer_step: int,
    cfg: Any,
) -> Dict[str, Any] | None:
    """Consume already-DDP-summed raw stats and return an evaluation event."""
    if state.stage in {"DISABLED", "FRONT", "B"} or not bool(getattr(cfg, "static_workspace8_auto_transition", True)):
        return None
    for key, value in stats.items():
        if key.startswith("static_workspace8_") or key.startswith("static_pairformer_distance_"):
            try:
                state.window_raw[key] = state.window_raw.get(key, 0.0) + float(value)
            except Exception:
                pass
    every = max(1, int(getattr(cfg, "static_workspace8_readiness_every_updates", 200)))
    if int(optimizer_step) - int(state.last_readiness_optimizer_step) < every:
        return None
    valid_n = float(state.window_raw.get("static_workspace8_valid_complex_n", 0.0))
    min_valid = max(1, int(getattr(cfg, "static_workspace8_readiness_min_valid_complexes", 256)))
    if valid_n < min_valid:
        return None

    pooled = dict(state.window_raw)
    derive_static_retrieval_rates(pooled)
    state.window_raw.clear()
    state.last_readiness_optimizer_step = int(optimizer_step)
    state.readiness_window_n += 1
    stage_age = int(optimizer_step) - int(state.stage_start_optimizer_step)
    pf_mae = _rate(pooled, "static_pairformer_distance_expected_mae_pooled")
    if state.stage == "A2" and state.pf_distance_baseline is None and torch.isfinite(torch.tensor(pf_mae)):
        state.pf_distance_baseline = float(pf_mae)
    distance_ok = True
    if state.pf_distance_baseline is not None and torch.isfinite(torch.tensor(pf_mae)):
        max_deg = float(getattr(cfg, "static_workspace8_max_pf_distance_degradation", 0.10))
        distance_ok = pf_mae <= float(state.pf_distance_baseline) * (1.0 + max_deg)

    if state.stage == "A1":
        passed = all((
            _rate(pooled, "static_workspace8_logit_gap") >= float(getattr(cfg, "static_workspace8_a1_min_logit_gap", 0.5)),
            _rate(pooled, "static_workspace8_positive_logit_mean") > _rate(pooled, "static_workspace8_negative_logit_mean"),
            _rate(pooled, "static_workspace8_res_recall_u8") >= float(getattr(cfg, "static_workspace8_a1_min_res_recall", 0.80)),
            _rate(pooled, "static_workspace8_pair_recall_u8") >= float(getattr(cfg, "static_workspace8_a1_min_pair_recall", 0.70)),
            _rate(pooled, "static_workspace8_shadow_selected_pair_mean") >= float(getattr(cfg, "static_workspace8_a1_min_selected_pairs", 64.0)),
            _rate(pooled, "static_workspace8_shadow_emergency_frac") <= float(getattr(cfg, "static_workspace8_a1_max_emergency_frac", 0.01)),
            _rate(pooled, "static_workspace8_shadow_cap_hit_frac") <= float(getattr(cfg, "static_workspace8_a1_max_cap_hit_frac", 0.50)),
        ))
        minimum = int(getattr(cfg, "static_workspace8_a1_min_updates", 500))
        next_stage = "A2"
    elif state.stage == "A2":
        passed = all((
            _rate(pooled, "static_workspace8_res_recall_u8") >= float(getattr(cfg, "static_workspace8_a2_min_res_recall", 0.85)),
            _rate(pooled, "static_workspace8_res_ge8_false_frac") <= float(getattr(cfg, "static_workspace8_a2_max_res_false_frac", 0.30)),
            _rate(pooled, "static_workspace8_pair_ge8_false_frac") <= float(getattr(cfg, "static_workspace8_a2_max_pair_false_frac", 0.45)),
            _rate(pooled, "static_workspace8_res_7_8_recall") >= float(getattr(cfg, "static_workspace8_a2_min_7_8_recall", 0.65)),
            _rate(pooled, "static_workspace8_shadow_emergency_frac") <= float(getattr(cfg, "static_workspace8_a2_max_emergency_frac", 0.005)),
            _rate(pooled, "static_workspace8_shadow_cap_hit_frac") <= float(getattr(cfg, "static_workspace8_a2_max_cap_hit_frac", 0.50)),
            distance_ok,
        ))
        minimum = int(getattr(cfg, "static_workspace8_a2_min_updates", 1000))
        next_stage = "B_PROBATION"
    else:
        # Probation uses the same safety thresholds while exercising the real
        # variable-size selector. A failed completed probation is fail-closed.
        passed = all((
            _rate(pooled, "static_workspace8_res_recall_u8") >= float(getattr(cfg, "static_workspace8_a2_min_res_recall", 0.85)),
            _rate(pooled, "static_workspace8_res_ge8_false_frac") <= float(getattr(cfg, "static_workspace8_a2_max_res_false_frac", 0.30)),
            _rate(pooled, "static_workspace8_pair_ge8_false_frac") <= float(getattr(cfg, "static_workspace8_a2_max_pair_false_frac", 0.45)),
            _rate(pooled, "static_workspace8_forward_emergency_frac") <= float(getattr(cfg, "static_workspace8_a2_max_emergency_frac", 0.005)),
            _rate(pooled, "static_workspace8_forward_cap_hit_frac") <= float(getattr(cfg, "static_workspace8_a2_max_cap_hit_frac", 0.50)),
            distance_ok,
        ))
        minimum = int(getattr(cfg, "static_workspace8_probation_updates", 200))
        next_stage = "B"

    state.readiness_consecutive_pass_n = state.readiness_consecutive_pass_n + 1 if passed else 0
    required = (
        1
        if state.stage == "B_PROBATION"
        else int(getattr(cfg, "static_workspace8_readiness_consecutive", 3))
    )
    transitioned = bool(stage_age >= minimum and state.readiness_consecutive_pass_n >= required)
    previous = state.stage
    previous_state = state.to_dict()
    if transitioned:
        state.stage = next_stage
        state.stage_start_optimizer_step = int(optimizer_step)
        state.readiness_consecutive_pass_n = 0
        state.pf_distance_baseline = float(pf_mae) if torch.isfinite(torch.tensor(pf_mae)) else None
        if next_stage == "B":
            state.takeover_done = True
    fail_closed = bool(previous == "B_PROBATION" and stage_age >= minimum and not passed)
    state.emergency_counter += int(float(pooled.get("static_workspace8_forward_emergency_n", 0.0)))
    return {
        "evaluated": True,
        "passed": bool(passed),
        "transitioned": transitioned,
        "previous_stage": previous,
        "previous_state": previous_state,
        "stage": state.stage,
        "stage_age": stage_age,
        "optimizer_step": int(optimizer_step),
        "metrics": pooled,
        "fail_closed": fail_closed,
    }


def broadcast_workspace8_state(
    state: StaticWorkspace8StageState,
    *,
    device: torch.device,
    src: int = 0,
) -> StaticWorkspace8StageState:
    if not (dist.is_available() and dist.is_initialized()):
        return state
    objects = [state.to_dict() if int(dist.get_rank()) == int(src) else None]
    dist.broadcast_object_list(objects, src=src, device=device)
    return StaticWorkspace8StageState.from_dict(objects[0], cfg=type("Cfg", (), {})())


def broadcast_workspace8_event(
    event: Dict[str, Any] | None,
    *,
    device: torch.device,
    src: int = 0,
) -> Dict[str, Any] | None:
    if not (dist.is_available() and dist.is_initialized()):
        return event
    objects = [event if int(dist.get_rank()) == int(src) else None]
    dist.broadcast_object_list(objects, src=src, device=device)
    return objects[0] if isinstance(objects[0], dict) else None
