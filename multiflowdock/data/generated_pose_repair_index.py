"""Shared generated-pose repair index utilities.

This module centralizes the filtering and priority logic for generated-pose
repair candidates.  It is intentionally used by both the inference script
(`artifact-profile=train/full`) and the legacy offline builder so the two
paths cannot drift apart.

Responsibilities
----------------
* classify whether a generated candidate is suitable for repair training;
* assign a stable repair_candidate_type and repair_filter_reason;
* compute repair_priority, where smaller values are sampled first;
* normalize a row with train-ready metadata fields.

Non-responsibilities
--------------------
* reading SDF coordinates;
* validating atom order against cache graphs;
* constructing generated repair targets or losses.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Tuple


@dataclass(frozen=True)
class GeneratedRepairFilterConfig:
    filter_near_pocket: bool = True
    min_pocket_center: float = 0.8
    max_pocket_center: float = 6.0
    min_true_rmsd: float = 2.0
    max_internal_conf_rmsd: float = 3.5
    max_bond_len_mae: float = 0.08
    max_severe_clash_pairs: float = 20.0
    min_torsion_mae: float = 45.0
    min_rotation_angle: float = 45.0
    require_rot_or_torsion_bad: bool = True


def safe_float(x: Any, default: float = math.nan) -> float:
    try:
        if x is None or x == "":
            return default
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def safe_int(x: Any, default: int = 0) -> int:
    try:
        if x is None or x == "":
            return default
        return int(float(x))
    except Exception:
        return default


def _get_arg(args: Any, names: tuple[str, ...], default: Any) -> Any:
    for n in names:
        if hasattr(args, n):
            return getattr(args, n)
    return default


def config_from_args(args: Any) -> GeneratedRepairFilterConfig:
    """Build a filter config from either inference args or offline-builder args."""
    return GeneratedRepairFilterConfig(
        filter_near_pocket=bool(int(_get_arg(args, ("generated_repair_filter_near_pocket", "filter_near_pocket"), 1))),
        min_pocket_center=float(_get_arg(args, ("generated_repair_min_pocket_center", "min_pocket_center"), 0.8)),
        max_pocket_center=float(_get_arg(args, ("generated_repair_max_pocket_center", "max_pocket_center"), 6.0)),
        min_true_rmsd=float(_get_arg(args, ("generated_repair_min_true_rmsd", "min_true_rmsd"), 2.0)),
        max_internal_conf_rmsd=float(_get_arg(args, ("generated_repair_max_internal_conf_rmsd", "max_internal_conf_rmsd"), 3.5)),
        max_bond_len_mae=float(_get_arg(args, ("generated_repair_max_bond_len_mae", "max_bond_len_mae"), 0.08)),
        max_severe_clash_pairs=float(_get_arg(args, ("generated_repair_max_severe_clash_pairs", "max_severe_clash_pairs"), 20.0)),
        min_torsion_mae=float(_get_arg(args, ("generated_repair_min_torsion_mae", "min_torsion_mae"), 45.0)),
        min_rotation_angle=float(_get_arg(args, ("generated_repair_min_rotation_angle", "min_rotation_angle"), 45.0)),
        require_rot_or_torsion_bad=bool(int(_get_arg(args, ("generated_repair_require_rot_or_torsion_bad", "require_rot_or_torsion_bad"), 1))),
    )


def classify_generated_repair_candidate(row: Dict[str, Any], cfg: GeneratedRepairFilterConfig) -> Tuple[bool, str, str]:
    """Return (keep, candidate_type, reason).

    The filter is conservative on purpose: keep near-pocket poses that are bad
    in torsion and/or rigid orientation, but not so broken that the model's
    translation/rotation/torsion degrees of freedom are unlikely to repair them.
    """
    if not bool(cfg.filter_near_pocket):
        return True, "unfiltered_generated_pose", "keep_unfiltered"

    true_rmsd = safe_float(row.get("true_rmsd"))
    pocket = safe_float(row.get("pocket_center_dist"))
    internal = safe_float(row.get("internal_conf_rmsd"))
    bond_mae = safe_float(row.get("bond_len_mae"))
    severe = safe_float(row.get("severe_clash_pairs"))
    torsion = safe_float(row.get("torsion_mae_deg"))
    rot = safe_float(row.get("rotation_angle_deg"))

    if not math.isfinite(true_rmsd):
        return False, "", "no_true_rmsd"
    if true_rmsd <= float(cfg.min_true_rmsd):
        return False, "already_good", "already_good_true_rmsd"
    if not math.isfinite(pocket):
        return False, "", "no_pocket_center_dist"
    if pocket < float(cfg.min_pocket_center):
        return False, "too_close_or_duplicate_pose", "too_close_or_duplicate_pose"
    if pocket > float(cfg.max_pocket_center):
        return False, "pocket_miss", "pocket_miss"
    if math.isfinite(internal) and internal > float(cfg.max_internal_conf_rmsd):
        return False, "unreachable_geometry", "internal_conf_unreachable"
    if math.isfinite(bond_mae) and bond_mae > float(cfg.max_bond_len_mae):
        return False, "unreachable_geometry", "bad_bond_geometry"
    if math.isfinite(severe) and severe > float(cfg.max_severe_clash_pairs):
        return False, "unreachable_geometry", "severe_clash_too_high"

    tor_bad = math.isfinite(torsion) and torsion >= float(cfg.min_torsion_mae)
    rot_bad = math.isfinite(rot) and rot >= float(cfg.min_rotation_angle)
    if bool(cfg.require_rot_or_torsion_bad) and not (tor_bad or rot_bad):
        return False, "", "not_rot_or_torsion_bad"
    if tor_bad and rot_bad:
        return True, "near_pocket_torsion_and_rotation_bad", "ok"
    if tor_bad:
        return True, "near_pocket_torsion_bad", "ok"
    if rot_bad:
        return True, "near_pocket_rotation_bad", "ok"
    return True, "near_pocket_bad_pose", "ok"


def compute_repair_priority(row: Dict[str, Any], candidate_type: str = "") -> float:
    """Compute a stable priority for limiting candidates per complex.

    Lower is better.  This is not an inference ranking score and must never be
    reported as model confidence.  It is only a deterministic sampling priority
    for training-bank construction.
    """
    true_rmsd = safe_float(row.get("true_rmsd"), 99.0)
    pocket = safe_float(row.get("pocket_center_dist"), 99.0)
    internal = safe_float(row.get("internal_conf_rmsd"), 0.0)
    bond = safe_float(row.get("bond_len_mae"), 0.0)
    severe = safe_float(row.get("severe_clash_pairs"), 0.0)
    torsion = safe_float(row.get("torsion_mae_deg"), 0.0)
    rot = safe_float(row.get("rotation_angle_deg"), 0.0)
    rank = safe_float(row.get("rank", row.get("upperbound_index", math.nan)), math.nan)
    stage = str(row.get("stage", "") or "").lower()

    # Prefer the exact failure modes we want to repair.
    type_bonus = {
        "near_pocket_torsion_and_rotation_bad": 0.00,
        "near_pocket_torsion_bad": 0.15,
        "near_pocket_rotation_bad": 0.20,
        "near_pocket_bad_pose": 0.35,
        "unfiltered_generated_pose": 0.50,
    }.get(str(candidate_type or row.get("repair_candidate_type", "")), 0.40)

    # Prefer refine final poses slightly because current failure is near-pocket
    # refine repair; still keep search poses when they satisfy filters.
    stage_bonus = 0.00 if stage == "refine" else 0.10 if stage in {"search", "one_stage", "onestage"} else 0.15

    # We want bad-but-repairable poses.  Use lower RMSD/pocket/internal as quality,
    # but reward having a meaningful torsion/rotation error.
    badness_reward = min(max(torsion, 0.0), 120.0) * 0.002 + min(max(rot, 0.0), 180.0) * 0.001
    rank_term = 0.0 if not math.isfinite(rank) else min(max(rank, 0.0), 1000.0) * 0.001
    score = (
        type_bonus
        + stage_bonus
        + 0.55 * true_rmsd
        + 0.25 * pocket
        + 0.20 * max(internal, 0.0)
        + 8.0 * max(bond, 0.0)
        + 0.03 * max(severe, 0.0)
        + rank_term
        - badness_reward
    )
    return float(score if math.isfinite(score) else 1e9)


def annotate_generated_repair_row(row: Dict[str, Any], cfg: GeneratedRepairFilterConfig) -> Dict[str, Any]:
    """Return a copy of row annotated with repair filter and priority fields."""
    out = dict(row)
    keep, typ, reason = classify_generated_repair_candidate(out, cfg)
    out["repair_candidate"] = int(bool(keep))
    out["repair_candidate_type"] = str(typ)
    out["repair_filter_reason"] = str(reason)
    out["repair_priority"] = compute_repair_priority(out, typ) if keep else 1e9
    return out
