#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MultiFlowDock / CoFlowDock live training dashboard v2.

Purpose
-------
A stage-aware, log-first dashboard for the current MultiFlowDock training chain.
It is designed for the exact debugging mode used in the conversation:

  Stage 1: Global FM + Torsion Alive
      CoFlow online decoy OFF; monitor FM trans/rot/torsion and torsion weakness.
  Stage 1b: Torsion refine strengthening
      CoFlow OFF; higher local/refine torsion pressure.
  Stage 2/3: CoFlow protein / bridge / joint
      CoFlow ON; monitor current_geom torsion, chi, frame, anchor and gradients.

Compared with the older script, v2 adds:
  - stage-aware health rules, so CoFlow-off Stage 1 is not falsely warned;
  - robust parsing of train_rank0.log/run.log without requiring metrics.jsonl;
  - FM torsion alive diagnostics: target/pred/amp/sign/cos/rel/active fraction;
  - RDKit target-repair diagnostics: valid_frac, zero_bias, schema match, unmatched;
  - CoFlow current_geom diagnostics: target_current_geom, sidecar_geom_mae/sign;
  - protein chi/frame/flex/anchor dashboards;
  - epoch-summary parsing and run-stage inference;
  - CSV/JSON artifacts for post-hoc comparison between runs;
  - alert rules for torsion collapse, target death, skips, NaN, unexpected CoFlow.

Inputs
------
Pass one or more outdirs. Each outdir may contain any of:
  - train_rank0.log, run.log, train.log
  - metrics.jsonl, metrics_detail.jsonl

Outputs
-------
  dashboard_00_overview.png
  dashboard_01_fm_pose.png
  dashboard_02_torsion_alive.png
  dashboard_03_rdkit_targets.png
  dashboard_04_coflow.png
  dashboard_05_protein_flex.png
  dashboard_06_runtime_health.png
  dashboard_07_epoch_summary.png
  dashboard_08_full_dof.png
  dashboard_09_static_trunk.png
  metrics_timeseries.csv
  torsion_active_timeseries.csv
  rdkit_active_timeseries.csv
  coflow_active_timeseries.csv
  full_dof_timeseries.csv
  static_active_timeseries.csv
  epoch_summary.csv
  health.json
  summary.txt
  alerts.txt

Example
-------
python live_metrics_mega_dashboard_v2.py \
  --outdirs /path/to/outdir \
  --save-dir /path/to/outdir/dashboard_v2 \
  --stage stage1_fm \
  --once --headless
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

try:
    import matplotlib
    matplotlib.use(os.environ.get("MPLBACKEND", "Agg"), force=True)
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator
except Exception:  # pragma: no cover
    matplotlib = None
    plt = None
    FuncFormatter = None
    MaxNLocator = None

VERSION = "v2.4-static-trunk-dashboard"
NAN = float("nan")
ACTIVE_EPS = 1e-8

# -----------------------------------------------------------------------------
# Numeric helpers
# -----------------------------------------------------------------------------


def log(msg: str) -> None:
    print(msg, flush=True)


def is_bad(x: Any) -> bool:
    try:
        return x is None or (isinstance(x, float) and math.isnan(x))
    except Exception:
        return True


def to_float(x: Any, default: float = NAN) -> float:
    try:
        if x is None:
            return default
        if isinstance(x, bool):
            return float(int(x))
        if isinstance(x, (int, float)):
            y = float(x)
            return y if math.isfinite(y) else default
        s = str(x).strip().strip(",;)]}")
        if not s or s.lower() in {"none", "null", "nan", "na", "inf", "-inf"}:
            return default
        # Extract first numeric prefix. This tolerates things like 1.23) or 4/5.
        m = re.match(r"^([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)", s)
        if not m:
            return default
        y = float(m.group(1))
        return y if math.isfinite(y) else default
    except Exception:
        return default


def to_int(x: Any, default: int = -1) -> int:
    y = to_float(x, NAN)
    if is_bad(y):
        return default
    try:
        return int(y)
    except Exception:
        return default


def finite_values(xs: Iterable[Any]) -> List[float]:
    out: List[float] = []
    for x in xs:
        y = to_float(x, NAN)
        if not is_bad(y):
            out.append(float(y))
    return out


def mean(xs: Iterable[Any]) -> float:
    vals = finite_values(xs)
    return float(sum(vals) / len(vals)) if vals else NAN


def median(xs: Iterable[Any]) -> float:
    vals = finite_values(xs)
    if not vals:
        return NAN
    if np is not None:
        return float(np.median(np.asarray(vals, dtype=float)))
    vals = sorted(vals)
    n = len(vals)
    if n % 2:
        return vals[n // 2]
    return 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def pct(xs: Iterable[Any], q: float) -> float:
    vals = finite_values(xs)
    if not vals:
        return NAN
    if np is not None:
        return float(np.percentile(np.asarray(vals, dtype=float), q))
    vals = sorted(vals)
    if len(vals) == 1:
        return vals[0]
    pos = (float(q) / 100.0) * (len(vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    w = pos - lo
    return vals[lo] * (1.0 - w) + vals[hi] * w


def fmt(x: Any, nd: int = 4) -> str:
    y = to_float(x, NAN)
    if is_bad(y):
        return "NA"
    if abs(y) >= 1000 or (0 < abs(y) < 1e-3):
        return f"{y:.{max(2, nd)}e}"
    return f"{y:.{nd}f}"


def fmt_cell(x: Any, nd: int = 4) -> str:
    if isinstance(x, str):
        s = x.strip()
        y = to_float(s, NAN)
        if is_bad(y):
            return s[:48] if s else "NA"
    return fmt(x, nd)


def fmt_mb(x: Any) -> str:
    y = to_float(x, NAN)
    if is_bad(y):
        return "NA"
    return f"{y:.0f} MB"


def frac(xs: Iterable[Any], predicate) -> float:
    vals = finite_values(xs)
    if not vals:
        return NAN
    return float(sum(1 for v in vals if predicate(v)) / len(vals))


def max_finite(*xs: Any, default: float = 0.0) -> float:
    vals = finite_values(xs)
    return max(vals) if vals else float(default)


def resolve_path(path: str) -> str:
    return os.path.abspath(os.path.expanduser(str(path)))


def compact_path(path: Optional[str], max_len: int = 70) -> str:
    if not path:
        return "NA"
    s = str(path)
    if len(s) <= max_len:
        return s
    return "..." + s[-max_len + 3:]


def parse_figsize(s: str, default: Tuple[float, float]) -> Tuple[float, float]:
    try:
        a, b = str(s).split(",", 1)
        return float(a), float(b)
    except Exception:
        return default


def smooth(xs: Sequence[float], window: int) -> List[float]:
    vals = [to_float(x, NAN) for x in xs]
    w = max(1, int(window))
    if w <= 1:
        return vals
    out: List[float] = []
    buf: deque = deque(maxlen=w)
    for x in vals:
        buf.append(x)
        out.append(mean(buf))
    return out


def natural_name(path: str) -> str:
    return os.path.basename(os.path.normpath(path)) or path


def flatten_outdirs(groups: Sequence[Sequence[str]]) -> List[str]:
    out: List[str] = []
    for g in groups or []:
        for p in g:
            if p:
                out.append(resolve_path(p))
    return out


# -----------------------------------------------------------------------------
# Parsing helpers
# -----------------------------------------------------------------------------


def parse_kv_text(text: str) -> Dict[str, Any]:
    """Parse loose key=value tokens from trainer log lines."""
    out: Dict[str, Any] = {}
    # Match keys with letters/digits/underscore/*./:- and values until whitespace.
    for key, val in re.findall(r"([A-Za-z0-9_*./:-]+)=([^ \t\n\r]+)", text):
        k = key.replace("*", "w_").replace("-", "_").replace("/", "_")
        out[k] = val.rstrip(",")
    return out


def flatten_json(obj: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in obj.items():
        key = f"{prefix}_{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten_json(v, key))
        elif isinstance(v, (list, tuple)):
            for i, vi in enumerate(v):
                if isinstance(vi, dict):
                    out.update(flatten_json(vi, f"{key}_{i}"))
                else:
                    out[f"{key}_{i}"] = vi
        else:
            out[key] = v
    return out


def canonical_step(rec: Dict[str, Any]) -> int:
    for k in ("global_step", "step", "optimizer_step", "opt_step"):
        v = to_int(rec.get(k), -1)
        if v >= 0:
            return v
    return -1


def first_existing(root: str, names: Sequence[str]) -> Optional[str]:
    for n in names:
        p = os.path.join(root, n)
        if os.path.exists(p):
            return p
    return None


def extract_ids(line: str) -> Optional[str]:
    m = re.search(r"ids=\[(.*?)\]", line)
    if not m:
        return None
    s = m.group(1).strip()
    return s.replace('"', '').replace("'", "")


def extract_bracket_values(line: str, key: str) -> List[str]:
    """Extract values from loose log tokens such as ids=["a", "b"]."""
    m = re.search(rf"{re.escape(key)}=\[(.*?)\]", line)
    if not m:
        return []
    vals: List[str] = []
    for raw in m.group(1).split(","):
        s = raw.strip().strip("'\"")
        if s:
            vals.append(s)
    return vals


def parse_memory_amount_to_mb(text: str) -> float:
    m = re.search(r"([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*(GiB|MiB|GB|MB)", text)
    if not m:
        return NAN
    value = to_float(m.group(1), NAN)
    if is_bad(value):
        return NAN
    unit = m.group(2).lower()
    if unit in {"gib", "gb"}:
        return value * 1024.0
    return value


def event_base(line: str, segment: str, kind: str) -> Dict[str, Any]:
    return {
        "kind": kind,
        "segment": segment,
        "line": line[:1200],
    }


def append_unique_event(events: List[Dict[str, Any]], event: Dict[str, Any], keys: Sequence[str]) -> bool:
    fp = tuple(event.get(k) for k in keys)
    for old in reversed(events[-20:]):
        if tuple(old.get(k) for k in keys) == fp:
            return False
    events.append(event)
    return True


def parse_oom_event(line: str, segment: str) -> Optional[Dict[str, Any]]:
    if "CUDA out of memory" not in line and "[OOM-DETECTED]" not in line:
        return None
    rec = event_base(line, segment, "oom")
    kv = parse_kv_text(line)
    for k in ("rank", "epoch", "step_in_epoch", "global_step", "opt_step", "accum_i", "do_sync"):
        if k in kv:
            rec[k] = to_int(kv.get(k), -1)
    for k in ("mem_peak_alloc_mb", "mem_peak_reserved_mb"):
        if k in kv:
            rec[k] = to_float(kv.get(k), NAN)
    for k in ("mem_peak_stage", "mem_growth_stage"):
        if k in kv:
            rec[k] = str(kv.get(k))
    batch_ids = extract_bracket_values(line, "batch_ids") or extract_bracket_values(line, "ids")
    if batch_ids:
        rec["batch_ids"] = ",".join(batch_ids)
        rec["primary_id"] = batch_ids[0]
    m = re.search(r"Tried to allocate\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)\s*(?:GiB|MiB|GB|MB))", line)
    if m:
        rec["request_mb"] = parse_memory_amount_to_mb(m.group(1))
    m = re.search(r"total capacity of\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)\s*(?:GiB|MiB|GB|MB))", line)
    if m:
        rec["gpu_capacity_mb"] = parse_memory_amount_to_mb(m.group(1))
    m = re.search(r"of which\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)\s*(?:GiB|MiB|GB|MB))\s+is free", line)
    if m:
        rec["gpu_free_mb"] = parse_memory_amount_to_mb(m.group(1))
    m = re.search(r"process has\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)\s*(?:GiB|MiB|GB|MB))\s+memory in use", line)
    if m:
        rec["process_used_mb"] = parse_memory_amount_to_mb(m.group(1))
    m = re.search(r"Of the allocated memory\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)\s*(?:GiB|MiB|GB|MB))\s+is allocated", line)
    if m:
        rec["torch_allocated_mb"] = parse_memory_amount_to_mb(m.group(1))
    m = re.search(r"and\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)\s*(?:GiB|MiB|GB|MB))\s+is reserved by PyTorch but unallocated", line)
    if m:
        rec["torch_reserved_unallocated_mb"] = parse_memory_amount_to_mb(m.group(1))
    return rec


def parse_exclude_event(line: str, segment: str) -> Optional[Dict[str, Any]]:
    if "[SELECTION][EXCLUDE]" not in line:
        return None
    rec = event_base(line, segment, "sample_exclude")
    kv = parse_kv_text(line)
    for k in ("requested", "removed", "before", "after"):
        if k in kv:
            rec[k] = to_int(kv.get(k), -1)
    ids = extract_bracket_values(line, "ids")
    if ids:
        rec["ids"] = ",".join(ids)
        rec["primary_id"] = ids[0]
    return rec


def parse_dataset_event(line: str, segment: str) -> Optional[Dict[str, Any]]:
    if "[DETAIL][DATASET]" not in line:
        return None
    rec = event_base(line, segment, "dataset")
    kv = parse_kv_text(line)
    for k in (
        "raw_total_samples", "curated_n_samples", "batch_size", "num_workers",
        "ddp", "world_size", "drop_last", "auto_steps_per_epoch", "steps_per_epoch",
    ):
        if k in kv:
            rec[k] = to_int(kv.get(k), -1)
    m = re.search(r"cache_roots=(\[.*?\])\s+raw_total_samples=", line)
    if m:
        roots_text = m.group(1)
        rec["cache_roots"] = roots_text[:900]
        rec["cache_root_count"] = roots_text.count("/home/") or roots_text.count(":\\")
    return rec


def parse_checkpoint_event(line: str, segment: str) -> Optional[Dict[str, Any]]:
    if not any(tag in line for tag in ("[RESUME]", "[DETAIL][RESUME]", "[RESUME_EXACT]", "[OK] saved checkpoint")):
        return None
    kind = "checkpoint"
    if "[RESUME" in line:
        kind = "resume"
    rec = event_base(line, segment, kind)
    kv = parse_kv_text(line)
    for k in (
        "start_epoch", "global_step", "optimizer_step", "opt_step",
        "completed_steps_in_epoch", "skipped_completed_batches",
        "steps_per_epoch", "remaining_steps", "remaining_batches",
    ):
        if k in kv:
            rec[k] = to_int(kv.get(k), -1)
    if "completed_steps_in_epoch" not in rec and "skipped_completed_batches" in rec:
        rec["completed_steps_in_epoch"] = rec["skipped_completed_batches"]
    m = re.search(r"saved checkpoint:\s+(\S+)", line)
    if m:
        rec["path"] = m.group(1)
    m = re.search(r"\[RESUME\]\s+from\s+(\S+)", line)
    if m:
        rec["path"] = m.group(1)
    path_s = str(rec.get("path", "") or "")
    m = re.search(r"ckpt_step(\d+)\.pt", path_s)
    if m and to_int(rec.get("global_step"), -1) < 0:
        rec["global_step"] = int(m.group(1))
    m = re.search(r"ckpt_epoch(\d+)\.pt", path_s)
    if m:
        rec["epoch"] = int(m.group(1))
    m = re.search(r"ckpt_emergency_oom_E(\d+)_S(\d+)\.pt", path_s)
    if m:
        rec["epoch"] = int(m.group(1))
        rec["global_step"] = int(m.group(2))
    return rec


# -----------------------------------------------------------------------------
# Aliases
# -----------------------------------------------------------------------------

LOSS_ALIASES = {
    "step_loss": ["step_loss", "loss"],
    "avg_loss": ["avg_loss", "mean_loss"],
    "recent_avg_loss": ["recent_avg_loss", "recent_loss", "recent"],
    "loss_t": ["t"],
    "loss_r": ["r"],
    "loss_th": ["th"],
    "loss_torsion_amp": ["th_amp", "torsion_amp", "torsion_amp_loss"],
    "loss_torsion_sign": ["th_sign", "torsion_sign", "torsion_sign_loss"],
    "loss_chi_main": ["chi"],
    "loss_chi_step": ["chis", "chi_step"],
    "loss_coflow": ["cf", "coflow"],
    "loss_bond_angle": ["ba"],
    "loss_bond_rot": ["br"],
    "loss_energy_clash": ["Ecl"],
    "loss_energy_total": ["Etot", "le"],
}

COFLOW_ALIASES = {
    "coflow_lig_tr": ["coflow_lig_0"],
    "coflow_lig_rot": ["coflow_lig_1"],
    "coflow_lig_tor": ["coflow_lig_2"],
    "coflow_res_tr": ["coflow_res_0"],
    "coflow_res_rot": ["coflow_res_1"],
    "coflow_tor_target_current_geom": ["coflow_lig_tor_target_mode_current_geom", "lig_tor_target_mode_current_geom"],
    "coflow_tor_target_abs": ["coflow_lig_tor_target_abs", "lig_tor_target_abs"],
    "coflow_tor_pred_abs": ["coflow_lig_tor_pred_abs", "lig_tor_pred_abs"],
    "coflow_tor_sidecar_geom_mae": ["coflow_lig_tor_sidecar_geom_mae", "lig_tor_target_sidecar_geom_mae"],
    "coflow_tor_sidecar_geom_sign": ["coflow_lig_tor_sidecar_geom_sign_agree", "lig_tor_target_sidecar_geom_sign_agree"],
    "coflow_tor_amp_ratio": ["coflow_lig_tor_amp_ratio", "coflow_amp"],
    "coflow_tor_sign_acc": ["coflow_lig_tor_sign_acc", "coflow_sign"],
    "coflow_tor_underamp_frac": ["coflow_lig_tor_underamp_frac", "coflow_underamp"],
}

DOF_ALIASES = {
    "dof_schedule_enabled": ["dof_enabled", "dof_schedule_enabled", "dof_schedule_enabled_0"],
    "dof_epoch_rel": ["dof_epoch_rel", "dof_schedule_epoch_rel"],
    "dof_step_rel": ["dof_step_rel", "dof_schedule_step_rel"],
    "dof_global_scale": ["dof_global", "dof_schedule_global_scale", "dof_schedule_dof_global_scale"],
    "dof_local_scale": ["dof_local", "dof_schedule_local_scale", "dof_schedule_dof_local_scale"],
    "dof_coflow_scale": ["dof_coflow", "dof_schedule_coflow_scale", "dof_schedule_dof_coflow_scale"],
    "dof_cb_scale": ["dof_cb", "dof_schedule_cb_scale", "dof_schedule_dof_cb_scale"],
    "dof_refine_scale": ["dof_refine", "dof_schedule_refine_scale", "dof_schedule_dof_refine_scale"],
    "dof_hard_refine_scale": ["dof_hard_refine", "dof_schedule_hard_refine_scale", "dof_schedule_dof_hard_refine_scale"],
    "dof_coarse_frac": ["dof_coarse_frac", "dof_schedule_coarse_frac"],
    "dof_fine_frac": ["dof_fine_frac", "dof_schedule_fine_frac"],
    "eff_p_refine": ["dof_schedule_eff_p_refine"],
    "eff_hard_refine_prob": ["dof_schedule_eff_hard_refine_prob"],
    "eff_w_fullres_res_tr": ["effective_weights_w_fullres_res_tr"],
    "eff_w_fullres_res_rot": ["effective_weights_w_fullres_res_rot"],
    "eff_w_fullres_chi": ["effective_weights_w_fullres_chi"],
    "eff_w_coflow_endpoint": ["effective_weights_w_coflow_endpoint"],
    "eff_w_coflow_lig_tor": ["effective_weights_w_coflow_lig_tor"],
    "eff_w_coflow_lig_tor_adjusted": [
        "mode_coflow_online_stats_eff_w_coflow_lig_tor_adjusted",
        "coflow_eff_w_coflow_lig_tor_adjusted",
    ],
    "coflow_lig_tor_teacher_scale": [
        "mode_coflow_online_stats_coflow_lig_tor_teacher_scale",
        "coflow_coflow_lig_tor_teacher_scale",
    ],
    "eff_w_coflow_res_tr": ["effective_weights_w_coflow_res_tr"],
    "eff_w_coflow_res_rot": ["effective_weights_w_coflow_res_rot"],
    "eff_w_coflow_chi": ["effective_weights_w_coflow_chi"],
    "eff_cb_coflow_fusion_alpha": ["effective_weights_cb_coflow_fusion_alpha"],
    "loss_fullres_res_tr": ["fullres_res_tr"],
    "loss_fullres_res_rot": ["fullres_res_rot"],
    "loss_fullres_chi": ["fullres_chi"],
    "fullres_res_tr_n": ["flex_fullres_res_tr_n"],
    "fullres_res_tr_target_abs": ["flex_fullres_res_tr_target_abs"],
    "fullres_res_tr_pred_abs": ["flex_fullres_res_tr_pred_abs"],
    "fullres_res_tr_underamp_frac": ["flex_fullres_res_tr_underamp_frac"],
    "fullres_res_rot_n": ["flex_fullres_res_rot_n"],
    "fullres_res_rot_target_abs": ["flex_fullres_res_rot_target_abs"],
    "fullres_res_rot_pred_abs": ["flex_fullres_res_rot_pred_abs"],
    "fullres_res_rot_underamp_frac": ["flex_fullres_res_rot_underamp_frac"],
    "fullres_chi_n": ["flex_fullres_chi_n"],
    "fullres_chi_target_abs": ["flex_fullres_chi_target_abs"],
    "fullres_chi_pred_abs": ["flex_fullres_chi_pred_abs"],
    "fullres_chi_underamp_frac": ["flex_fullres_chi_underamp_frac"],
    "fullres_chi_valid_fallback_from_target": ["flex_fullres_chi_valid_fallback_from_target"],
    "coflow_allres_chi": ["loss_coflow_allres_chi"],
    "coflow_allres_chi_n": ["allres_chi_n", "mode_coflow_online_stats_allres_chi_n"],
    "coflow_allres_chi_pred_abs": ["allres_chi_pred_abs", "mode_coflow_online_stats_allres_chi_pred_abs"],
    "coflow_allres_chi_target_abs": ["allres_chi_target_abs", "mode_coflow_online_stats_allres_chi_target_abs"],
    "coflow_allres_chi_gate_mean": ["allres_chi_gate_mean", "mode_coflow_online_stats_allres_chi_gate_mean"],
    "allres_chi_update_abs_mean": [
        "state_allres_chi_all",
        "state_allres_chi_update_abs_mean",
        "mode_coflow_online_stats_allres_chi_update_abs_mean",
    ],
    "allres_chi_gate_all_mean": [
        "state_allres_gate_all",
        "state_allres_chi_gate_all_mean",
        "mode_coflow_online_stats_allres_chi_gate_all_mean",
    ],
    "cb_coflow_bridge_alpha": ["coflow_cb_coflow_bridge_alpha", "mode_coflow_online_stats_cb_coflow_bridge_alpha"],
    "cb_coflow_bridge_shift_abs": ["coflow_cb_coflow_bridge_shift_abs", "mode_coflow_online_stats_cb_coflow_bridge_shift_abs"],
    "cb_coflow_bridge_res_n": ["coflow_cb_coflow_bridge_res_n", "mode_coflow_online_stats_cb_coflow_bridge_res_n"],
    "cb_coflow_bridge_near_frac": ["coflow_cb_coflow_bridge_near_frac", "mode_coflow_online_stats_cb_coflow_bridge_near_frac"],
    "fm_protein_path_active": ["flex_fm_protein_path_active"],
    "fm_protein_path_res_n": ["flex_fm_protein_path_res_n"],
    "fm_protein_path_t_mean": ["flex_fm_protein_path_t_mean"],
    "fm_protein_path_shift_abs": ["flex_fm_protein_path_shift_abs"],
    "fm_protein_path_target_abs": ["flex_fm_protein_path_target_abs"],
    "fm_protein_path_rot_target_abs": ["flex_fm_protein_path_rot_target_abs"],
    "grad_norm_allres_chi_head": ["optimizer_grad_norm_allres_chi_head"],
    "grad_norm_unified_velocity_head": ["optimizer_grad_norm_unified_velocity_head"],
    "grad_norm_coflow_state_conditioner": ["optimizer_grad_norm_coflow_state_conditioner"],
    "grad_norm_strict_se3_decoder": ["optimizer_grad_norm_strict_se3_decoder", "grad_norm_strict_se3_decoder"],
    "grad_norm_strict_se3_torsion_head": ["optimizer_grad_norm_strict_se3_torsion_head", "grad_norm_strict_se3_torsion_head"],
    "lr_strict_se3_torsion_head": ["optimizer_lr_by_group_strict_se3_torsion_head"],
    "torsion_dir_5_10deg_n": ["direction_torsion_dir_5_10deg_n"],
    "torsion_dir_5_10deg_sign_acc": ["direction_torsion_dir_5_10deg_sign_acc"],
    "torsion_dir_5_10deg_cos": ["direction_torsion_dir_5_10deg_cos"],
    "torsion_dir_10_30deg_n": ["direction_torsion_dir_10_30deg_n"],
    "torsion_dir_10_30deg_sign_acc": ["direction_torsion_dir_10_30deg_sign_acc"],
    "torsion_dir_10_30deg_cos": ["direction_torsion_dir_10_30deg_cos"],
    "torsion_dir_ge30deg_n": ["direction_torsion_dir_ge30deg_n"],
    "torsion_dir_ge30deg_sign_acc": ["direction_torsion_dir_ge30deg_sign_acc"],
    "torsion_dir_ge30deg_cos": ["direction_torsion_dir_ge30deg_cos"],
    "strict_se3_v_trans_norm": ["flex_strict_se3_v_trans_norm", "strict_se3_v_trans_norm"],
    "strict_se3_omega_norm": ["flex_strict_se3_omega_norm", "strict_se3_omega_norm"],
    "strict_se3_res_tr_norm": ["flex_strict_se3_res_tr_norm", "strict_se3_res_tr_norm"],
    "strict_se3_res_rot_norm": ["flex_strict_se3_res_rot_norm", "strict_se3_res_rot_norm"],
    "backbone_v_lig_norm": ["flex_backbone_v_lig_norm", "backbone_v_lig_norm"],
    "backbone_v_res_norm": ["flex_backbone_v_res_norm", "backbone_v_res_norm"],
    "backbone_v_anchor_norm": ["flex_backbone_v_anchor_norm", "backbone_v_anchor_norm"],
    "backbone_res_vec_basis_norm": ["flex_backbone_res_vec_basis_norm", "backbone_res_vec_basis_norm"],
    "use_backbone_vectors": ["flex_use_backbone_vectors", "use_backbone_vectors"],
    "backbone_vector_scale": ["flex_backbone_vector_scale", "backbone_vector_scale"],
    "global_to_local_residual_enabled": ["flex_global_to_local_residual_enabled", "global_to_local_residual_enabled"],
    "global_to_local_residual_scale": ["flex_global_to_local_residual_scale", "global_to_local_residual_scale"],
    "global_lig_residual_norm": ["flex_global_lig_residual_norm", "global_lig_residual_norm"],
    "global_res_residual_norm": ["flex_global_res_residual_norm", "global_res_residual_norm"],
    "global_anchor_residual_norm": ["flex_global_anchor_residual_norm", "global_anchor_residual_norm"],
    "global_lig_residual_gate": ["flex_global_lig_residual_gate", "global_lig_residual_gate"],
    "global_res_residual_gate": ["flex_global_res_residual_gate", "global_res_residual_gate"],
    "global_anchor_residual_gate": ["flex_global_anchor_residual_gate", "global_anchor_residual_gate"],
    "global_lig_residual_coeff": ["flex_global_lig_residual_coeff", "global_lig_residual_coeff"],
    "global_res_residual_coeff": ["flex_global_res_residual_coeff", "global_res_residual_coeff"],
    "global_anchor_residual_coeff": ["flex_global_anchor_residual_coeff", "global_anchor_residual_coeff"],
    "res_response_coeff": ["flex_res_response_coeff", "res_response_coeff"],
    "chi_response_coeff": ["flex_chi_response_coeff", "chi_response_coeff"],
    "res_chi_response_coeff": ["flex_res_chi_response_coeff", "res_chi_response_coeff"],
    "lp_atom_edges": ["flex_lp_atom_edges", "lp_atom_edges"],
    "lp_atom_context_active": ["flex_lp_atom_context_active", "lp_atom_context_active"],
    "p_res_center_fallback_count": ["flex_p_res_center_fallback_count", "p_res_center_fallback_count"],
    "p_anchor_center_fallback_count": ["flex_p_anchor_center_fallback_count", "p_anchor_center_fallback_count"],
    "candidate_pair_geometry_mode": ["flex_candidate_pair_geometry_mode", "candidate_pair_geometry_mode"],
    "direct_inter_inst_prediction": ["flex_direct_inter_inst_prediction", "direct_inter_inst_prediction"],
}


# Read-only compatibility aliases for parsing historical metrics. These names are
# intentionally excluded from active panels, status detection, summaries, and new
# metric emission. They do not restore runtime semantics for the retired path.
HISTORICAL_RETIRED_LOWRANK_ALIASES = {
    "eff_lowrank_domain_mix": ["eff_lowrank_mix", "dof_schedule_eff_lowrank_domain_mix"],
    "eff_w_lowrank_res_tr": ["effective_weights_w_lowrank_res_tr"],
    "eff_w_lowrank_res_rot": ["effective_weights_w_lowrank_res_rot"],
    "loss_lowrank_res_tr": ["lowrank_res_tr"],
    "loss_lowrank_res_rot": ["lowrank_res_rot"],
    "lowrank_res_frame_gate_mean": [
        "state_lowrank_gate",
        "state_lowrank_res_frame_gate_mean",
        "mode_coflow_online_stats_lowrank_res_frame_gate_mean",
    ],
    "lowrank_res_tr_norm": ["state_lowrank_tr", "state_lowrank_res_tr_norm", "mode_coflow_online_stats_lowrank_res_tr_norm"],
    "lowrank_res_rot_norm": ["state_lowrank_rot", "state_lowrank_res_rot_norm", "mode_coflow_online_stats_lowrank_res_rot_norm"],
    "lowrank_direct_res_tr_n": ["flex_lowrank_direct_res_tr_n"],
    "lowrank_direct_res_tr_target_abs": ["flex_lowrank_direct_res_tr_target_abs"],
    "lowrank_direct_res_tr_pred_abs": ["flex_lowrank_direct_res_tr_pred_abs"],
    "lowrank_res_tr_underamp_frac": ["flex_lowrank_res_tr_underamp_frac"],
    "lowrank_direct_res_rot_n": ["flex_lowrank_direct_res_rot_n"],
    "lowrank_direct_res_rot_target_abs": ["flex_lowrank_direct_res_rot_target_abs"],
    "lowrank_direct_res_rot_pred_abs": ["flex_lowrank_direct_res_rot_pred_abs"],
    "lowrank_res_rot_underamp_frac": ["flex_lowrank_res_rot_underamp_frac"],
    "grad_norm_lowrank_domain_motion_head": ["optimizer_grad_norm_lowrank_domain_motion_head"],
    "strict_se3_lowrank_tr_norm": ["flex_strict_se3_lowrank_tr_norm", "strict_se3_lowrank_tr_norm"],
    "strict_se3_lowrank_rot_norm": ["flex_strict_se3_lowrank_rot_norm", "strict_se3_lowrank_rot_norm"],
    "lowrank_response_coeff": ["flex_lowrank_response_coeff", "lowrank_response_coeff"],
}

STATIC_ALIASES = {
    "loss_static_center": ["static_center", "loss_static_center"],
    "loss_static_rank": ["static_rank", "loss_static_rank"],
    "loss_static_pocket": ["static_pocket", "loss_static_pocket"],
    "loss_static_distance": ["static_distance", "loss_static_distance"],
    "static_labels_available": ["static_labels_available"],
    "static_pocket_pos": ["static_pocket_pos"],
    "static_pocket_n": ["static_pocket_n"],
    "static_broad_pair_n": ["static_broad_pair_n"],
    "static_broad_pair_pos": ["static_broad_pair_pos"],
    "static_refined_pair_n": ["static_refined_pair_n"],
    "static_refined_pair_pos": ["static_refined_pair_pos"],
    "static_refined_edge_coverage": ["static_refined_edge_coverage"],
    "static_uncertainty_target_mean": ["static_uncertainty_target_mean"],
    "static_distance_bin_mean": ["static_distance_bin_mean"],
    "static_route_pocket_res_recall20": ["static_route_pocket_res_recall20"],
    "static_sparse_contact_precision_4p5": ["static_sparse_contact_precision_4p5"],
    "static_sparse_contact_recall_4p5": ["static_sparse_contact_recall_4p5"],
    "static_sparse_near_recall_6A": ["static_sparse_near_recall_6A"],
    "static_sparse_near_recall_8A": ["static_sparse_near_recall_8A"],
    "static_global_distance_expected_mae": ["static_global_distance_expected_mae"],
    "static_sparse_distance_expected_mae": ["static_sparse_distance_expected_mae"],
    "static_global_distance_ce_near": ["static_global_distance_ce_near"],
    "static_global_distance_ce_mid": ["static_global_distance_ce_mid"],
    "static_global_distance_ce_far": ["static_global_distance_ce_far"],
    "static_sparse_distance_ce_near": ["static_sparse_distance_ce_near"],
    "static_sparse_distance_ce_mid": ["static_sparse_distance_ce_mid"],
    "static_sparse_distance_ce_far": ["static_sparse_distance_ce_far"],
    "static_recycle_edge_count": ["static_recycle_edge_count"],
    "static_recycle_z_lr_delta_norm": ["static_recycle_z_lr_delta_norm"],
    "static_recycle_edge_jaccard": ["static_recycle_edge_jaccard"],
    "grad_norm_static_trunk": ["optimizer_grad_norm_static_trunk", "grad_norm_static_trunk"],
    "grad_norm_static_trunk_module": ["optimizer_grad_norm_static_trunk_module", "grad_norm_static_trunk_module"],
    "grad_norm_static_fusion": ["optimizer_grad_norm_static_fusion", "grad_norm_static_fusion"],
    "static_trunk_enabled": ["static_trunk_enabled"],
    "static_trunk_only": ["static_trunk_only"],
}


def assign_aliases(rec: Dict[str, Any]) -> None:
    for dst, aliases in {**LOSS_ALIASES, **COFLOW_ALIASES, **DOF_ALIASES, **HISTORICAL_RETIRED_LOWRANK_ALIASES, **STATIC_ALIASES}.items():
        if dst in rec and not is_bad(to_float(rec.get(dst), NAN)):
            continue
        for a in aliases:
            if a in rec:
                rec[dst] = rec[a]
                break


def positive_field(rec: Dict[str, Any], keys: Sequence[str], eps: float = ACTIVE_EPS) -> bool:
    for k in keys:
        y = to_float(rec.get(k), NAN)
        if not is_bad(y) and y > eps:
            return True
    return False


def enrich_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Add stable derived fields used by plots, CSVs and health rules."""
    assign_aliases(rec)

    torsion_active = positive_field(
        rec,
        (
            "torsion_valid_n",
            "torsion_hard_n",
            "torsion_rdkit_n",
            "rdkit_torsion_n",
            "torsion_target_abs",
        ),
    )
    rdkit_active = positive_field(
        rec,
        (
            "rdkit_torsion_n",
            "rdkit_graph_torsion_n",
            "rdkit_sidecar_torsion_n",
            "rdkit_rdkit_valid_n",
        ),
    )
    coflow_active = positive_field(
        rec,
        (
            "coflow_used",
            "loss_coflow",
            "coflow",
            "coflow_lig_tor",
            "coflow_res_tr",
            "coflow_res_rot",
            "coflow_chi",
            "coflow_tor_n",
        ),
    )
    full_dof_active = positive_field(
        rec,
        (
            "eff_w_fullres_res_tr",
            "eff_w_fullres_res_rot",
            "eff_w_fullres_chi",
            "fm_protein_path_target_abs",
            "fullres_res_tr_n",
            "fullres_res_rot_n",
            "fullres_chi_n",
            "coflow_allres_chi_n",
            "allres_chi_update_abs_mean",
            "cb_coflow_bridge_res_n",
        ),
    )
    static_active = positive_field(
        rec,
        (
            "loss_static_pocket",
            "loss_static_center",
            "loss_static_rank",
            "loss_static_distance",
            "static_labels_available",
            "static_recycle_edge_count",
            "grad_norm_static_trunk",
            "static_trunk_enabled",
        ),
    )
    if positive_field(rec, ("static_trunk_only",)):
        # Isolated S1 deliberately bypasses dynamic generator supervision.
        torsion_active = False
        rdkit_active = False
        full_dof_active = False

    rec["torsion_active"] = 1.0 if torsion_active else 0.0
    rec["rdkit_torsion_active"] = 1.0 if rdkit_active else 0.0
    rec["coflow_active"] = 1.0 if coflow_active else 0.0
    rec["full_dof_active"] = 1.0 if full_dof_active else 0.0
    rec["static_active"] = 1.0 if static_active else 0.0

    tgt = to_float(rec.get("torsion_target_abs"), NAN)
    pred = to_float(rec.get("torsion_pred_abs"), NAN)
    if not is_bad(tgt) and tgt > ACTIVE_EPS and not is_bad(pred):
        rec["torsion_pred_target_ratio"] = pred / tgt
    else:
        rec["torsion_pred_target_ratio"] = NAN

    amp = to_float(rec.get("torsion_amp_ratio"), NAN)
    if torsion_active and not is_bad(amp):
        rec["torsion_underamp075"] = 1.0 if amp < 0.75 else 0.0
    else:
        rec["torsion_underamp075"] = NAN
    for pred_key, tgt_key, out_key in (
        ("fullres_res_tr_pred_abs", "fullres_res_tr_target_abs", "fullres_res_tr_pred_target_ratio"),
        ("fullres_res_rot_pred_abs", "fullres_res_rot_target_abs", "fullres_res_rot_pred_target_ratio"),
        ("fullres_chi_pred_abs", "fullres_chi_target_abs", "fullres_chi_pred_target_ratio"),
        ("coflow_allres_chi_pred_abs", "coflow_allres_chi_target_abs", "coflow_allres_chi_pred_target_ratio"),
    ):
        p = to_float(rec.get(pred_key), NAN)
        t = to_float(rec.get(tgt_key), NAN)
        rec[out_key] = (p / t) if (not is_bad(p) and not is_bad(t) and abs(t) > ACTIVE_EPS) else NAN
    for pos_key, n_key, out_key in (
        ("static_pocket_pos", "static_pocket_n", "static_pocket_pos_frac"),
        ("static_broad_pair_pos", "static_broad_pair_n", "static_broad_pair_pos_frac"),
        ("static_refined_pair_pos", "static_refined_pair_n", "static_refined_pair_pos_frac"),
    ):
        p = to_float(rec.get(pos_key), NAN)
        n = to_float(rec.get(n_key), NAN)
        rec[out_key] = (p / n) if (not is_bad(p) and not is_bad(n) and n > ACTIVE_EPS) else NAN
    return rec


def enrich_points(points: Sequence[Dict[str, Any]]) -> None:
    for rec in points:
        enrich_record(rec)


# -----------------------------------------------------------------------------
# Data model
# -----------------------------------------------------------------------------

@dataclass
class Segment:
    outdir: str
    name: str
    metrics: Optional[str] = None
    detail: Optional[str] = None
    logs: List[str] = field(default_factory=list)
    n_metrics: int = 0
    n_detail: int = 0
    n_log_records: int = 0


@dataclass
class DashboardData:
    points: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    order: List[int] = field(default_factory=list)
    epoch_rows: List[Dict[str, Any]] = field(default_factory=list)
    segments: List[Segment] = field(default_factory=list)
    events: Counter = field(default_factory=Counter)
    oom_events: List[Dict[str, Any]] = field(default_factory=list)
    exclude_events: List[Dict[str, Any]] = field(default_factory=list)
    dataset_events: List[Dict[str, Any]] = field(default_factory=list)
    checkpoint_events: List[Dict[str, Any]] = field(default_factory=list)
    meta_lines: List[str] = field(default_factory=list)
    alert_lines: List[str] = field(default_factory=list)
    parse_errors: int = 0
    inferred: Dict[str, Any] = field(default_factory=dict)

    def merge(self, rec: Dict[str, Any]) -> None:
        enrich_record(rec)
        step = canonical_step(rec)
        if step < 0:
            return
        old = self.points.get(step)
        if old is None:
            self.points[step] = rec
            self.order.append(step)
        else:
            # Prefer non-missing values; latest parser can enrich same step.
            for k, v in rec.items():
                if v is None:
                    continue
                if k not in old or is_bad(to_float(old.get(k), NAN)) or not is_bad(to_float(v, NAN)) or isinstance(v, str):
                    old[k] = v
            enrich_record(old)

    def sorted_points(self) -> List[Dict[str, Any]]:
        self.order = sorted(set(self.order))
        return [self.points[s] for s in self.order if s in self.points]


# -----------------------------------------------------------------------------
# Line parsers
# -----------------------------------------------------------------------------


def parse_step_log(line: str, segment: str) -> Optional[Dict[str, Any]]:
    if "[E" not in line and "[DETAIL][STEP]" not in line:
        return None
    rec: Dict[str, Any] = {"_segment": segment, "_source": "step_log"}
    m = re.search(r"\[E(\d+)\s+S(\d+)\]", line)
    if m:
        rec["epoch"] = int(m.group(1))
        rec["global_step"] = int(m.group(2))
    kv = parse_kv_text(line)
    rec.update(kv)
    if "global_step" not in rec and "step" in rec:
        rec["global_step"] = rec["step"]

    # Tuple groups.
    m = re.search(r"coflow_lig=\(([^)]*)\)", line)
    if m:
        vals = [to_float(x) for x in m.group(1).split(",")]
        if len(vals) >= 3:
            rec["coflow_lig_tr"], rec["coflow_lig_rot"], rec["coflow_lig_tor"] = vals[:3]
    m = re.search(r"coflow_res=\(([^)]*)\)", line)
    if m:
        vals = [to_float(x) for x in m.group(1).split(",")]
        if len(vals) >= 2:
            rec["coflow_res_tr"], rec["coflow_res_rot"] = vals[:2]
    m = re.search(
        r"sched\(G=([^ ]+) L=([^ ]+) CF=([^ ]+) CB=([^ ]+) ref=([^ ]+) hard=([^ ]+) p_ref=([^)]*)\)",
        line,
    )
    if m:
        rec["dof_global_scale"] = to_float(m.group(1))
        rec["dof_local_scale"] = to_float(m.group(2))
        rec["dof_coflow_scale"] = to_float(m.group(3))
        rec["dof_cb_scale"] = to_float(m.group(4))
        rec["dof_refine_scale"] = to_float(m.group(5))
        rec["dof_hard_refine_scale"] = to_float(m.group(6))
        rec["eff_p_refine"] = to_float(m.group(7))
    m = re.search(r"eff_w_fullres=\(([^)]*)\)", line)
    if m:
        vals = [to_float(x) for x in m.group(1).split(",")]
        if len(vals) >= 3:
            rec["eff_w_fullres_res_tr"], rec["eff_w_fullres_res_rot"], rec["eff_w_fullres_chi"] = vals[:3]
    m = re.search(r"eff_w_coflow=\(([^)]*)\)", line)
    if m:
        vals = [to_float(x) for x in m.group(1).split(",")]
        if len(vals) >= 5:
            rec["eff_w_coflow_endpoint"], rec["eff_w_coflow_res_tr"], rec["eff_w_coflow_res_rot"], rec["eff_w_coflow_chi"], rec["eff_w_coflow_lig_tor"] = vals[:5]
    m = re.search(r"w\*full=\(([^)]*)\)", line)
    if m:
        vals = [to_float(x) for x in m.group(1).split(",")]
        if len(vals) >= 3:
            rec["wt_fullres_res_tr"], rec["wt_fullres_res_rot"], rec["wt_fullres_chi"] = vals[:3]
    m = re.search(r"dir\(cos_t=([^ ]+) cos_r=([^ ]+) cos_th=([^ ]+) rel_t=([^ ]+) rel_r=([^ ]+) rel_th=([^)]*)\)", line)
    if m:
        rec["cos_t"] = to_float(m.group(1))
        rec["cos_r"] = to_float(m.group(2))
        rec["cos_th"] = to_float(m.group(3))
        rec["rel_t_err"] = to_float(m.group(4))
        rec["rel_r_err"] = to_float(m.group(5))
        rec["rel_th_err"] = to_float(m.group(6))
    m = re.search(r"tor_aux\(hard=([^ ]+) pred=([^ ]+) tgt=([^ ]+) amp=([^ ]+) sign=([^)]*)\)", line)
    if m:
        rec["torsion_hard_n"] = to_float(m.group(1))
        rec["torsion_pred_abs"] = to_float(m.group(2))
        rec["torsion_target_abs"] = to_float(m.group(3))
        rec["torsion_amp_ratio"] = to_float(m.group(4))
        rec["torsion_sign_acc"] = to_float(m.group(5))
    m = re.search(r"flex\(ce=([^ ]+) gate=([^ ]+) nR=([^ ]+) nA=([^ ]+) nFlexA=([^ ]+) nChi=([^ ]+) nPair=([^ ]+) nStep=([^)]*)\)", line)
    if m:
        rec["flex_ce"] = to_float(m.group(1))
        rec["flex_gate"] = to_float(m.group(2))
        rec["n_local_res"] = to_float(m.group(3))
        rec["n_local_atoms"] = to_float(m.group(4))
        rec["n_local_flex_atoms"] = to_float(m.group(5))
        rec["n_active_chi"] = to_float(m.group(6))
        rec["n_inter_pairs"] = to_float(m.group(7))
        rec["n_step_chi"] = to_float(m.group(8))
    m = re.search(r"\[w\*t=([^ ]+) w\*r=([^ ]+) w\*th=([^ ]+)(?: w\*th_amp=([^ ]+) w\*th_sign=([^ ]+))? w\*gen=([^ ]+) w\*cf=([^ ]+)", line)
    if m:
        rec["wt_t"] = to_float(m.group(1))
        rec["wt_r"] = to_float(m.group(2))
        rec["wt_th"] = to_float(m.group(3))
        rec["wt_torsion_amp"] = to_float(m.group(4))
        rec["wt_torsion_sign"] = to_float(m.group(5))
        rec["wt_gen"] = to_float(m.group(6))
        rec["wt_cf"] = to_float(m.group(7))
    ids = extract_ids(line)
    if ids:
        rec["ids"] = ids
    assign_aliases(rec)
    return rec if canonical_step(rec) >= 0 else None


def parse_summary_log(line: str, segment: str, fallback_global_step: int = -1) -> Optional[Dict[str, Any]]:
    if "[SUMMARY][EPOCH]" not in line:
        return None
    kv = parse_kv_text(line)
    epoch = to_int(kv.get("epoch"), -1)
    steps = to_int(kv.get("steps"), -1)
    if epoch < 0:
        return None
    rec: Dict[str, Any] = {"_segment": segment, "_source": "summary_epoch", "epoch": epoch}
    rec.update(kv)
    rec["epoch"] = epoch
    rec["summary_epoch"] = epoch
    # Newer trainers print the real global_step in summary lines.  Prefer it:
    # resumed/additive epoch runs are not aligned to (epoch + 1) * steps.
    real_step = to_int(kv.get("global_step"), -1)
    if real_step >= 0:
        rec["global_step"] = real_step
    elif fallback_global_step >= 0:
        rec["global_step"] = int(fallback_global_step)
    elif steps > 0:
        rec["global_step"] = (epoch + 1) * steps
    else:
        rec["global_step"] = epoch
    assign_aliases(rec)
    return rec


def parse_generic_diag(line: str, segment: str) -> Optional[Dict[str, Any]]:
    detail_tags = {
        "[DETAIL][COFLOW_CHI_DIAG]": "chi",
        "[DETAIL][COFLOW_STATE_DIAG]": "state",
        "[DETAIL][COFLOW_TORSION_DIAG]": "coflow_tor",
        "[DETAIL][COFLOW_ANCHOR_DIAG]": "anchor",
        "[DETAIL][RDKIT_STEP]": "rdkit",
        "[DETAIL][FM_COFLOW_ALIGN_DIAG]": "align",
        "[DETAIL][FM_COFLOW_TORSION_FORENSIC_SUMMARY]": "forensic",
        "[DETAIL][PROTEIN_FRAME_DIAG]": "frame",
        "[DETAIL][GRAD]": "grad",
        "[DETAIL][STEP_GUARD]": "guard",
    }
    prefix = None
    for tag, pfx in detail_tags.items():
        if tag in line:
            prefix = pfx
            break
    if prefix is None:
        return None
    kv = parse_kv_text(line)
    step = to_int(kv.get("global_step"), -1)
    if step < 0:
        # Some early forensic summaries use global_step=0; no step means skip.
        return None
    rec: Dict[str, Any] = {"_segment": segment, "_source": prefix, "global_step": step}
    for k, v in kv.items():
        if k in {"global_step", "epoch", "opt_step", "optimizer_step"}:
            rec[k] = v
            continue
        safe_k = f"{prefix}_{k}"
        # Keep reason/mask strings, numeric everything else.
        if "reason" in k or "mask" in k or "source" in k or "mode" in k:
            rec[safe_k] = str(v)
        else:
            rec[safe_k] = to_float(v)
    return rec


def parse_meta_log(line: str) -> Optional[str]:
    tags = (
        "[CFG]", "[DETAIL][RUN]", "[DETAIL][MODE]", "[DETAIL][TORSION_HEAD]",
        "[DETAIL][RDKIT]", "[DETAIL][TORSION_TARGET_REPAIR]", "[DETAIL][HARD_REFINE]",
        "[DETAIL][DATASET]", "[SELECTION]", "[DETAIL][SELECTION]", "[PARAM]", "[OPT_GROUPS]",
        "[RESUME_SAFE]", "[RESUME]", "[TRAIN]", "[WARN]", "[OK] saved checkpoint", "[DONE]",
        "BAD_STEP", "Traceback", "RuntimeError", "CUDA out of memory", "nan", "NaN",
    )
    if re.search(r"(?:cat_skip|oom_skip)=([1-9]\d*)", line):
        return line.strip()
    if any(t in line for t in tags):
        return line.strip()
    return None


def parse_json_record(obj: Dict[str, Any], segment: str) -> Optional[Dict[str, Any]]:
    flat = flatten_json(obj)
    step = canonical_step(flat)
    if step < 0:
        return None
    flat["_segment"] = segment
    flat["_source"] = "jsonl"
    flat["global_step"] = step
    assign_aliases(flat)
    return flat


# -----------------------------------------------------------------------------
# Ingestion
# -----------------------------------------------------------------------------


def scan_segment(path: str) -> Segment:
    p = resolve_path(path)
    seg = Segment(outdir=p, name=natural_name(p))
    if os.path.isfile(p):
        # Allow passing a single log file directly.
        seg.outdir = os.path.dirname(p)
        seg.name = natural_name(seg.outdir) + ":" + os.path.basename(p)
        seg.logs = [p]
        return seg
    seg.metrics = first_existing(p, ["metrics.jsonl", "metrics.json"])
    seg.detail = first_existing(p, ["metrics_detail.jsonl", "train_detail.jsonl", "metrics_detail.json"])
    for name in ("train_rank0.log", "run.log", "train.log"):
        lp = os.path.join(p, name)
        if os.path.exists(lp):
            seg.logs.append(lp)
    if not (seg.metrics or seg.detail or seg.logs):
        raise FileNotFoundError(f"no metrics/log files found under {p}")
    return seg


def ingest_jsonl(path: Optional[str], data: DashboardData, seg: Segment) -> int:
    if not path or not os.path.exists(path):
        return 0
    n = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                data.parse_errors += 1
                continue
            ev = str(obj.get("event", ""))
            if ev:
                data.events[ev] += 1
            if ev in {"epoch_summary", "run_end", "training_done", "run_summary"}:
                flat = flatten_json(obj)
                flat["_segment"] = seg.name
                flat["_source"] = ev or "aggregate_jsonl"
                assign_aliases(flat)
                if ev == "epoch_summary":
                    data.epoch_rows.append(flat)
                    n += 1
                elif ev in {"run_end", "training_done"}:
                    data.meta_lines.append(f"{seg.name}: [JSONL][{ev}] global_step={canonical_step(flat)}")
                continue
            rec = parse_json_record(obj, seg.name)
            if rec is not None:
                data.merge(rec)
                n += 1
    return n


def ingest_log(path: str, data: DashboardData, seg: Segment, max_log_lines: int = 0) -> int:
    n = 0
    latest_seen_step = -1
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        # For live monitoring, bounded log parsing must keep the newest lines.
        # Reading the first N lines would miss the latest OOM/recovery events.
        lines: Iterable[str] = deque(f, maxlen=max_log_lines) if max_log_lines > 0 else f
        for line in lines:
            line = line.rstrip("\n")
            meta = parse_meta_log(line)
            if meta:
                data.meta_lines.append(f"{seg.name}: {meta}")
                if any(t in line for t in ("BAD_STEP", "Traceback", "RuntimeError", "CUDA out of memory")):
                    data.alert_lines.append(f"{seg.name}: {line[:400]}")
            oom = parse_oom_event(line, seg.name)
            if oom is not None:
                if append_unique_event(data.oom_events, oom, ["segment", "rank", "global_step", "batch_ids"]):
                    oid = oom.get("primary_id", oom.get("batch_ids", "unknown"))
                    data.alert_lines.append(
                        f"{seg.name}: OOM step={oom.get('global_step', 'NA')} ids={oid} "
                        f"request={fmt_mb(oom.get('request_mb'))} peak_reserved={fmt_mb(oom.get('mem_peak_reserved_mb'))}"
                    )
            excl = parse_exclude_event(line, seg.name)
            if excl is not None:
                append_unique_event(data.exclude_events, excl, ["segment", "removed", "before", "after", "ids"])
            ds = parse_dataset_event(line, seg.name)
            if ds is not None:
                append_unique_event(data.dataset_events, ds, ["segment", "raw_total_samples", "curated_n_samples", "auto_steps_per_epoch"])
            ck = parse_checkpoint_event(line, seg.name)
            if ck is not None:
                append_unique_event(data.checkpoint_events, ck, ["segment", "kind", "global_step", "path", "completed_steps_in_epoch"])
                ck_step = canonical_step(ck)
                if ck_step >= 0:
                    latest_seen_step = max(latest_seen_step, ck_step)
            rec = parse_step_log(line, seg.name)
            if rec is not None:
                data.merge(rec)
                rec_step = canonical_step(rec)
                if rec_step >= 0:
                    latest_seen_step = max(latest_seen_step, rec_step)
                n += 1
            summ = parse_summary_log(line, seg.name, latest_seen_step)
            if summ is not None:
                data.epoch_rows.append(summ)
                n += 1
            diag = parse_generic_diag(line, seg.name)
            if diag is not None:
                data.merge(diag)
                diag_step = canonical_step(diag)
                if diag_step >= 0:
                    latest_seen_step = max(latest_seen_step, diag_step)
                n += 1
    return n


def sample_points(points: List[Dict[str, Any]], max_points: int) -> List[Dict[str, Any]]:
    if max_points <= 0 or len(points) <= max_points:
        return points
    if np is not None:
        idx = np.linspace(0, len(points) - 1, max_points).round().astype(int).tolist()
    else:
        step = max(1, len(points) // max_points)
        idx = list(range(0, len(points), step))[:max_points]
    return [points[i] for i in sorted(set(idx))]


def _merge_epoch_row_prefer_new(old: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    """Merge duplicate epoch summaries, preferring the later/more complete row."""
    old_step = canonical_step(old)
    new_step = canonical_step(new)
    if new_step >= old_step:
        base = dict(new)
        fill = old
    else:
        base = dict(old)
        fill = new
    for k, v in fill.items():
        if v is None:
            continue
        old_v = base.get(k)
        old_missing = k not in base or old_v in ("", None) or is_bad(to_float(old_v, NAN))
        if old_missing:
            base[k] = v
    assign_aliases(base)
    return base


def dedupe_epoch_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep one complete epoch-summary record per segment/epoch.

    Older dashboard versions grouped by (segment, epoch, global_step).  That made
    resumed runs produce several points for the same epoch, so matplotlib joined
    unrelated rows and the epoch plot looked like a zig-zag.  For progress
    curves, one completed epoch should be one point.
    """
    merged: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for row in rows:
        epoch = to_int(row.get("epoch", row.get("summary_epoch")), -1)
        key = (str(row.get("_segment", "")), epoch)
        row = dict(row)
        assign_aliases(row)
        old = merged.get(key)
        if old is None:
            merged[key] = row
            continue
        merged[key] = _merge_epoch_row_prefer_new(old, row)
    out = list(merged.values())
    out.sort(key=lambda r: (str(r.get("_segment", "")), to_int(r.get("epoch", r.get("summary_epoch")), -1)))
    for r in out:
        assign_aliases(r)
    return out


def infer_run_state(points: Sequence[Dict[str, Any]], meta_lines: Sequence[str]) -> Dict[str, Any]:
    latest = points[-1] if points else {}
    coflow_used_any = any(to_float(r.get("coflow_active"), 0.0) > 0 for r in points)
    coflow_used_latest = to_float(latest.get("coflow_active"), 0.0) > 0
    coflow_target_current_geom_any = any(to_float(r.get("coflow_tor_target_current_geom"), 0.0) > 0 for r in points)
    coflow_target_current_geom_latest = to_float(latest.get("coflow_tor_target_current_geom"), 0.0) > 0
    static_used_any = any(to_float(r.get("static_active"), 0.0) > 0 for r in points)
    static_used_latest = to_float(latest.get("static_active"), 0.0) > 0
    static_labels_any = any(to_float(r.get("static_labels_available"), 0.0) > 0 for r in points)
    static_labels_latest = to_float(latest.get("static_labels_available"), 0.0) > 0
    hard_refine_mean = mean(r.get("hard_refine_frac") for r in points)
    refine_mean = mean(r.get("refine_frac") for r in points)
    rdkit_valid_mean = mean(r.get("rdkit_rdkit_valid_frac") for r in points)
    done = any("[DONE]" in m for m in meta_lines[-50:])
    return {
        "coflow_used_any": coflow_used_any,
        "coflow_used_latest": coflow_used_latest,
        "coflow_target_current_geom_any": coflow_target_current_geom_any,
        "coflow_target_current_geom_latest": coflow_target_current_geom_latest,
        "static_used_any": static_used_any,
        "static_used_latest": static_used_latest,
        "static_labels_any": static_labels_any,
        "static_labels_latest": static_labels_latest,
        "hard_refine_mean": hard_refine_mean,
        "refine_mean": refine_mean,
        "rdkit_valid_mean": rdkit_valid_mean,
        "done": done,
    }


def load_data(outdirs: List[str], auto_sort: bool, max_log_lines: int, max_points: int) -> DashboardData:
    segs = [scan_segment(p) for p in outdirs]
    if auto_sort:
        segs.sort(key=lambda s: s.name)
    data = DashboardData()
    for seg in segs:
        seg.n_metrics = ingest_jsonl(seg.metrics, data, seg)
        seg.n_detail = ingest_jsonl(seg.detail, data, seg)
        for lp in seg.logs:
            seg.n_log_records += ingest_log(lp, data, seg, max_log_lines=max_log_lines)
        data.segments.append(seg)
        log(f"[INGEST] {seg.name}: metrics={seg.n_metrics} detail={seg.n_detail} log_records={seg.n_log_records}")
    pts = data.sorted_points()
    if max_points > 0 and len(pts) > max_points:
        sampled = sample_points(pts, max_points)
        data.points = {canonical_step(r): r for r in sampled}
        data.order = sorted(data.points)
    data.epoch_rows = dedupe_epoch_rows(data.epoch_rows)
    enrich_points(data.sorted_points())
    data.inferred = infer_run_state(data.sorted_points(), data.meta_lines)
    return data


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------


def setup_matplotlib() -> None:
    if matplotlib is None or plt is None:
        raise RuntimeError("matplotlib is required")
    plt.rcParams.update({
        "axes.grid": True,
        "grid.alpha": 0.22,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
        "figure.autolayout": False,
    })


PLOT_LABELS = {
    "step_loss": "step",
    "avg_loss": "avg",
    "recent_avg_loss": "recent",
    "loss_t": "trans",
    "loss_r": "rot",
    "loss_th": "torsion",
    "loss_torsion_amp": "tor amp loss",
    "loss_torsion_sign": "tor sign loss",
    "cos_t": "cos trans",
    "cos_r": "cos rot",
    "cos_th": "cos tor",
    "rel_t_err": "rel trans",
    "rel_r_err": "rel rot",
    "rel_th_err": "rel tor",
    "torsion_target_abs": "target abs",
    "torsion_pred_abs": "pred abs",
    "torsion_amp_ratio": "amp ratio",
    "torsion_pred_target_ratio": "pred/target",
    "torsion_sign_acc": "sign acc",
    "torsion_dir_5_10deg_sign_acc": "5-10 deg",
    "torsion_dir_10_30deg_sign_acc": "10-30 deg",
    "torsion_dir_ge30deg_sign_acc": ">=30 deg",
    "grad_norm_strict_se3_torsion_head": "strict tor grad",
    "lr_strict_se3_torsion_head": "strict tor lr",
    "torsion_valid_n": "valid n",
    "torsion_hard_n": "hard n",
    "torsion_rdkit_n": "rdkit n",
    "torsion_active": "active",
    "torsion_underamp075": "under 0.75",
    "rdkit_rdkit_valid_frac": "valid frac",
    "rdkit_zero_bias": "zero bias",
    "loss_coflow": "coflow loss",
    "coflow_used": "coflow used",
    "coflow_active": "coflow active",
    "coflow_lig_tor": "cf lig tor",
    "coflow_chi": "cf chi",
    "coflow_tor_target_current_geom": "current geom",
    "coflow_tor_sidecar_geom_mae": "sidecar mae",
    "coflow_tor_sidecar_geom_sign": "sidecar sign",
    "dof_global_scale": "global",
    "dof_local_scale": "local",
    "dof_coflow_scale": "coflow",
    "dof_cb_scale": "CB",
    "dof_refine_scale": "refine",
    "dof_hard_refine_scale": "hard refine",
    "eff_p_refine": "eff p_refine",
    "eff_w_fullres_res_tr": "w full tr",
    "eff_w_fullres_res_rot": "w full rot",
    "eff_w_fullres_chi": "w full chi",
    "eff_w_coflow_endpoint": "w cf endpoint",
    "eff_w_coflow_lig_tor": "w cf lig tor",
    "eff_w_coflow_lig_tor_adjusted": "w cf tor adj",
    "coflow_lig_tor_teacher_scale": "cf tor scale",
    "eff_w_coflow_res_tr": "w cf res tr",
    "eff_w_coflow_res_rot": "w cf res rot",
    "eff_w_coflow_chi": "w cf chi",
    "eff_cb_coflow_fusion_alpha": "CB alpha",
    "loss_fullres_res_tr": "full tr loss",
    "loss_fullres_res_rot": "full rot loss",
    "loss_fullres_chi": "full chi loss",
    "fullres_res_tr_target_abs": "full tr tgt",
    "fullres_res_tr_pred_abs": "full tr pred",
    "fullres_res_rot_target_abs": "full rot tgt",
    "fullres_res_rot_pred_abs": "full rot pred",
    "fullres_chi_target_abs": "full chi tgt",
    "fullres_chi_pred_abs": "full chi pred",
    "fullres_chi_valid_fallback_from_target": "chi valid fallback",
    "coflow_allres_chi": "cf all chi loss",
    "coflow_allres_chi_target_abs": "cf all chi tgt",
    "coflow_allres_chi_pred_abs": "cf all chi pred",
    "res_response_coeff": "frame coeff",
    "chi_response_coeff": "local chi coeff",
    "res_chi_response_coeff": "all chi coeff",
    "fm_protein_path_shift_abs": "FM prot x_t shift",
    "fm_protein_path_target_abs": "FM prot tr tgt",
    "fm_protein_path_rot_target_abs": "FM prot rot tgt",
    "allres_chi_update_abs_mean": "all chi pred",
    "allres_chi_gate_all_mean": "legacy all-chi compat",
    "cb_coflow_bridge_alpha": "CB alpha used",
    "cb_coflow_bridge_shift_abs": "CB shift",
    "cb_coflow_bridge_res_n": "CB residues",
    "static_active": "static active",
    "loss_static_center": "static center",
    "loss_static_rank": "static rank",
    "loss_static_pocket": "static pocket",
    "loss_static_distance": "static dist",
    "static_labels_available": "labels avail",
    "static_pocket_pos_frac": "pocket pos frac",
    "static_broad_pair_pos_frac": "broad pos frac",
    "static_refined_pair_pos_frac": "refined pos frac",
    "static_refined_edge_coverage": "edge coverage",
    "static_route_pocket_res_recall20": "route residue recall@20",
    "static_sparse_contact_precision_4p5": "sparse contact precision",
    "static_sparse_contact_recall_4p5": "sparse contact recall",
    "static_sparse_near_recall_6A": "sparse near recall 6A",
    "static_sparse_near_recall_8A": "sparse near recall 8A",
    "static_global_distance_expected_mae": "global expected-distance MAE",
    "static_sparse_distance_expected_mae": "sparse expected-distance MAE",
    "static_recycle_edge_count": "recycle edges",
    "static_recycle_z_lr_delta_norm": "recycle delta",
    "static_recycle_edge_jaccard": "edge jaccard",
    "grad_norm_static_trunk": "static grad",
    "grad_norm_static_trunk_module": "trunk grad",
    "grad_norm_static_fusion": "fusion grad",
    "refine_frac": "refine",
    "hard_refine_frac": "hard refine",
    "nl_mean": "noise",
    "t_mean": "t",
    "oom_skip": "oom skip",
    "cat_skip": "cat skip",
}


def label_for(key: str) -> str:
    return PLOT_LABELS.get(key, key)


def series(
    points: Sequence[Dict[str, Any]],
    key: str,
    *,
    x_key: str = "global_step",
    zero_as_nan: bool = False,
    log1p: bool = False,
) -> Tuple[List[float], List[float]]:
    xs: List[float] = []
    ys: List[float] = []
    for r in points:
        y = to_float(r.get(key), NAN)
        if is_bad(y):
            continue
        if zero_as_nan and abs(y) <= ACTIVE_EPS:
            continue
        if log1p:
            y = math.log1p(max(0.0, y))
        if x_key == "global_step":
            x = float(canonical_step(r))
        elif x_key == "epoch":
            x = to_float(r.get("epoch", r.get("summary_epoch")), NAN)
        elif x_key == "index":
            x = float(len(xs))
        else:
            x = to_float(r.get(x_key), NAN)
        if is_bad(x) or (x_key == "global_step" and x < 0):
            continue
        xs.append(x)
        ys.append(y)
    return xs, ys


def _compact_step_label(x: float) -> str:
    if is_bad(x):
        return ""
    ax = abs(x)
    if ax >= 1_000_000:
        return f"{x / 1_000_000.0:.2f}M"
    if ax >= 10_000:
        return f"{x / 1000.0:.0f}k"
    if ax >= 1000:
        return f"{x / 1000.0:.1f}k"
    return f"{x:.0f}"


def configure_x_axis(ax, xs: Sequence[float], x_key: str, x_label: str) -> None:
    ax.set_xlabel(x_label)
    if MaxNLocator is not None:
        try:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=x_key in {"global_step", "epoch"}))
        except Exception:
            pass
    if x_key == "global_step" and FuncFormatter is not None:
        try:
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: _compact_step_label(v)))
        except Exception:
            pass
    elif x_key == "epoch" and FuncFormatter is not None:
        try:
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:.0f}"))
        except Exception:
            pass
    try:
        span = (max(xs) - min(xs)) if xs else 0.0
        rotate = 25 if (x_key == "global_step" and span >= 50_000) else 0
        ax.tick_params(axis="x", labelrotation=rotate, labelsize=8)
        ax.margins(x=0.01)
    except Exception:
        pass


def finite_required(rec: Dict[str, Any], required_keys: Sequence[str]) -> bool:
    for k in required_keys:
        if is_bad(to_float(rec.get(k), NAN)):
            return False
    return True


def latest_valid(points: Sequence[Dict[str, Any]], required_keys: Sequence[str], active_key: Optional[str] = None) -> Dict[str, Any]:
    for r in reversed(points):
        if active_key is not None and to_float(r.get(active_key), 0.0) <= 0.0:
            continue
        if finite_required(r, required_keys):
            return r
    return {}


def valid_window(points: Sequence[Dict[str, Any]], required_keys: Sequence[str], active_key: Optional[str] = None, n: int = 120) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for r in reversed(points):
        if active_key is not None and to_float(r.get(active_key), 0.0) <= 0.0:
            continue
        if finite_required(r, required_keys):
            rows.append(r)
        if len(rows) >= max(1, int(n)):
            break
    return list(reversed(rows))


def event_ids(event: Dict[str, Any]) -> List[str]:
    vals: List[str] = []
    for k in ("batch_ids", "ids", "primary_id"):
        raw = str(event.get(k, "")).strip()
        if not raw or raw.lower() in {"none", "nan", "na"}:
            continue
        raw = raw.strip("[]")
        for part in raw.split(","):
            v = part.strip().strip("'\"")
            if v and v not in vals:
                vals.append(v)
    return vals


def all_excluded_ids(data: "DashboardData") -> List[str]:
    ids: List[str] = []
    for ev in data.exclude_events:
        for v in event_ids(ev):
            if v not in ids:
                ids.append(v)
    return ids


def latest_checkpoint_event(data: "DashboardData") -> Dict[str, Any]:
    for ev in reversed(data.checkpoint_events):
        if ev.get("path"):
            return ev
    return data.checkpoint_events[-1] if data.checkpoint_events else {}


def latest_resume_context(data: "DashboardData") -> Dict[str, Any]:
    """Best-effort pairing of [RESUME] and [RESUME_EXACT] lines.

    Trainer logs emit resume source/global_step and exact completed-steps on
    separate lines. Pairing them lets progress cards avoid the wrong
    global_step % steps_per_epoch estimate after a resumed run.
    """
    ctx: Dict[str, Any] = {}
    for ev in data.checkpoint_events:
        if ev.get("kind") != "resume":
            continue
        if ev.get("path"):
            ctx["path"] = ev.get("path")
        for k in ("global_step", "start_epoch", "epoch", "completed_steps_in_epoch", "steps_per_epoch"):
            v = to_int(ev.get(k), -1)
            if v >= 0:
                ctx[k] = v
    return ctx


def infer_steps_per_epoch(data: "DashboardData", points: Sequence[Dict[str, Any]]) -> int:
    for ev in reversed(data.dataset_events):
        for k in ("auto_steps_per_epoch", "steps_per_epoch"):
            v = to_int(ev.get(k), -1)
            if v > 0:
                return v
    for ev in reversed(data.checkpoint_events):
        v = to_int(ev.get("steps_per_epoch"), -1)
        if v > 0:
            return v
        completed = to_int(ev.get("completed_steps_in_epoch"), -1)
        remaining = to_int(ev.get("remaining_steps", ev.get("remaining_batches")), -1)
        if completed >= 0 and remaining >= 0:
            return int(completed + remaining)
    for r in reversed(points):
        v = to_int(r.get("steps_per_epoch"), -1)
        if v > 0:
            return v
    return -1


def infer_epoch_progress(points: Sequence[Dict[str, Any]], data: "DashboardData") -> Dict[str, Any]:
    lt = latest(points)
    latest_step = canonical_step(lt) if lt else -1
    latest_epoch = to_int(lt.get("epoch"), -1) if lt else -1
    steps_per_epoch = infer_steps_per_epoch(data, points)
    step_in_epoch = -1
    if lt:
        for k in ("epoch_progress_completed_steps", "completed_steps_in_epoch", "step_in_epoch", "start_step_in_epoch"):
            step_in_epoch = to_int(lt.get(k), -1)
            if step_in_epoch >= 0:
                break
    if step_in_epoch < 0 and latest_step >= 0:
        resume_ctx = latest_resume_context(data)
        resume_global = to_int(resume_ctx.get("global_step"), -1)
        resume_completed = to_int(resume_ctx.get("completed_steps_in_epoch"), -1)
        if resume_global >= 0 and resume_completed >= 0 and latest_step >= resume_global:
            step_in_epoch = resume_completed + (latest_step - resume_global)
    if step_in_epoch < 0 and steps_per_epoch > 0 and latest_step >= 0:
        step_in_epoch = latest_step % steps_per_epoch
    if steps_per_epoch > 0 and step_in_epoch >= 0:
        step_in_epoch = max(0, min(int(step_in_epoch), int(steps_per_epoch)))
    remaining = max(0, steps_per_epoch - step_in_epoch) if steps_per_epoch > 0 and step_in_epoch >= 0 else -1
    return {
        "latest_step": latest_step,
        "latest_epoch": latest_epoch,
        "steps_per_epoch": steps_per_epoch,
        "estimated_step_in_epoch": step_in_epoch,
        "remaining_steps_to_epoch_summary": remaining,
        "completed_epoch_rows": len(data.epoch_rows),
    }


def classify_oom_recovery(points: Sequence[Dict[str, Any]], data: "DashboardData") -> Tuple[str, Dict[str, Any]]:
    if not data.oom_events:
        return "none", {}
    latest_step = max([canonical_step(p) for p in points if canonical_step(p) >= 0] or [-1])
    last_oom = max(data.oom_events, key=lambda ev: to_int(ev.get("global_step"), -1))
    last_oom_step = to_int(last_oom.get("global_step"), -1)
    last_ids = event_ids(last_oom)
    excluded_ids = all_excluded_ids(data)
    ids_excluded = bool(last_ids) and all(x in excluded_ids for x in last_ids)
    later_step = latest_step > last_oom_step >= 0
    has_later_resume_or_ckpt = any(to_int(ev.get("global_step"), -1) >= last_oom_step for ev in data.checkpoint_events)
    has_later_resume_exact = any(
        ev.get("kind") == "resume"
        and to_int(ev.get("completed_steps_in_epoch"), -1) >= 0
        and to_int(ev.get("global_step"), -1) < 0
        for ev in data.checkpoint_events
    )
    info = {
        "latest_step": latest_step,
        "last_oom_step": last_oom_step,
        "last_oom_id": ",".join(last_ids) if last_ids else str(last_oom.get("primary_id", "unknown")),
        "excluded_ids": ",".join(excluded_ids) if excluded_ids else "none",
        "ids_excluded": ids_excluded,
        "later_step": later_step,
        "has_later_resume_or_ckpt": has_later_resume_or_ckpt,
        "has_later_resume_exact": has_later_resume_exact,
    }
    if later_step and ids_excluded:
        return "recovered_oom", info
    if later_step and not last_ids and (has_later_resume_or_ckpt or has_later_resume_exact):
        return "unknown_oom", info
    if later_step:
        return "unknown_oom", info
    return "active_or_terminal_oom", info


def classify_fm_torsion(stats: Dict[str, Any]) -> Tuple[str, List[str]]:
    amp = to_float(stats.get("torsion_amp_ratio", stats.get("amp_ratio_mean")), NAN)
    sign = to_float(stats.get("torsion_sign_acc", stats.get("sign_acc_mean")), NAN)
    cos = to_float(stats.get("cos_th", stats.get("cos_th_mean")), NAN)
    warnings: List[str] = []
    if not is_bad(amp) and amp < 0.35:
        warnings.append("FM torsion amp_ratio < 0.35")
    if not is_bad(sign) and sign < 0.45:
        warnings.append("FM torsion sign_acc < 0.45")
    if not is_bad(cos) and cos < 0.0:
        warnings.append("FM torsion cos_th < 0")
    if (not is_bad(amp) and amp < 0.25) and (not is_bad(sign) and sign < 0.40):
        return "fail_like", warnings
    if warnings:
        return "warn", warnings
    return "ok", warnings


def classify_coflow_current_geom(latest_cf: Dict[str, Any]) -> Tuple[str, List[str]]:
    if not latest_cf:
        return "missing", ["No recent CoFlow torsion detail point"]
    current_geom = to_float(latest_cf.get("coflow_tor_target_current_geom"), 0.0)
    if current_geom <= 0.0:
        return "warn", ["CoFlow torsion target_current_geom not observed"]
    target_abs = to_float(latest_cf.get("coflow_tor_target_abs"), NAN)
    if not is_bad(target_abs) and target_abs < 1e-6:
        return "warn", ["CoFlow torsion target_abs near zero"]
    return "ok", []


def classify_fm_coflow_conflict(stats: Dict[str, Any]) -> Tuple[str, List[str]]:
    conflict = to_float(stats.get("align_fm_cf_tor_conflict_frac"), NAN)
    cos = to_float(stats.get("align_fm_cf_tor_cos"), NAN)
    sign = to_float(stats.get("align_fm_cf_tor_sign_agree"), NAN)
    warnings: List[str] = []
    if not is_bad(conflict) and conflict > 0.55:
        warnings.append("FM/CoFlow torsion conflict_frac > 0.55")
    if not is_bad(cos) and cos < -0.05:
        warnings.append("FM/CoFlow torsion cos < -0.05")
    if not is_bad(sign) and sign < 0.45:
        warnings.append("FM/CoFlow sign_agree < 0.45")
    if warnings:
        return "warn", warnings
    return "ok", []


def plot_lines(
    ax,
    points: Sequence[Dict[str, Any]],
    keys: Sequence[str],
    title: str,
    ylabel: str = "",
    smooth_window: int = 1,
    hline0: bool = False,
    *,
    active_key: Optional[str] = None,
    ylim: Optional[Tuple[float, float]] = None,
    legend_cols: int = 1,
    zero_as_nan_keys: Sequence[str] = (),
    log1p_keys: Sequence[str] = (),
    y_clip: Optional[Tuple[Optional[float], Optional[float]]] = None,
    raw_alpha: float = 0.18,
    x_key: str = "global_step",
    x_label: Optional[str] = None,
) -> None:
    plotted = False
    plot_points = [r for r in points if to_float(r.get(active_key), 0.0) > 0.0] if active_key else list(points)
    all_x: List[float] = []
    zero_set = set(zero_as_nan_keys)
    log_set = set(log1p_keys)
    for k in keys:
        xs, ys = series(
            plot_points,
            k,
            x_key=x_key,
            zero_as_nan=k in zero_set,
            log1p=k in log_set,
        )
        if not xs:
            continue
        all_x.extend(xs)
        vals = list(ys)
        if y_clip is not None:
            lo, hi = y_clip
            vals = [max(lo, y) if lo is not None else y for y in vals]
            vals = [min(hi, y) if hi is not None else y for y in vals]
        if smooth_window and int(smooth_window) > 1 and len(xs) > 3:
            ax.plot(xs, vals, alpha=raw_alpha, linewidth=0.7)
            ax.plot(xs, smooth(vals, smooth_window), label=f"{label_for(k)} EMA", linewidth=1.8)
        else:
            ax.plot(xs, vals, label=label_for(k), linewidth=1.6)
        plotted = True
    if hline0:
        ax.axhline(0.0, linewidth=0.8, alpha=0.5)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_title(title)
    configure_x_axis(ax, all_x, x_key, x_label or x_key)
    if ylabel:
        ax.set_ylabel(ylabel)
    if plotted:
        ax.legend(fontsize=7, ncol=max(1, int(legend_cols)), frameon=False, loc="best")
    else:
        if active_key and not plot_points:
            msg = f"No active rows\nactive_key={active_key}"
        else:
            msg = "No finite values\n" + ", ".join(keys[:5])
            if len(keys) > 5:
                msg += f"\n+{len(keys) - 5} more"
        ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes, fontsize=8)


def plot_table(ax, rows: Sequence[Tuple[str, Any]], title: str, nd: int = 5) -> None:
    ax.axis("off")
    ax.set_title(title, loc="left")
    text = "\n".join(f"{k:<28} {fmt_cell(v, nd)}" for k, v in rows) if rows else "No data"
    ax.text(0.01, 0.98, text, va="top", family="monospace", fontsize=8.5, linespacing=1.25)


def plot_text(ax, text: str, title: str, fontsize: int = 7) -> None:
    ax.axis("off")
    ax.set_title(title, loc="left")
    # PNG is for compact judgment, not long logs. Keep text bounded and readable.
    ax.text(0.01, 0.98, text[:2400], va="top", family="monospace", fontsize=fontsize, linespacing=1.18)


def format_event_rows(events: Sequence[Dict[str, Any]], keys: Sequence[str], max_rows: int = 12) -> str:
    if not events:
        return "No events"
    recent = list(events[-max_rows:])
    header = " | ".join(keys)
    lines = [header, "-" * min(120, len(header) + 8)]
    for ev in recent:
        vals = []
        for k in keys:
            v = ev.get(k, "")
            if k.endswith("_mb"):
                vals.append(fmt_mb(v))
            elif isinstance(v, float):
                vals.append(fmt(v, 2))
            else:
                vals.append(str(v)[:42])
        lines.append(" | ".join(vals))
    if len(events) > max_rows:
        lines.append(f"... total={len(events)}")
    return "\n".join(lines)


def compact_event_ids(events: Sequence[Dict[str, Any]], key: str = "primary_id", max_ids: int = 12) -> str:
    ids: List[str] = []
    for ev in events:
        val = str(ev.get(key, "")).strip()
        if val and val not in ids:
            ids.append(val)
    if not ids:
        return "none"
    suffix = "" if len(ids) <= max_ids else f", ... total={len(ids)}"
    return ", ".join(ids[:max_ids]) + suffix


def make_fig(nr: int, nc: int, figsize: Tuple[float, float], title: str):
    fig, axes = plt.subplots(nr, nc, figsize=figsize)
    axes_list = [axes] if nr * nc == 1 else list(axes.ravel())
    fig.suptitle(title, fontsize=14, fontweight="bold")
    return fig, axes_list


def savefig(fig, path: str, dpi: int) -> None:
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def latest(points: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return points[-1] if points else {}


def active_points(points: Sequence[Dict[str, Any]], active_key: str) -> List[Dict[str, Any]]:
    return [r for r in points if to_float(r.get(active_key), 0.0) > 0.0]


def latest_active(points: Sequence[Dict[str, Any]], active_key: str) -> Dict[str, Any]:
    for r in reversed(points):
        if to_float(r.get(active_key), 0.0) > 0.0:
            return r
    return {}


def last_active_window(points: Sequence[Dict[str, Any]], active_key: str, window: int) -> List[Dict[str, Any]]:
    active = active_points(points, active_key)
    if not active:
        return []
    return active[-max(1, min(int(window), len(active))):]


def window_rows(points: Sequence[Dict[str, Any]], key: str, window: int) -> Tuple[float, float, float]:
    if not points:
        return NAN, NAN, NAN
    w = max(1, min(window, len(points)))
    a = mean(r.get(key) for r in points[:w])
    b = mean(r.get(key) for r in points[-w:])
    d = b - a if not is_bad(a) and not is_bad(b) else NAN
    return a, b, d


def draw_overview(save_dir: str, points: Sequence[Dict[str, Any]], data: DashboardData, args, health: Dict[str, Any]) -> None:
    fig, ax = make_fig(3, 2, parse_figsize(args.figsize_overview, (21, 13)), f"00 Overview - {VERSION}")
    plot_lines(ax[0], points, ["step_loss", "avg_loss", "recent_avg_loss"], "Total loss (raw + EMA)", "loss", args.smooth_window)
    plot_lines(ax[1], points, ["loss_t", "loss_r", "loss_th", "loss_torsion_amp", "loss_torsion_sign"], "FM loss terms", "loss", args.smooth_window, legend_cols=2)
    plot_lines(ax[2], points, ["cos_t", "cos_r", "cos_th"], "Direction cosines", "cos", args.smooth_window, hline0=True, ylim=(-1.05, 1.05))
    ax[2].axhline(0.5, linestyle=":", linewidth=0.9, alpha=0.55)
    plot_lines(ax[3], points, ["rel_t_err", "rel_r_err", "rel_th_err"], "Relative errors (clipped for readability)", "rel err", args.smooth_window, y_clip=(0.0, 5.0))
    plot_lines(ax[4], points, ["torsion_active", "rdkit_torsion_active", "coflow_active", "static_active"], "Activity flags / recent coverage", "0/1", args.smooth_window, ylim=(-0.05, 1.05), legend_cols=2)
    lt = latest(points)
    at = latest_valid(
        points,
        ["torsion_target_abs", "torsion_pred_abs", "torsion_amp_ratio", "torsion_sign_acc", "cos_th"],
        active_key="torsion_active",
    )
    acf = latest_valid(
        points,
        ["coflow_tor_target_abs", "coflow_tor_pred_abs", "coflow_tor_target_current_geom"],
        active_key="coflow_active",
    )
    progress = infer_epoch_progress(points, data)
    oom = health.get("oom_recovery", {}) or {}
    fm_cls, _ = classify_fm_torsion(at if at else health.get("last_window", {}))
    cf_cls, _ = classify_coflow_current_geom(acf)
    rows = [
        ("status", health.get("status", "NA")),
        ("stage", health.get("stage", args.stage)),
        ("latest_step", canonical_step(lt) if lt else NAN),
        ("latest_epoch", progress.get("latest_epoch")),
        ("steps_per_epoch", progress.get("steps_per_epoch")),
        ("epoch_rows", progress.get("completed_epoch_rows")),
        ("raw recent avg", lt.get("recent_avg_loss") if lt else NAN),
        ("FM tor cls", fm_cls),
        ("FM tor detail step", canonical_step(at) if at else NAN),
        ("FM target abs", at.get("torsion_target_abs")),
        ("FM pred abs", at.get("torsion_pred_abs")),
        ("FM amp ratio", at.get("torsion_amp_ratio")),
        ("FM sign acc", at.get("torsion_sign_acc")),
        ("FM cos_th", at.get("cos_th")),
        ("CoFlow cls", cf_cls),
        ("CoFlow detail step", canonical_step(acf) if acf else NAN),
        ("CoFlow current_geom", acf.get("coflow_tor_target_current_geom")),
        ("CoFlow target abs", acf.get("coflow_tor_target_abs")),
        ("CoFlow pred abs", acf.get("coflow_tor_pred_abs")),
        ("Static active", lt.get("static_active") if lt else NAN),
        ("Static labels", lt.get("static_labels_available") if lt else NAN),
        ("Static grad", lt.get("grad_norm_static_trunk") if lt else NAN),
        ("OOM state", health.get("oom_state", "none")),
        ("last OOM step", oom.get("last_oom_step", "NA")),
        ("last OOM id", oom.get("last_oom_id", "NA")),
        ("excluded ids", oom.get("excluded_ids", "none")),
        ("done", 1 if data.inferred.get("done") else 0),
    ]
    plot_table(ax[5], rows, "Run Snapshot / latest valid diagnostics")
    savefig(fig, os.path.join(save_dir, "dashboard_00_overview.png"), args.dpi)


def draw_fm_pose(save_dir: str, points: Sequence[Dict[str, Any]], args) -> None:
    fig, ax = make_fig(3, 2, parse_figsize(args.figsize_diagnostics, (21, 13)), "01 FM pose field: global + local")
    plot_lines(ax[0], points, ["loss_t", "loss_r", "loss_th"], "Unweighted FM losses", "loss", args.smooth_window)
    plot_lines(ax[1], points, ["wt_t", "wt_r", "wt_th", "wt_torsion_amp", "wt_torsion_sign"], "Weighted FM contributions", "weighted loss", args.smooth_window)
    plot_lines(ax[2], points, ["cos_t", "cos_r", "cos_th"], "Direction cosines", "cos", args.smooth_window, hline0=True)
    plot_lines(ax[3], points, ["rel_t_err", "rel_r_err", "rel_th_err"], "Relative errors", "rel err", args.smooth_window)
    plot_lines(ax[4], points, ["refine_frac", "hard_refine_frac", "nl_mean", "t_mean"], "State distribution / refine routing", "", args.smooth_window)
    plot_lines(ax[5], points, ["loss_bond_angle", "loss_bond_rot", "loss_energy_clash", "loss_energy_total"], "Geometry/energy monitors", "loss", args.smooth_window)
    savefig(fig, os.path.join(save_dir, "dashboard_01_fm_pose.png"), args.dpi)


def draw_torsion(save_dir: str, points: Sequence[Dict[str, Any]], args) -> None:
    fig, ax = make_fig(4, 2, parse_figsize(args.figsize_torsion, (22, 16)), "02 Ligand torsion alive / weakness dashboard")
    plot_lines(ax[0], points, ["torsion_target_abs", "torsion_pred_abs"], "FM torsion abs (active-only)", "rad", args.smooth_window, active_key="torsion_active")
    plot_lines(ax[1], points, ["torsion_amp_ratio", "torsion_pred_target_ratio", "torsion_sign_acc", "cos_th"], "FM torsion direction/amplitude (active-only)", "", args.smooth_window, hline0=True, active_key="torsion_active", ylim=(-0.20, 1.30), legend_cols=2)
    ax[1].axhline(0.35, linestyle="--", linewidth=0.9, alpha=0.6)
    ax[1].axhline(0.45, linestyle=":", linewidth=0.9, alpha=0.6)
    plot_lines(ax[2], points, ["rel_th_err", "loss_th", "loss_torsion_amp", "loss_torsion_sign"], "FM torsion loss/rel error (active-only, rel clipped)", "", args.smooth_window, active_key="torsion_active", legend_cols=2, y_clip=(0.0, 5.0))
    plot_lines(ax[3], points, ["torsion_valid_n", "torsion_hard_n", "torsion_rdkit_n"], "Torsion supervision counts", "count", args.smooth_window, legend_cols=2)
    plot_lines(ax[4], points, ["coflow_tor_target_abs", "coflow_tor_pred_abs", "coflow_tor_wrapped_mae"], "CoFlow torsion terms (CoFlow-active only)", "rad/loss", args.smooth_window, active_key="coflow_active")
    plot_lines(ax[5], points, ["coflow_tor_amp_ratio", "coflow_tor_sign_acc", "coflow_tor_underamp_frac"], "CoFlow torsion amp/sign (CoFlow-active only)", "", args.smooth_window, active_key="coflow_active", ylim=(-0.05, 1.35))
    direction_bucket_keys = [
        "torsion_dir_5_10deg_sign_acc",
        "torsion_dir_10_30deg_sign_acc",
        "torsion_dir_ge30deg_sign_acc",
    ]
    has_direction_buckets = any(
        not is_bad(to_float(point.get(key), NAN))
        for point in points
        for key in direction_bucket_keys
    )
    if has_direction_buckets:
        plot_lines(
            ax[6],
            points,
            direction_bucket_keys,
            "FM torsion sign accuracy by target magnitude",
            "sign accuracy",
            args.smooth_window,
            active_key="torsion_active",
            ylim=(-0.05, 1.05),
            legend_cols=2,
        )
        ax[6].axhline(0.50, linestyle="--", linewidth=0.9, alpha=0.6)
    else:
        plot_lines(ax[6], points, ["coflow_tor_target_current_geom", "coflow_tor_sidecar_geom_mae", "coflow_tor_sidecar_geom_sign"], "CoFlow current_geom flag / sidecar geometry", "", args.smooth_window, active_key="coflow_active", legend_cols=2)
    lt = latest(points)
    at = latest_valid(
        points,
        ["torsion_target_abs", "torsion_pred_abs", "torsion_amp_ratio", "torsion_sign_acc", "cos_th"],
        active_key="torsion_active",
    )
    acf = latest_valid(
        points,
        ["coflow_tor_target_abs", "coflow_tor_pred_abs", "coflow_tor_target_current_geom"],
        active_key="coflow_active",
    )
    win = valid_window(points, ["torsion_amp_ratio", "torsion_sign_acc", "cos_th"], active_key="torsion_active", n=getattr(args, "health_window", 120))
    win_stats = {
        "torsion_amp_ratio": mean(r.get("torsion_amp_ratio") for r in win),
        "torsion_sign_acc": mean(r.get("torsion_sign_acc") for r in win),
        "cos_th": mean(r.get("cos_th") for r in win),
    }
    fm_cls, fm_warn = classify_fm_torsion(win_stats if win else at)
    cf_cls, cf_warn = classify_coflow_current_geom(acf)
    rows = [
        ("raw latest step", canonical_step(lt) if lt else NAN),
        ("FM cls", fm_cls),
        ("FM detail step", canonical_step(at) if at else NAN),
        ("FM target_abs", at.get("torsion_target_abs")),
        ("FM pred_abs", at.get("torsion_pred_abs")),
        ("FM pred/target", at.get("torsion_pred_target_ratio")),
        ("FM amp_ratio", at.get("torsion_amp_ratio")),
        ("FM sign_acc", at.get("torsion_sign_acc")),
        ("FM cos_th", at.get("cos_th")),
        ("FM rel_th", at.get("rel_th_err")),
        ("FM win amp", win_stats.get("torsion_amp_ratio")),
        ("FM win sign", win_stats.get("torsion_sign_acc")),
        ("FM win cos", win_stats.get("cos_th")),
        ("FM sign 5-10 deg", at.get("torsion_dir_5_10deg_sign_acc")),
        ("FM sign 10-30 deg", at.get("torsion_dir_10_30deg_sign_acc")),
        ("FM sign >=30 deg", at.get("torsion_dir_ge30deg_sign_acc")),
        ("strict tor LR", at.get("lr_strict_se3_torsion_head")),
        ("strict tor grad", at.get("grad_norm_strict_se3_torsion_head")),
        ("CoFlow cls", cf_cls),
        ("CF detail step", canonical_step(acf) if acf else NAN),
        ("CF current_geom", acf.get("coflow_tor_target_current_geom")),
        ("CF target_abs", acf.get("coflow_tor_target_abs")),
        ("CF pred_abs", acf.get("coflow_tor_pred_abs")),
        ("warnings", "; ".join(fm_warn + cf_warn) or "none"),
    ]
    plot_table(ax[7], rows, "Latest valid torsion diagnostics")
    savefig(fig, os.path.join(save_dir, "dashboard_02_torsion_alive.png"), args.dpi)


def draw_rdkit(save_dir: str, points: Sequence[Dict[str, Any]], args) -> None:
    fig, ax = make_fig(3, 2, parse_figsize(args.figsize_diagnostics, (21, 13)), "03 RDKit / torsion target repair")
    plot_lines(ax[0], points, ["rdkit_torsion_n", "rdkit_graph_torsion_n", "rdkit_sidecar_torsion_n", "rdkit_schema_matched_torsion_n"], "Schema / count matching", "count", args.smooth_window)
    plot_lines(ax[1], points, ["rdkit_rdkit_valid_n", "rdkit_rdkit_invalid_n", "rdkit_rdkit_valid_frac"], "RDKit valid mask (active-only)", "", args.smooth_window, active_key="rdkit_torsion_active")
    plot_lines(ax[2], points, ["rdkit_bias_l1_mean", "rdkit_bias_l2", "rdkit_bias_l2_per_torsion"], "RDKit target delta magnitude (active-only)", "rad", args.smooth_window, active_key="rdkit_torsion_active")
    plot_lines(ax[3], points, ["rdkit_bias_nonzero_frac", "rdkit_bias_zero_frac", "rdkit_zero_bias", "rdkit_effective_hard"], "Zero-bias and hard routing (active-only)", "", args.smooth_window, active_key="rdkit_torsion_active", ylim=(-0.05, 1.05))
    plot_lines(ax[4], points, ["rdkit_unmatched_graph_torsion_n", "rdkit_unmatched_sidecar_torsion_n", "rdkit_fallback_synthetic", "rdkit_synthetic_fallback_torsion_n"], "Fallback/unmatched monitors", "count", args.smooth_window, active_key="rdkit_torsion_active")
    plot_lines(ax[5], points, ["rdkit_torsion_active", "rdkit_align_ok", "rdkit_has_pool", "rdkit_fallback_or_nopool"], "Alignment / pool state", "", args.smooth_window, ylim=(-0.05, 1.05), legend_cols=2)
    savefig(fig, os.path.join(save_dir, "dashboard_03_rdkit_targets.png"), args.dpi)


def draw_coflow(save_dir: str, points: Sequence[Dict[str, Any]], args) -> None:
    fig, ax = make_fig(4, 2, parse_figsize(args.figsize_coflow, (22, 16)), "04 CoFlow online decoy / current_geom / bridge")
    if not active_points(points, "coflow_active"):
        msg = (
            "CoFlow is not active in the parsed run.\n\n"
            "This is expected for Stage 1 / Stage 1b commands with:\n"
            "  --use_coflow_online_decoy 0\n\n"
            "Use this page again after enabling CoFlow online decoy.\n"
            "Until then, CoFlow target/current_geom plots are intentionally blank."
        )
        plot_text(ax[0], msg, "CoFlow Disabled")
        plot_lines(ax[1], points, ["coflow_active", "coflow_used", "loss_coflow"], "CoFlow activity flags", "", args.smooth_window, ylim=(-0.05, 1.05))
        for a in ax[2:]:
            a.axis("off")
        savefig(fig, os.path.join(save_dir, "dashboard_04_coflow.png"), args.dpi)
        return

    plot_lines(ax[0], points, ["loss_coflow", "coflow_lig_tr", "coflow_lig_rot", "coflow_lig_tor"], "CoFlow ligand losses", "loss", args.smooth_window)
    plot_lines(ax[1], points, ["coflow_res_tr", "coflow_res_rot", "coflow_chi", "coflow_allres_chi", "coflow_stable"], "CoFlow protein / bridge / chi losses", "loss", args.smooth_window, legend_cols=2)
    plot_lines(ax[2], points, ["align_fm_cf_tor_cos", "align_fm_cf_tor_sign_agree", "align_fm_cf_tor_conflict_frac", "coflow_lig_tor_teacher_scale"], "FM vs CoFlow torsion conflict / damping", "cos / frac / scale", args.smooth_window, hline0=True, ylim=(-1.05, 1.05), legend_cols=1)
    ax[2].axhline(0.55, linestyle="--", linewidth=0.9, alpha=0.55)
    plot_lines(ax[3], points, ["align_fm_cf_tor_abs_ratio", "eff_w_coflow_lig_tor", "eff_w_coflow_lig_tor_adjusted"], "FM/CoFlow torsion magnitude and active weight", "ratio / weight", args.smooth_window, y_clip=(0.0, 5.0), legend_cols=1)
    plot_lines(ax[4], points, ["coflow_tor_target_current_geom"], "CoFlow current_geom target mode flag", "0/1", args.smooth_window, active_key="coflow_active", ylim=(-0.05, 1.05))
    plot_lines(ax[5], points, ["coflow_tor_sidecar_geom_mae", "coflow_tor_sidecar_geom_sign"], "Old sidecar-vs-current geometry diagnostics", "MAE/sign", args.smooth_window, active_key="coflow_active")
    plot_lines(ax[6], points, ["state_gate_lig", "state_gate_res", "state_residual_norm", "state_unified_tor", "state_unified_tor_gate", "eff_cb_coflow_fusion_alpha"], "State conditioner / unified head / CB schedule", "", args.smooth_window, legend_cols=2)
    plot_lines(ax[7], points, ["state_grad_state", "state_grad_unified", "state_grad_mech", "grad_norm_allres_chi_head"], "State/unified/full-DOF gradients (log1p)", "log1p grad", args.smooth_window, log1p_keys=["state_grad_state", "state_grad_unified", "state_grad_mech", "grad_norm_allres_chi_head"], legend_cols=2)

    # If forensic rows are present, expose them through summary/CSV; if absent, do not waste a panel on an empty plot.
    if not any(not is_bad(to_float(r.get("forensic_cos"), NAN)) for r in points):
        ax[3].text(0.98, 0.02, "No forensic current-angle records parsed", ha="right", va="bottom", transform=ax[3].transAxes, fontsize=8)
    savefig(fig, os.path.join(save_dir, "dashboard_04_coflow.png"), args.dpi)

def draw_protein(save_dir: str, points: Sequence[Dict[str, Any]], args) -> None:
    fig, ax = make_fig(4, 2, parse_figsize(args.figsize_protein, (22, 16)), "05 Protein chi / frame / local-flex monitors")
    plot_lines(ax[0], points, ["coflow_chi", "chi_base_loss", "chi_legacy_direct_loss", "chi_legacy_raw_loss", "chi_legacy_step_loss"], "Chi losses", "loss", args.smooth_window)
    plot_lines(ax[1], points, ["coflow_chitgt", "coflow_chipred", "chi_target_mean", "chi_pred_mean", "chi_raw_mean", "chi_direct_mean", "chi_res_mean", "allres_chi_update_abs_mean"], "Chi target vs predictions", "rad", args.smooth_window, legend_cols=2)
    plot_lines(ax[2], points, ["coflow_chin", "coflow_chilocal", "coflow_chicand", "coflow_allres_chi_n", "n_active_chi", "n_step_chi"], "Active chi counts", "count", args.smooth_window, legend_cols=2)
    plot_lines(ax[3], points, ["chi_response_coeff", "res_chi_response_coeff", "chi_raw_nz", "chi_direct_nz", "chi_res_nz", "chi_pred_nz"], "Chi response coefficients / nonzero", "", args.smooth_window, legend_cols=2)
    plot_lines(ax[4], points, ["chi_grad_flex", "chi_grad_chidec", "chi_grad_chidirect", "chi_grad_chires", "chi_grad_delta", "chi_grad_resgate", "grad_norm_allres_chi_head"], "Chi/flex gradients", "grad", args.smooth_window, legend_cols=2)
    plot_lines(ax[5], points, ["align_coflow_res_tr_target_abs", "align_coflow_res_rot_target_abs", "align_res_tr_pred_abs", "align_res_rot_pred_abs"], "Residue frame target/pred abs", "", args.smooth_window, legend_cols=2)
    plot_lines(ax[6], points, ["res_response_coeff", "fullres_res_tr_underamp_frac", "fullres_res_rot_underamp_frac"], "Protein response coefficients / under-amplitude", "", args.smooth_window, legend_cols=2)
    plot_lines(ax[7], points, ["flex_ce", "flex_gate", "resp_gate", "n_local_res", "n_local_atoms", "n_local_flex_atoms"], "Local context / flex selection", "", args.smooth_window)
    savefig(fig, os.path.join(save_dir, "dashboard_05_protein_flex.png"), args.dpi)


def draw_full_dof(save_dir: str, points: Sequence[Dict[str, Any]], args) -> None:
    fig, ax = make_fig(4, 2, parse_figsize(getattr(args, "figsize_full_dof", "23,16"), (23, 16)), "08 Full protein DOF / schedule / coarse-fine balance")
    if not points:
        plot_text(ax[0], "No points parsed.", "Full DOF")
        for a in ax[1:]:
            a.axis("off")
        savefig(fig, os.path.join(save_dir, "dashboard_08_full_dof.png"), args.dpi)
        return
    plot_lines(ax[0], points, ["dof_global_scale", "dof_local_scale", "dof_coflow_scale", "dof_cb_scale", "dof_refine_scale", "dof_hard_refine_scale"], "DOF curriculum scales", "scale", args.smooth_window, ylim=(-0.05, 1.05), legend_cols=3)
    plot_lines(ax[1], points, ["eff_w_fullres_res_tr", "eff_w_fullres_res_rot", "eff_w_fullres_chi", "eff_w_coflow_lig_tor_adjusted"], "Effective supervision weights", "weight", args.smooth_window, legend_cols=3)
    plot_lines(ax[2], points, ["fullres_res_tr_target_abs", "fullres_res_tr_pred_abs", "fullres_res_rot_target_abs", "fullres_res_rot_pred_abs", "fm_protein_path_shift_abs"], "FM protein path and full-res frame target vs pred", "abs", args.smooth_window, active_key="full_dof_active", legend_cols=2)
    plot_lines(ax[3], points, ["fullres_chi_target_abs", "fullres_chi_pred_abs", "fullres_chi_underamp_frac", "coflow_allres_chi_target_abs", "coflow_allres_chi_pred_abs", "fullres_chi_valid_fallback_from_target"], "All-residue chi target vs pred / under-amplitude", "rad / fraction", args.smooth_window, active_key="full_dof_active", legend_cols=2)
    plot_lines(ax[4], points, ["res_response_coeff", "fullres_res_tr_underamp_frac", "fullres_res_rot_underamp_frac"], "Residue-frame response / under-amplitude", "", args.smooth_window, legend_cols=2)
    plot_lines(ax[5], points, ["cb_coflow_bridge_alpha", "eff_cb_coflow_fusion_alpha", "cb_coflow_bridge_shift_abs", "cb_coflow_bridge_res_n", "cb_coflow_bridge_near_frac"], "CB-CoFlow fusion usage", "", args.smooth_window, legend_cols=2)
    plot_lines(ax[6], points, ["grad_norm_allres_chi_head", "grad_norm_unified_velocity_head", "grad_norm_coflow_state_conditioner"], "Full-DOF gradient norms (log1p)", "log1p grad", args.smooth_window, log1p_keys=["grad_norm_allres_chi_head", "grad_norm_unified_velocity_head", "grad_norm_coflow_state_conditioner"], legend_cols=2)
    latest_fd = latest_valid(points, ["dof_global_scale"])
    rows = [
        ("full_dof_active latest", latest(points).get("full_dof_active") if points else NAN),
        ("dof global/local", f"{fmt(latest_fd.get('dof_global_scale'))} / {fmt(latest_fd.get('dof_local_scale'))}" if latest_fd else "NA"),
        ("dof coflow/CB", f"{fmt(latest_fd.get('dof_coflow_scale'))} / {fmt(latest_fd.get('dof_cb_scale'))}" if latest_fd else "NA"),
        ("eff p_refine", latest(points).get("eff_p_refine") if points else NAN),
        ("eff hard refine", latest(points).get("eff_hard_refine_prob") if points else NAN),
        ("full tr pred/tgt", latest(points).get("fullres_res_tr_pred_target_ratio") if points else NAN),
        ("full rot pred/tgt", latest(points).get("fullres_res_rot_pred_target_ratio") if points else NAN),
        ("full chi pred/tgt", latest(points).get("fullres_chi_pred_target_ratio") if points else NAN),
        ("cf all chi pred/tgt", latest(points).get("coflow_allres_chi_pred_target_ratio") if points else NAN),
        ("zero eff weight frac", latest(points).get("zero_effective_weight_frac") if points else NAN),
        ("target hidden by zero weight", latest(points).get("target_nonzero_but_weight_zero_frac") if points else NAN),
    ]
    plot_table(ax[7], rows, "Latest full-DOF status")
    savefig(fig, os.path.join(save_dir, "dashboard_08_full_dof.png"), args.dpi)


def draw_static_trunk(save_dir: str, points: Sequence[Dict[str, Any]], args) -> None:
    fig, ax = make_fig(4, 2, parse_figsize(getattr(args, "figsize_static", "23,16"), (23, 16)), "09 Static Constraint Trunk pretraining")
    if not points:
        plot_text(ax[0], "No points parsed.", "Static Trunk")
        for a in ax[1:]:
            a.axis("off")
        savefig(fig, os.path.join(save_dir, "dashboard_09_static_trunk.png"), args.dpi)
        return
    if not active_points(points, "static_active"):
        msg = (
            "No Static Trunk activity parsed.\n\n"
            "This is expected for the base Stage A3 generator config with:\n"
            "  static_trunk_enabled: 0\n\n"
            "For Static Trunk pretraining, check that metrics_detail.jsonl is present\n"
            "and that static_* losses or static_labels_available are nonzero."
        )
        plot_text(ax[0], msg, "Static Trunk Inactive")
        plot_lines(ax[1], points, ["static_active", "static_labels_available", "grad_norm_static_trunk_module", "grad_norm_static_fusion"], "Static activity flags / gradients", "", args.smooth_window, legend_cols=2)
        for a in ax[2:]:
            a.axis("off")
        savefig(fig, os.path.join(save_dir, "dashboard_09_static_trunk.png"), args.dpi)
        return

    plot_lines(
        ax[0],
        points,
        ["loss_static_center", "loss_static_rank", "loss_static_pocket", "loss_static_distance"],
        "Static pocket and hierarchical distogram losses",
        "loss",
        args.smooth_window,
        active_key="static_active",
        legend_cols=2,
    )
    plot_lines(
        ax[1],
        points,
        ["static_global_distance_expected_mae", "static_sparse_distance_expected_mae", "static_global_distance_ce_near", "static_sparse_distance_ce_near"],
        "Global/sparse distance calibration",
        "distance / CE",
        args.smooth_window,
        active_key="static_active",
        legend_cols=2,
    )
    plot_lines(
        ax[2],
        points,
        ["static_route_pocket_res_recall20", "static_sparse_contact_recall_4p5", "static_sparse_near_recall_6A", "static_sparse_near_recall_8A"],
        "Coarse-route and precise-interface recall",
        "fraction",
        args.smooth_window,
        active_key="static_active",
        ylim=(-0.05, 1.05),
        legend_cols=2,
    )
    plot_lines(
        ax[3],
        points,
        ["static_broad_pair_n", "static_refined_pair_n", "static_recycle_edge_count"],
        "Global pairs, sparse pairs, and recycle edges",
        "count",
        args.smooth_window,
        active_key="static_active",
        legend_cols=2,
    )
    plot_lines(
        ax[4],
        points,
        ["static_anchor_top1_good_frac", "static_anchor_top1_bad_frac", "belief_anchor_top1_good_frac", "belief_anchor_top1_bad_frac"],
        "Top1 pocket quality fractions",
        "fraction",
        args.smooth_window,
        active_key="static_active",
        ylim=(-0.05, 1.05),
        legend_cols=2,
    )
    plot_lines(
        ax[5],
        points,
        ["static_anchor_top1_dcc_mean", "belief_anchor_top1_dcc_mean", "static_dynamic_center_agree", "bb_mode_pred_contact_res_cover", "bb_contact_res_cover"],
        "Top1 DCC / static-dynamic agreement / pred contact coverage",
        "",
        args.smooth_window,
        active_key="static_active",
        legend_cols=2,
    )
    plot_lines(
        ax[6],
        points,
        ["static_recycle_z_lr_delta_norm", "static_recycle_edge_jaccard", "grad_norm_static_trunk_module", "grad_norm_static_fusion"],
        "Recycle stability and gradients (log1p for grads)",
        "",
        args.smooth_window,
        active_key="static_active",
        log1p_keys=["grad_norm_static_trunk_module", "grad_norm_static_fusion"],
        legend_cols=2,
    )
    ls = latest_active(points, "static_active")
    rows = [
        ("active_global_step", canonical_step(ls) if ls else NAN),
        ("labels_available", ls.get("static_labels_available") if ls else NAN),
        ("pocket pos/n", f"{fmt(ls.get('static_pocket_pos'), 2)} / {fmt(ls.get('static_pocket_n'), 2)}" if ls else "NA"),
        ("broad pos/n", f"{fmt(ls.get('static_broad_pair_pos'), 2)} / {fmt(ls.get('static_broad_pair_n'), 2)}" if ls else "NA"),
        ("refined pos/n", f"{fmt(ls.get('static_refined_pair_pos'), 2)} / {fmt(ls.get('static_refined_pair_n'), 2)}" if ls else "NA"),
        ("route residue recall@20", ls.get("static_route_pocket_res_recall20") if ls else NAN),
        ("sparse contact precision/recall", f"{fmt(ls.get('static_sparse_contact_precision_4p5'), 3)} / {fmt(ls.get('static_sparse_contact_recall_4p5'), 3)}" if ls else "NA"),
        ("sparse near recall 6A/8A", f"{fmt(ls.get('static_sparse_near_recall_6A'), 3)} / {fmt(ls.get('static_sparse_near_recall_8A'), 3)}" if ls else "NA"),
        ("global/sparse expected MAE", f"{fmt(ls.get('static_global_distance_expected_mae'), 3)} / {fmt(ls.get('static_sparse_distance_expected_mae'), 3)}" if ls else "NA"),
        ("static top1 DCC/good/bad", f"{fmt(ls.get('static_anchor_top1_dcc_mean'), 2)} / {fmt(ls.get('static_anchor_top1_good_frac'), 3)} / {fmt(ls.get('static_anchor_top1_bad_frac'), 3)}" if ls else "NA"),
        ("belief top1 DCC/good/bad", f"{fmt(ls.get('belief_anchor_top1_dcc_mean'), 2)} / {fmt(ls.get('belief_anchor_top1_good_frac'), 3)} / {fmt(ls.get('belief_anchor_top1_bad_frac'), 3)}" if ls else "NA"),
        ("pred pick 1/23/hn", f"{fmt(ls.get('locator_pred_pick_top1_frac'), 3)} / {fmt(ls.get('locator_pred_pick_top23_frac'), 3)} / {fmt(ls.get('locator_pred_pick_hardneg_frac'), 3)}" if ls else "NA"),
        ("static-dyn agree/top1", f"{fmt(ls.get('static_dynamic_center_agree'), 2)} / {fmt(ls.get('static_dynamic_top1_same_frac'), 3)}" if ls else "NA"),
        ("recycle edges", ls.get("static_recycle_edge_count") if ls else NAN),
        ("recycle delta", ls.get("static_recycle_z_lr_delta_norm") if ls else NAN),
        ("edge jaccard", ls.get("static_recycle_edge_jaccard") if ls else NAN),
        ("bb anchor/res/contact", f"{fmt(ls.get('bb_anchor_cover6'), 3)} / {fmt(ls.get('bb_res_cover'), 3)} / {fmt(ls.get('bb_contact_res_cover'), 3)}" if ls else "NA"),
        ("bb high wrong/far", f"{fmt(ls.get('bb_high_anchor_cover6'), 3)} / {fmt(ls.get('bb_mode_wrong_anchor_cover6'), 3)} / {fmt(ls.get('bb_mode_far_anchor_cover6'), 3)}" if ls else "NA"),
        ("static consistency KL", ls.get("belief_static_consistency_kl") if ls else NAN),
        ("trunk grad", ls.get("grad_norm_static_trunk_module") if ls else NAN),
        ("fusion grad", ls.get("grad_norm_static_fusion") if ls else NAN),
    ]
    plot_table(ax[7], rows, "Latest Static Trunk status")
    savefig(fig, os.path.join(save_dir, "dashboard_09_static_trunk.png"), args.dpi)


def draw_runtime(save_dir: str, points: Sequence[Dict[str, Any]], data: DashboardData, args, health: Dict[str, Any]) -> None:
    fig, ax = make_fig(4, 2, parse_figsize(args.figsize_runtime, (24, 16)), "06 Runtime / stability / OOM / alerts")
    oom_info = health.get("oom_recovery", {}) or {}
    ck = latest_checkpoint_event(data)
    status_rows = [
        ("status", health.get("status", "NA")),
        ("oom_state", health.get("oom_state", "none")),
        ("latest_step", health.get("latest_step", "NA")),
        ("last_oom_step", oom_info.get("last_oom_step", "NA")),
        ("last_oom_id", oom_info.get("last_oom_id", "NA")),
        ("ids_excluded", oom_info.get("ids_excluded", "NA")),
        ("excluded_ids", oom_info.get("excluded_ids", "none")),
        ("latest_ckpt_kind", ck.get("kind", "NA")),
        ("latest_ckpt_step", ck.get("global_step", "NA")),
        ("latest_ckpt_path", compact_path(ck.get("path"), 60)),
    ]
    plot_table(ax[0], status_rows, "Runtime status card")

    mem_keys = ["mem_peak_alloc_mb", "mem_peak_reserved_mb", "process_used_mb", "torch_allocated_mb", "torch_reserved_unallocated_mb"]
    plot_lines(ax[1], points, mem_keys, "Memory (0 treated as missing)", "MB", args.smooth_window, zero_as_nan_keys=mem_keys, legend_cols=2)
    vram_limit = to_float(getattr(args, "vram_limit_mb", NAN), NAN)
    if not is_bad(vram_limit) and vram_limit > 0:
        warn_line = vram_limit * float(getattr(args, "vram_warn_frac", 0.90))
        ax[1].axhline(warn_line, linestyle="--", linewidth=1.2, alpha=0.8, label=f"warn {warn_line:.0f} MB")
        ax[1].axhline(vram_limit, linestyle=":", linewidth=1.4, alpha=0.9, label=f"limit {vram_limit:.0f} MB")
        ax[1].legend(fontsize=7, ncol=2, frameon=False, loc="best")

    plot_lines(ax[2], points, ["oom_skip", "cat_skip", "guard_cat_skip", "guard_bad_step"], "Skip / bad-step counters", "", args.smooth_window)
    plot_lines(ax[3], points, ["n_local_res", "n_local_atoms", "n_local_flex_atoms", "n_active_chi"], "Local flex graph sizes", "count", args.smooth_window)
    plot_lines(ax[4], points, ["n_inter_pairs", "n_candidate_pairs", "n_hardneg", "flex_max_candidate_pairs"], "Interaction / candidate graph sizes", "count", args.smooth_window)
    plot_lines(ax[5], points, ["anchor_loss", "anchor_anchor_entry_score_mean", "anchor_pocket_open_score_mean", "anchor_key_residue_score_mean"], "Anchor/mechanism monitor", "", args.smooth_window, legend_cols=2)

    short_oom = format_event_rows(
        data.oom_events,
        ["global_step", "epoch", "primary_id", "request_mb", "mem_peak_reserved_mb"],
        max_rows=6,
    )
    short_excl = format_event_rows(data.exclude_events, ["removed", "before", "after", "ids"], max_rows=4)
    plot_text(ax[6], f"OOM events\n{short_oom}\n\nSample exclusions\n{short_excl}", "OOM / blacklist summary", fontsize=7.5)

    lines = []
    for title, prefix in (("failures", "[FAIL]"), ("warnings", "[WARN]"), ("info", "[INFO]")):
        for x in (health.get(title, []) or [])[:8]:
            lines.append(f"{prefix} {x}")
    recent = "\n".join(lines[:16]) if lines else "No health issues"
    plot_text(ax[7], recent, "Recent health messages", fontsize=7.5)
    savefig(fig, os.path.join(save_dir, "dashboard_06_runtime_health.png"), args.dpi)

def draw_epoch(save_dir: str, points: Sequence[Dict[str, Any]], data: DashboardData, args) -> None:
    epoch_rows = data.epoch_rows
    title = "07 Progress / Epoch Summary" if epoch_rows else "07 Progress / Epoch Summary (step-level fallback)"
    fig, ax = make_fig(3, 2, parse_figsize(args.figsize_epoch, (21, 13)), title)
    rows_as_points = [dict(r) for r in epoch_rows] if epoch_rows else list(points)
    for r in rows_as_points:
        assign_aliases(r)
    x_key = "epoch" if epoch_rows else "global_step"
    x_label = "epoch" if epoch_rows else "global_step"
    epoch_smooth = 1 if epoch_rows else args.smooth_window
    if not epoch_rows:
        msg = (
            "No completed epoch summary yet.\n"
            "Showing step-level fallback.\n"
            "Waiting for [SUMMARY][EPOCH]."
        )
        ax[0].text(0.02, 0.88, msg, va="top", ha="left", transform=ax[0].transAxes, fontsize=11, family="monospace")
        plot_lines(ax[0], rows_as_points, ["avg_loss", "recent_avg_loss", "step_loss"], "Step-level loss fallback", "loss", epoch_smooth, x_key=x_key, x_label=x_label)
    else:
        plot_lines(ax[0], rows_as_points, ["avg_loss", "recent_avg_loss", "step_loss"], "Epoch loss (one point per completed epoch)", "loss", epoch_smooth, x_key=x_key, x_label=x_label)
    plot_lines(ax[1], rows_as_points, ["loss_t", "loss_r", "loss_th", "loss_torsion_amp", "loss_torsion_sign"], "Pose terms", "loss", epoch_smooth, x_key=x_key, x_label=x_label, legend_cols=2)
    plot_lines(ax[2], rows_as_points, ["flex_ce", "flex_gate", "resp_gate"], "Flex/response gates", "", epoch_smooth, x_key=x_key, x_label=x_label)
    plot_lines(ax[3], rows_as_points, ["n_local_res", "n_local_atoms", "n_active_chi", "n_inter_pairs"], "Local sizes", "count", epoch_smooth, x_key=x_key, x_label=x_label)
    plot_lines(ax[4], rows_as_points, ["loss_coflow", "loss_chi_main", "loss_chi_step", "coflow_lig_tor", "coflow_res_tr", "coflow_res_rot"], "CoFlow/chi terms", "loss", epoch_smooth, x_key=x_key, x_label=x_label, legend_cols=2)
    lt = latest(points)
    progress = infer_epoch_progress(points, data)
    rows = [
        ("epoch rows", len(epoch_rows)),
        ("latest_step", progress.get("latest_step")),
        ("latest_epoch", progress.get("latest_epoch")),
        ("steps_per_epoch", progress.get("steps_per_epoch")),
        ("est step_in_epoch", progress.get("estimated_step_in_epoch")),
        ("remaining to summary", progress.get("remaining_steps_to_epoch_summary")),
        ("fallback mode", 0 if epoch_rows else 1),
    ]
    trend_keys = ["recent_avg_loss", "step_loss", "loss_t", "loss_r", "loss_th"]
    for k in trend_keys:
        a, b, d = window_rows(points, k, args.health_window)
        rows.append((f"{label_for(k)} last", b))
        rows.append((f"{label_for(k)} delta", d))
    for k in ["torsion_amp_ratio", "torsion_sign_acc", "cos_th", "rel_th_err"]:
        tr = trend_dict_active(points, k, "torsion_active", args.health_window)
        rows.append((f"active {label_for(k)} last", tr.get("last")))
        rows.append((f"active {label_for(k)} delta", tr.get("delta")))
    rows.append(("raw latest step", canonical_step(lt) if lt else NAN))
    plot_table(ax[5], rows, "Progress / trend windows")
    savefig(fig, os.path.join(save_dir, "dashboard_07_epoch_summary.png"), args.dpi)


# -----------------------------------------------------------------------------
# Health and alerts
# -----------------------------------------------------------------------------


def values(points: Sequence[Dict[str, Any]], key: str) -> List[float]:
    return [to_float(r.get(key), NAN) for r in points if not is_bad(to_float(r.get(key), NAN))]


def last_window(points: Sequence[Dict[str, Any]], window: int) -> List[Dict[str, Any]]:
    if not points:
        return []
    return list(points[-max(1, min(window, len(points))):])


def first_window(points: Sequence[Dict[str, Any]], window: int) -> List[Dict[str, Any]]:
    if not points:
        return []
    return list(points[:max(1, min(window, len(points)))])


def trend_dict(points: Sequence[Dict[str, Any]], key: str, window: int) -> Dict[str, Any]:
    a = mean(r.get(key) for r in first_window(points, window))
    b = mean(r.get(key) for r in last_window(points, window))
    return {"first": a, "last": b, "delta": b - a if not is_bad(a) and not is_bad(b) else NAN}


def trend_dict_active(points: Sequence[Dict[str, Any]], key: str, active_key: str, window: int) -> Dict[str, Any]:
    active = active_points(points, active_key)
    a = mean(r.get(key) for r in first_window(active, window))
    b = mean(r.get(key) for r in last_window(active, window))
    return {"first": a, "last": b, "delta": b - a if not is_bad(a) and not is_bad(b) else NAN}


def auto_stage(args_stage: str, points: Sequence[Dict[str, Any]], inferred: Dict[str, Any]) -> str:
    if args_stage != "auto":
        return args_stage
    if inferred.get("static_used_any", False) and not inferred.get("coflow_used_any", False):
        return "static_trunk"
    if not inferred.get("coflow_used_any", False):
        return "stage1_fm"
    if inferred.get("coflow_used_any") and mean(r.get("coflow_chi") for r in points) > 0:
        return "joint"
    return "coflow"


def health_report(points: Sequence[Dict[str, Any]], data: DashboardData, args) -> Dict[str, Any]:
    stage = auto_stage(args.stage, points, data.inferred)
    latest_rec = latest(points)
    warnings: List[str] = []
    failures: List[str] = []
    info: List[str] = []

    oom_state, oom_info = classify_oom_recovery(points, data)

    if not points:
        failures.append("no step points parsed")
    if data.parse_errors:
        warnings.append(f"json parse errors: {data.parse_errors}")

    recent_bad_lines = [x for x in data.meta_lines[-80:] if ("Traceback" in x or "RuntimeError" in x or "CUDA out of memory" in x or "[OOM-DETECTED]" in x)]
    recent_non_oom_bad = [x for x in recent_bad_lines if ("CUDA out of memory" not in x and "[OOM-DETECTED]" not in x)]
    recent_oom_like = [x for x in recent_bad_lines if ("CUDA out of memory" in x or "[OOM-DETECTED]" in x)]
    if recent_non_oom_bad:
        if oom_state == "recovered_oom" and data.oom_events:
            warnings.append("recent RuntimeError/Traceback lines are present, but structured OOM was recovered by later progress")
        else:
            failures.append("recent log contains non-OOM Traceback/RuntimeError")
    if data.oom_events:
        last_oom = max(data.oom_events, key=lambda ev: to_int(ev.get("global_step"), -1))
        msg = (
            "OOM detected: "
            f"step={last_oom.get('global_step', 'NA')} "
            f"ids={last_oom.get('batch_ids', last_oom.get('primary_id', 'unknown'))} "
            f"request={fmt_mb(last_oom.get('request_mb'))} "
            f"peak_reserved={fmt_mb(last_oom.get('mem_peak_reserved_mb'))}"
        )
        if oom_state == "recovered_oom":
            warnings.append("Recovered OOM; training advanced after blacklist/resume. " + msg)
        elif oom_state == "unknown_oom":
            warnings.append("OOM observed and later steps exist, but exclusion/restart confirmation is incomplete. " + msg)
        else:
            failures.append(msg)
    elif recent_oom_like:
        warnings.append("recent log contains OOM-like text but no structured OOM event was parsed")

    if data.exclude_events:
        removed_total = sum(max(0, to_int(ev.get("removed"), 0)) for ev in data.exclude_events)
        info.append(f"sample exclusions observed: removed_total={removed_total} ids={compact_event_ids(data.exclude_events)}")

    win = max(5, int(args.health_window))
    last = last_window(points, win)
    first = first_window(points, win)
    torsion_last = last_active_window(points, "torsion_active", win)
    rdkit_last = last_active_window(points, "rdkit_torsion_active", win)

    # Loss trend is noisy, so warn only for strong deterioration.
    recent_tr = trend_dict(points, "recent_avg_loss", win)
    if not is_bad(recent_tr["delta"]) and recent_tr["delta"] > args.loss_worse_delta:
        warnings.append(f"recent_avg_loss worsened by {fmt(recent_tr['delta'])} over health windows")

    # Stage-aware CoFlow rules.
    coflow_latest = to_float(latest_rec.get("coflow_used"), 0.0) > 0 or to_float(latest_rec.get("loss_coflow"), 0.0) > 0
    if stage == "static_trunk":
        if not data.inferred.get("static_used_any", False):
            failures.append("Static Trunk stage selected/detected but no static activity was parsed")
        else:
            info.append("Static Trunk pretraining detected; FM/CoFlow/CB dynamic objectives may be intentionally zero")
        if data.inferred.get("coflow_used_any", False):
            failures.append("CoFlow is active during Static Trunk pretraining")
    elif stage in {"stage1_fm", "stage1b_torsion"}:
        if data.inferred.get("coflow_used_any", False):
            failures.append("CoFlow is active in a CoFlow-off stage")
        else:
            info.append("CoFlow correctly off for Stage 1/1b")
    else:
        if not data.inferred.get("coflow_used_any", False):
            warnings.append("CoFlow expected but no CoFlow activity parsed")
        if stage in {"coflow", "joint"} and not data.inferred.get("coflow_target_current_geom_any", False):
            warnings.append("CoFlow torsion current_geom target was not observed; check target mode")

    # Full-protein DOF rules. These trigger only when the effective weights are
    # actually nonzero, so early schedule warmup does not create false alarms.
    full_win = last_window(points, win)
    eff_full_w = max_finite(
        mean(r.get("eff_w_fullres_res_tr") for r in full_win) if full_win else 0.0,
        mean(r.get("eff_w_fullres_res_rot") for r in full_win) if full_win else 0.0,
        mean(r.get("eff_w_fullres_chi") for r in full_win) if full_win else 0.0,
        default=0.0,
    )
    if not is_bad(eff_full_w) and eff_full_w > ACTIVE_EPS:
        full_targets = max_finite(
            mean(r.get("fullres_res_tr_target_abs") for r in full_win) if full_win else 0.0,
            mean(r.get("fullres_res_rot_target_abs") for r in full_win) if full_win else 0.0,
            mean(r.get("fullres_chi_target_abs") for r in full_win) if full_win else 0.0,
            default=0.0,
        )
        full_preds = max_finite(
            mean(r.get("fullres_res_tr_pred_abs") for r in full_win) if full_win else 0.0,
            mean(r.get("fullres_res_rot_pred_abs") for r in full_win) if full_win else 0.0,
            mean(r.get("fullres_chi_pred_abs") for r in full_win) if full_win else 0.0,
            default=0.0,
        )
        if is_bad(full_targets) or full_targets <= ACTIVE_EPS:
            warnings.append("full-res DOF weights are active but full-res targets were not observed")
        elif is_bad(full_preds) or full_preds <= ACTIVE_EPS:
            warnings.append("full-res DOF targets are active but predictions look zero in last window")
        hidden_frac = mean(r.get("target_nonzero_but_weight_zero_frac") for r in full_win)
        if not is_bad(hidden_frac) and hidden_frac > 0.05:
            warnings.append(f"nonzero full-res targets hidden by zero data weights: {fmt(hidden_frac)}")

    # Static Trunk pretraining rules.  These are label/gradient checks rather
    # than dynamic coordinate-quality checks.
    static_last = last_active_window(points, "static_active", win)
    static_label_mean = mean(r.get("static_labels_available") for r in static_last)
    static_grad_mean = mean(r.get("grad_norm_static_trunk") for r in static_last)
    static_loss_signal = max_finite(
        mean(r.get("loss_static_pocket") for r in static_last) if static_last else 0.0,
        mean(r.get("loss_static_center") for r in static_last) if static_last else 0.0,
        mean(r.get("loss_static_rank") for r in static_last) if static_last else 0.0,
        mean(r.get("loss_static_distance") for r in static_last) if static_last else 0.0,
        default=0.0,
    )
    static_pocket_pos = mean(r.get("static_pocket_pos") for r in static_last)
    static_broad_pos = mean(r.get("static_broad_pair_pos") for r in static_last)
    static_refined_n = mean(r.get("static_refined_pair_n") for r in static_last)
    static_recycle_edges = mean(r.get("static_recycle_edge_count") for r in static_last)
    if stage == "static_trunk":
        if not static_last:
            failures.append("no static-active rows parsed; check metrics_detail.jsonl and static loss weights")
        if is_bad(static_label_mean) or static_label_mean <= 0.0:
            failures.append("Static Trunk labels unavailable in last active window")
        if is_bad(static_loss_signal) or static_loss_signal <= ACTIVE_EPS:
            failures.append("Static Trunk main losses look inactive in last active window")
        if is_bad(static_grad_mean) or static_grad_mean <= ACTIVE_EPS:
            warnings.append("grad_norm_static_trunk is missing/zero; verify optimizer group and metrics_detail.jsonl")
        if not is_bad(static_pocket_pos) and static_pocket_pos <= 0.0:
            warnings.append("static_pocket_pos is zero in last active window; endpoint pocket labels may be missing")
        if not is_bad(static_broad_pos) and static_broad_pos <= 0.0:
            warnings.append("static_broad_pair_pos is zero in last active window; broad pair labels may be sparse/misaligned")
        if not is_bad(static_refined_n) and static_refined_n <= 0.0:
            warnings.append("static_refined_pair_n is zero; static forward edges are not being supervised")
        if not is_bad(static_recycle_edges) and static_recycle_edges <= 0.0:
            warnings.append("static_recycle_edge_count is zero; check static edge construction")

    # Torsion alive rules.
    target_abs_last = mean(r.get("torsion_target_abs") for r in torsion_last)
    pred_abs_last = mean(r.get("torsion_pred_abs") for r in torsion_last)
    amp_last = mean(r.get("torsion_amp_ratio") for r in torsion_last)
    pred_target_ratio_last = mean(r.get("torsion_pred_target_ratio") for r in torsion_last)
    sign_last = mean(r.get("torsion_sign_acc") for r in torsion_last)
    cos_th_last = mean(r.get("cos_th") for r in torsion_last)
    rel_th_last = mean(r.get("rel_th_err") for r in torsion_last)
    active_frac_last = mean(r.get("torsion_active") for r in last)

    if stage != "static_trunk":
        if not is_bad(target_abs_last) and target_abs_last > args.torsion_target_alive_eps:
            if is_bad(pred_abs_last) or pred_abs_last < args.torsion_pred_abs_min:
                failures.append(f"torsion target alive but pred_abs weak: pred_abs_last={fmt(pred_abs_last)} target_abs_last={fmt(target_abs_last)}")
            if not is_bad(amp_last) and amp_last < args.torsion_amp_min:
                warnings.append(f"torsion_amp_ratio low in last window: {fmt(amp_last)}")
            if not is_bad(sign_last) and sign_last < args.torsion_sign_min:
                warnings.append(f"torsion_sign_acc low in last window: {fmt(sign_last)}")
            if not is_bad(cos_th_last) and cos_th_last < args.cos_th_min:
                warnings.append(f"cos_th low in last window: {fmt(cos_th_last)}")
        else:
            warnings.append("torsion_target_abs is not alive in last window; many sampled ligands may have no torsions")
        if not is_bad(active_frac_last) and active_frac_last < args.torsion_active_frac_min:
            warnings.append(f"low torsion-active sample fraction in last window: {fmt(active_frac_last)}")

        fm_cls, fm_cls_warnings = classify_fm_torsion({
            "torsion_amp_ratio": amp_last,
            "torsion_sign_acc": sign_last,
            "cos_th": cos_th_last,
        })
        if fm_cls == "fail_like":
            warnings.append("FM torsion fail-like dashboard classification: " + "; ".join(fm_cls_warnings))
        elif fm_cls == "warn":
            for w in fm_cls_warnings:
                if w not in warnings:
                    warnings.append(w)
    else:
        fm_cls = "skipped_static_trunk"

    latest_cf_tor = latest_valid(
        points,
        ["coflow_tor_target_abs", "coflow_tor_pred_abs", "coflow_tor_target_current_geom"],
        active_key="coflow_active",
    )
    cf_geom_cls, cf_geom_warn = classify_coflow_current_geom(latest_cf_tor)
    if stage in {"coflow", "joint"} and cf_geom_cls in {"missing", "warn"}:
        warnings.extend([w for w in cf_geom_warn if w not in warnings])

    align_rows = valid_window(
        points,
        ["align_fm_cf_tor_cos", "align_fm_cf_tor_sign_agree", "align_fm_cf_tor_conflict_frac"],
        n=win,
    )
    align_stats = {
        "align_fm_cf_tor_cos": mean(r.get("align_fm_cf_tor_cos") for r in align_rows),
        "align_fm_cf_tor_sign_agree": mean(r.get("align_fm_cf_tor_sign_agree") for r in align_rows),
        "align_fm_cf_tor_conflict_frac": mean(r.get("align_fm_cf_tor_conflict_frac") for r in align_rows),
        "align_fm_cf_tor_abs_ratio": mean(r.get("align_fm_cf_tor_abs_ratio") for r in align_rows),
    }
    cf_conflict_cls, cf_conflict_warn = classify_fm_coflow_conflict(align_stats)
    if cf_conflict_cls == "warn":
        warnings.extend([w for w in cf_conflict_warn if w not in warnings])

    # RDKit target repair rules.
    rdkit_valid_last = mean(r.get("rdkit_rdkit_valid_frac") for r in rdkit_last)
    zero_bias_last = mean(r.get("rdkit_zero_bias") for r in rdkit_last)
    unmatched_graph_last = mean(r.get("rdkit_unmatched_graph_torsion_n") for r in rdkit_last)
    unmatched_sidecar_last = mean(r.get("rdkit_unmatched_sidecar_torsion_n") for r in rdkit_last)
    if stage != "static_trunk":
        if not is_bad(rdkit_valid_last) and rdkit_valid_last < args.rdkit_valid_frac_min:
            warnings.append(f"rdkit_valid_frac low in last window: {fmt(rdkit_valid_last)}")
        if not is_bad(zero_bias_last) and zero_bias_last > 0:
            warnings.append("rdkit_zero_bias observed in last window")
        if not is_bad(unmatched_graph_last) and unmatched_graph_last > 0:
            warnings.append(f"unmatched_graph_torsion_n observed: {fmt(unmatched_graph_last)}")
        if not is_bad(unmatched_sidecar_last) and unmatched_sidecar_last > 0:
            warnings.append(f"unmatched_sidecar_torsion_n observed: {fmt(unmatched_sidecar_last)}")

    # Runtime stability.
    cat_skip_last = mean(r.get("cat_skip") for r in last)
    oom_skip_last = mean(r.get("oom_skip") for r in last)
    if not is_bad(cat_skip_last) and cat_skip_last > 0:
        failures.append("cat_skip observed in last window")
    if not is_bad(oom_skip_last) and oom_skip_last > 0:
        failures.append("oom_skip observed in last window")
    mem_reserved_peak = max([v for v in finite_values(r.get("mem_peak_reserved_mb") for r in last) if v > 0], default=NAN)
    mem_alloc_peak = max([v for v in finite_values(r.get("mem_peak_alloc_mb") for r in last) if v > 0], default=NAN)
    vram_limit = to_float(getattr(args, "vram_limit_mb", NAN), NAN)
    if not is_bad(vram_limit) and vram_limit > 0:
        warn_line = vram_limit * float(getattr(args, "vram_warn_frac", 0.90))
        if not is_bad(mem_reserved_peak) and mem_reserved_peak >= vram_limit:
            failures.append(f"mem_peak_reserved_mb reached VRAM limit: {fmt_mb(mem_reserved_peak)} / {fmt_mb(vram_limit)}")
        elif not is_bad(mem_reserved_peak) and mem_reserved_peak >= warn_line:
            warnings.append(f"mem_peak_reserved_mb near VRAM limit: {fmt_mb(mem_reserved_peak)} / {fmt_mb(vram_limit)}")

    # Protein frame outputs are gate-free; warn on persistent under-amplitude.
    if stage in {"protein", "joint"}:
        frame_underamp = mean(r.get("fullres_res_tr_underamp_frac") for r in last)
        if not is_bad(frame_underamp) and frame_underamp > 0.90:
            warnings.append(f"fullres_res_tr_underamp_frac persistently high: {fmt(frame_underamp)}")

    status = "pass"
    if failures:
        status = "fail"
    elif warnings:
        status = "warn"

    trends = {k: trend_dict(points, k, win) for k in [
        "recent_avg_loss", "step_loss", "loss_t", "loss_r", "loss_th",
        "loss_coflow", "coflow_lig_tor", "coflow_chi", "coflow_res_tr", "coflow_res_rot",
        "rdkit_rdkit_valid_frac", "rdkit_zero_bias",
        "loss_static_pocket", "loss_static_center", "loss_static_rank", "loss_static_distance",
        "static_global_distance_expected_mae", "static_sparse_distance_expected_mae",
        "static_route_pocket_res_recall20", "static_sparse_contact_recall_4p5",
        "static_sparse_near_recall_6A", "static_sparse_near_recall_8A",
        "grad_norm_static_trunk",
    ]}
    torsion_trends = {k: trend_dict_active(points, k, "torsion_active", win) for k in [
        "torsion_pred_abs", "torsion_target_abs", "torsion_pred_target_ratio",
        "torsion_amp_ratio", "torsion_sign_acc", "cos_th", "rel_th_err", "loss_th",
    ]}
    static_trends = {k: trend_dict_active(points, k, "static_active", win) for k in [
        "loss_static_pocket", "loss_static_center", "loss_static_rank", "loss_static_distance",
        "static_global_distance_expected_mae", "static_sparse_distance_expected_mae",
        "static_route_pocket_res_recall20", "static_sparse_contact_recall_4p5",
        "static_sparse_near_recall_6A", "static_sparse_near_recall_8A",
        "grad_norm_static_trunk",
        "static_pocket_pos_frac", "static_broad_pair_pos_frac", "static_refined_pair_pos_frac",
        "static_recycle_z_lr_delta_norm",
    ]}

    return {
        "version": VERSION,
        "stage": stage,
        "status": status,
        "oom_state": oom_state,
        "oom_recovery": oom_info,
        "failures": failures,
        "warnings": warnings,
        "info": info,
        "n_points": len(points),
        "latest_step": canonical_step(latest_rec) if latest_rec else -1,
        "latest": {k: latest_rec.get(k) for k in sorted(latest_rec) if not k.startswith("_")},
        "last_window": {
            "window_raw_points": len(last),
            "window_torsion_active_points": len(torsion_last),
            "window_rdkit_active_points": len(rdkit_last),
            "window_static_active_points": len(static_last),
            "oom_event_count": len(data.oom_events),
            "exclude_event_count": len(data.exclude_events),
            "mem_peak_alloc_mb": mem_alloc_peak,
            "mem_peak_reserved_mb": mem_reserved_peak,
            "target_abs_mean": target_abs_last,
            "pred_abs_mean": pred_abs_last,
            "amp_ratio_mean": amp_last,
            "pred_target_ratio_mean": pred_target_ratio_last,
            "sign_acc_mean": sign_last,
            "cos_th_mean": cos_th_last,
            "rel_th_mean": rel_th_last,
            "torsion_active_frac": active_frac_last,
            "rdkit_valid_frac_mean": rdkit_valid_last,
            "zero_bias_mean": zero_bias_last,
            "fm_torsion_class": fm_cls,
            "coflow_current_geom_class": cf_geom_cls,
            "fm_coflow_conflict_class": cf_conflict_cls,
            "static_labels_available_mean": static_label_mean,
            "static_grad_norm_mean": static_grad_mean,
            "static_loss_signal_mean": static_loss_signal,
            "static_pocket_pos_mean": static_pocket_pos,
            "static_broad_pair_pos_mean": static_broad_pos,
            "static_refined_pair_n_mean": static_refined_n,
            "static_recycle_edge_count_mean": static_recycle_edges,
            "align_fm_cf_tor_cos": align_stats.get("align_fm_cf_tor_cos"),
            "align_fm_cf_tor_sign_agree": align_stats.get("align_fm_cf_tor_sign_agree"),
            "align_fm_cf_tor_conflict_frac": align_stats.get("align_fm_cf_tor_conflict_frac"),
            "align_fm_cf_tor_abs_ratio": align_stats.get("align_fm_cf_tor_abs_ratio"),
        },
        "trends": trends,
        "torsion_active_trends": torsion_trends,
        "static_active_trends": static_trends,
        "inferred": data.inferred,
        "events": dict(data.events),
        "runtime_events": {
            "oom_event_count": len(data.oom_events),
            "oom_ids": compact_event_ids(data.oom_events),
            "exclude_event_count": len(data.exclude_events),
            "exclude_ids": compact_event_ids(data.exclude_events),
            "dataset_event_count": len(data.dataset_events),
            "checkpoint_event_count": len(data.checkpoint_events),
        },
    }


# -----------------------------------------------------------------------------
# Writers
# -----------------------------------------------------------------------------


def all_keys(rows: Sequence[Dict[str, Any]]) -> List[str]:
    keys = set()
    for r in rows:
        keys.update(k for k in r.keys() if not k.startswith("_"))
    priority = [
        "global_step", "epoch", "step_loss", "avg_loss", "recent_avg_loss",
        "static_active", "loss_static_pocket", "loss_static_center", "loss_static_rank",
        "loss_static_distance",
        "static_anchor_top1_dcc_mean", "static_anchor_top1_good_frac", "static_anchor_top1_bad_frac",
        "belief_anchor_top1_dcc_mean", "belief_anchor_top1_good_frac", "belief_anchor_top1_bad_frac",
        "locator_pred_pick_top1_frac", "locator_pred_pick_top23_frac", "locator_pred_pick_hardneg_frac",
        "static_dynamic_center_agree", "static_dynamic_top1_same_frac",
        "static_labels_available", "static_pocket_pos_frac", "static_broad_pair_pos_frac",
        "static_refined_pair_pos_frac", "static_refined_edge_coverage",
        "static_route_pocket_res_recall20", "static_sparse_contact_precision_4p5",
        "static_sparse_contact_recall_4p5", "static_sparse_near_recall_6A",
        "static_sparse_near_recall_8A", "static_global_distance_expected_mae",
        "static_sparse_distance_expected_mae",
        "static_recycle_edge_count", "static_recycle_z_lr_delta_norm", "static_recycle_edge_jaccard",
        "grad_norm_static_trunk",
        "loss_t", "loss_r", "loss_th", "loss_torsion_amp", "loss_torsion_sign",
        "cos_t", "cos_r", "cos_th", "rel_t_err", "rel_r_err", "rel_th_err",
        "torsion_active", "torsion_target_abs", "torsion_pred_abs", "torsion_pred_target_ratio",
        "torsion_amp_ratio", "torsion_sign_acc", "torsion_valid_n", "torsion_hard_n",
        "rdkit_torsion_active", "rdkit_rdkit_valid_frac", "rdkit_zero_bias",
        "coflow_active", "loss_coflow", "coflow_used",
    ]
    rest = sorted(keys - set(priority))
    return [k for k in priority if k in keys] + rest


def write_csv(path: str, rows: Sequence[Dict[str, Any]], empty_keys: Optional[Sequence[str]] = None) -> None:
    if not rows:
        with open(path, "w", encoding="utf-8") as f:
            if empty_keys:
                w = csv.DictWriter(f, fieldnames=list(empty_keys), extrasaction="ignore")
                w.writeheader()
        return
    keys = all_keys(rows)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def write_alerts(path: str, health: Dict[str, Any], data: DashboardData) -> None:
    lines: List[str] = []
    lines.append(f"status={health.get('status')} stage={health.get('stage')} latest_step={health.get('latest_step')}")
    lines.append("")
    for title in ("failures", "warnings", "info"):
        lines.append(title)
        arr = health.get(title, []) or []
        if not arr:
            lines.append("  none")
        else:
            for x in arr:
                lines.append(f"  - {x}")
        lines.append("")
    if data.alert_lines:
        lines.append("raw alert lines")
        for x in data.alert_lines[-100:]:
            lines.append("  " + x[:500])
        lines.append("")
    if data.oom_events:
        lines.append("structured oom events")
        for ev in data.oom_events[-30:]:
            lines.append(
                "  "
                f"step={ev.get('global_step', 'NA')} epoch={ev.get('epoch', 'NA')} "
                f"ids={ev.get('batch_ids', ev.get('primary_id', 'unknown'))} "
                f"request={fmt_mb(ev.get('request_mb'))} "
                f"peak_alloc={fmt_mb(ev.get('mem_peak_alloc_mb'))} "
                f"peak_reserved={fmt_mb(ev.get('mem_peak_reserved_mb'))} "
                f"stage={ev.get('mem_growth_stage', 'NA')}"
            )
        lines.append("")
    if data.exclude_events:
        lines.append("sample exclusions")
        for ev in data.exclude_events[-20:]:
            lines.append(
                "  "
                f"removed={ev.get('removed', 'NA')} before={ev.get('before', 'NA')} "
                f"after={ev.get('after', 'NA')} ids={ev.get('ids', 'NA')}"
            )
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_summary(path: str, points: Sequence[Dict[str, Any]], data: DashboardData, health: Dict[str, Any], args) -> None:
    lt = latest(points)
    at = latest_valid(
        points,
        ["torsion_target_abs", "torsion_pred_abs", "torsion_amp_ratio", "torsion_sign_acc", "cos_th"],
        active_key="torsion_active",
    )
    acf = latest_valid(
        points,
        ["coflow_tor_target_abs", "coflow_tor_pred_abs", "coflow_tor_target_current_geom"],
        active_key="coflow_active",
    )
    ast = latest_active(points, "static_active")
    progress = infer_epoch_progress(points, data)
    oom_info = health.get("oom_recovery", {}) or {}
    lines: List[str] = []
    lines.append(f"MultiFlowDock dashboard {VERSION}")
    lines.append(f"status: {health.get('status')}   stage: {health.get('stage')}   latest_step: {health.get('latest_step')}   oom_state: {health.get('oom_state', 'none')}")
    lines.append(f"points: {len(points)}   parse_errors: {data.parse_errors}")
    lines.append(f"epoch_progress: epoch={progress.get('latest_epoch')} step_in_epoch={progress.get('estimated_step_in_epoch')} steps_per_epoch={progress.get('steps_per_epoch')} remaining_to_epoch_summary={progress.get('remaining_steps_to_epoch_summary')} epoch_rows={len(data.epoch_rows)}")
    lines.append("")
    lines.append("Segments")
    for s in data.segments:
        lines.append(f"  - {s.name}")
        lines.append(f"    outdir: {s.outdir}")
        lines.append(f"    metrics: {compact_path(s.metrics)}")
        lines.append(f"    detail:  {compact_path(s.detail)}")
        lines.append(f"    logs:    {', '.join(compact_path(x) for x in s.logs) if s.logs else 'NA'}")
        lines.append(f"    parsed: metrics={s.n_metrics} detail={s.n_detail} log_records={s.n_log_records}")
    if data.dataset_events:
        lines.append("")
        lines.append("Dataset selection")
        for ev in data.dataset_events[-8:]:
            lines.append(
                "  "
                f"segment={ev.get('segment')} raw_total={ev.get('raw_total_samples', 'NA')} "
                f"curated={ev.get('curated_n_samples', 'NA')} world={ev.get('world_size', 'NA')} "
                f"batch={ev.get('batch_size', 'NA')} steps_per_epoch={ev.get('auto_steps_per_epoch', ev.get('steps_per_epoch', 'NA'))} "
                f"roots={ev.get('cache_root_count', 'NA')}"
            )
    if data.checkpoint_events:
        lines.append("")
        lines.append("Resume / checkpoints")
        for ev in data.checkpoint_events[-10:]:
            lines.append(
                "  "
                f"kind={ev.get('kind')} step={ev.get('global_step', 'NA')} "
                f"epoch={ev.get('start_epoch', ev.get('epoch', 'NA'))} "
                f"completed={ev.get('completed_steps_in_epoch', 'NA')} "
                f"path={compact_path(ev.get('path'), 96)}"
            )
    if data.oom_events or data.exclude_events:
        lines.append("")
        lines.append("OOM / sample exclusions")
        lines.append(f"  oom_state: {health.get('oom_state', 'none')}")
        lines.append(f"  last_oom_step: {oom_info.get('last_oom_step', 'NA')}")
        lines.append(f"  last_oom_id: {oom_info.get('last_oom_id', 'NA')}")
        lines.append(f"  ids_excluded: {oom_info.get('ids_excluded', 'NA')}")
        lines.append(f"  oom_event_count: {len(data.oom_events)}")
        lines.append(f"  oom_ids: {compact_event_ids(data.oom_events)}")
        lines.append(f"  exclude_event_count: {len(data.exclude_events)}")
        lines.append(f"  exclude_ids: {compact_event_ids(data.exclude_events)}")
        for ev in data.oom_events[-10:]:
            lines.append(
                "  "
                f"oom step={ev.get('global_step', 'NA')} ids={ev.get('batch_ids', ev.get('primary_id', 'unknown'))} "
                f"request={fmt_mb(ev.get('request_mb'))} peak_reserved={fmt_mb(ev.get('mem_peak_reserved_mb'))}"
            )
    lines.append("")
    lines.append("Latest raw step metrics")
    for k in [
        "step_loss", "avg_loss", "recent_avg_loss", "loss_t", "loss_r", "loss_th",
        "cos_t", "cos_r", "rel_t_err", "rel_r_err",
        "torsion_active", "rdkit_torsion_active", "coflow_active", "static_active",
        "full_dof_active", "loss_coflow", "coflow_used",
        "loss_static_pocket", "loss_static_center", "loss_static_rank",
        "loss_static_distance",
        "static_labels_available", "static_pocket_pos_frac", "static_broad_pair_pos_frac",
        "static_refined_pair_pos_frac", "static_refined_edge_coverage",
        "static_route_pocket_res_recall20", "static_sparse_contact_precision_4p5",
        "static_sparse_contact_recall_4p5", "static_sparse_near_recall_6A",
        "static_sparse_near_recall_8A", "static_global_distance_expected_mae",
        "static_sparse_distance_expected_mae",
        "static_recycle_edge_count", "static_recycle_z_lr_delta_norm", "static_recycle_edge_jaccard",
        "grad_norm_static_trunk",
        "dof_global_scale", "dof_local_scale", "dof_coflow_scale", "dof_cb_scale",
        "eff_p_refine", "eff_hard_refine_prob",
        "eff_w_fullres_res_tr", "eff_w_fullres_res_rot", "eff_w_fullres_chi",
        "eff_w_coflow_endpoint", "eff_w_coflow_lig_tor", "eff_w_coflow_lig_tor_adjusted",
        "coflow_lig_tor_teacher_scale", "eff_w_coflow_chi",
        "fm_protein_path_shift_abs", "fm_protein_path_target_abs", "fm_protein_path_rot_target_abs",
        "fullres_res_tr_target_abs", "fullres_res_tr_pred_abs",
        "fullres_res_rot_target_abs", "fullres_res_rot_pred_abs",
        "fullres_chi_target_abs", "fullres_chi_pred_abs", "fullres_chi_valid_fallback_from_target",
        "coflow_allres_chi_target_abs", "coflow_allres_chi_pred_abs",
        "allres_chi_update_abs_mean",
        "cb_coflow_bridge_alpha", "cb_coflow_bridge_shift_abs", "cb_coflow_bridge_res_n",
    ]:
        lines.append(f"  {k:<36} {fmt(lt.get(k), 6)}")
    lines.append("")
    lines.append("Latest active torsion metrics")
    if at:
        lines.append(f"  {'active_global_step':<36} {canonical_step(at)}")
        for k in [
            "loss_th", "cos_th", "rel_th_err", "torsion_target_abs", "torsion_pred_abs",
            "torsion_pred_target_ratio", "torsion_amp_ratio", "torsion_sign_acc",
            "torsion_valid_n", "rdkit_rdkit_valid_frac", "rdkit_zero_bias",
        ]:
            lines.append(f"  {k:<36} {fmt(at.get(k), 6)}")
    else:
        lines.append("  none")
    lines.append("")
    lines.append("Latest active CoFlow metrics")
    if acf:
        lines.append(f"  {'active_global_step':<36} {canonical_step(acf)}")
        for k in [
            "loss_coflow", "coflow_lig_tor", "coflow_chi", "coflow_tor_target_current_geom",
            "coflow_tor_target_abs", "coflow_tor_pred_abs", "coflow_tor_sidecar_geom_mae",
        ]:
            lines.append(f"  {k:<36} {fmt(acf.get(k), 6)}")
    else:
        lines.append("  none")
    lines.append("")
    lines.append("Latest active Static Trunk metrics")
    if ast:
        lines.append(f"  {'active_global_step':<36} {canonical_step(ast)}")
        for k in [
            "loss_static_pocket", "loss_static_center", "loss_static_rank",
            "loss_static_distance",
            "static_anchor_top1_dcc_mean", "static_anchor_top1_good_frac", "static_anchor_top1_bad_frac",
            "belief_anchor_top1_dcc_mean", "belief_anchor_top1_good_frac", "belief_anchor_top1_bad_frac",
            "locator_pred_pick_top1_frac", "locator_pred_pick_top23_frac", "locator_pred_pick_hardneg_frac",
            "static_dynamic_center_agree", "static_dynamic_top1_same_frac",
            "static_labels_available", "static_pocket_pos", "static_pocket_n", "static_pocket_pos_frac",
            "static_broad_pair_pos", "static_broad_pair_n", "static_broad_pair_pos_frac",
            "static_refined_pair_pos", "static_refined_pair_n", "static_refined_pair_pos_frac",
            "static_refined_edge_coverage", "static_route_pocket_res_recall20",
            "static_sparse_contact_precision_4p5", "static_sparse_contact_recall_4p5",
            "static_sparse_near_recall_6A", "static_sparse_near_recall_8A",
            "static_global_distance_expected_mae", "static_sparse_distance_expected_mae",
            "static_recycle_edge_count", "static_recycle_z_lr_delta_norm", "static_recycle_edge_jaccard",
            "grad_norm_static_trunk", "grad_norm_static_trunk_module", "grad_norm_static_fusion",
        ]:
            lines.append(f"  {k:<36} {fmt(ast.get(k), 6)}")
    else:
        lines.append("  none")
    lines.append("")
    lines.append("Last-window aggregate (torsion/RDKit use active-only points)")
    for k, v in health.get("last_window", {}).items():
        lines.append(f"  {k:<36} {fmt_cell(v, 6)}")
    lines.append("")
    lines.append("Trend first-window -> last-window (raw all-step)")
    for k, tr in health.get("trends", {}).items():
        lines.append(f"  {k:<30} {fmt(tr.get('first'), 6)} -> {fmt(tr.get('last'), 6)}  delta={fmt(tr.get('delta'), 6)}")
    lines.append("")
    lines.append("Torsion trend first-active-window -> last-active-window")
    for k, tr in health.get("torsion_active_trends", {}).items():
        lines.append(f"  {k:<30} {fmt(tr.get('first'), 6)} -> {fmt(tr.get('last'), 6)}  delta={fmt(tr.get('delta'), 6)}")
    lines.append("")
    lines.append("Static trend first-active-window -> last-active-window")
    for k, tr in health.get("static_active_trends", {}).items():
        lines.append(f"  {k:<30} {fmt(tr.get('first'), 6)} -> {fmt(tr.get('last'), 6)}  delta={fmt(tr.get('delta'), 6)}")
    lines.append("")
    lines.append("Epoch Summary")
    if data.epoch_rows:
        lines.append(f"  completed_epoch_rows: {len(data.epoch_rows)}")
    else:
        lines.append("  No completed epoch summary yet; dashboard_07_epoch_summary.png is step-level fallback.")
    lines.append(f"  latest_epoch: {progress.get('latest_epoch')}")
    lines.append(f"  steps_per_epoch: {progress.get('steps_per_epoch')}")
    lines.append(f"  estimated_step_in_epoch: {progress.get('estimated_step_in_epoch')}")
    lines.append(f"  remaining_steps_to_epoch_summary: {progress.get('remaining_steps_to_epoch_summary')}")
    lines.append("")
    lines.append("Health")
    for title in ("failures", "warnings", "info"):
        lines.append(f"  {title}:")
        arr = health.get(title, []) or []
        if not arr:
            lines.append("    none")
        else:
            for x in arr:
                lines.append(f"    - {x}")
    lines.append("")
    lines.append("Recent meta")
    for x in data.meta_lines[-35:]:
        lines.append("  " + x[:260])
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# -----------------------------------------------------------------------------
# Render entrypoint
# -----------------------------------------------------------------------------


def render_once(args: argparse.Namespace) -> DashboardData:
    outdirs = flatten_outdirs(args.outdirs)
    if not outdirs:
        raise ValueError("no --outdirs provided")
    data = load_data(outdirs, auto_sort=bool(args.auto_sort), max_log_lines=int(args.max_log_lines), max_points=int(args.max_points))
    points = data.sorted_points()
    save_dir = resolve_path(args.save_dir)
    os.makedirs(save_dir, exist_ok=True)
    health = health_report(points, data, args)

    draw_overview(save_dir, points, data, args, health)
    draw_fm_pose(save_dir, points, args)
    draw_torsion(save_dir, points, args)
    draw_rdkit(save_dir, points, args)
    draw_coflow(save_dir, points, args)
    draw_protein(save_dir, points, args)
    draw_full_dof(save_dir, points, args)
    draw_static_trunk(save_dir, points, args)
    draw_runtime(save_dir, points, data, args, health)
    draw_epoch(save_dir, points, data, args)

    point_keys = all_keys(points)
    write_csv(os.path.join(save_dir, "metrics_timeseries.csv"), points)
    write_csv(os.path.join(save_dir, "torsion_active_timeseries.csv"), active_points(points, "torsion_active"), empty_keys=point_keys)
    write_csv(os.path.join(save_dir, "rdkit_active_timeseries.csv"), active_points(points, "rdkit_torsion_active"), empty_keys=point_keys)
    write_csv(os.path.join(save_dir, "coflow_active_timeseries.csv"), active_points(points, "coflow_active"), empty_keys=point_keys)
    write_csv(os.path.join(save_dir, "full_dof_timeseries.csv"), active_points(points, "full_dof_active"), empty_keys=point_keys)
    write_csv(os.path.join(save_dir, "static_active_timeseries.csv"), active_points(points, "static_active"), empty_keys=point_keys)
    write_csv(os.path.join(save_dir, "epoch_summary.csv"), data.epoch_rows)
    write_csv(os.path.join(save_dir, "oom_events.csv"), data.oom_events, empty_keys=["kind", "segment", "global_step", "primary_id", "request_mb", "mem_peak_reserved_mb"])
    write_csv(os.path.join(save_dir, "sample_exclude_events.csv"), data.exclude_events, empty_keys=["kind", "segment", "removed", "ids"])
    write_csv(os.path.join(save_dir, "dataset_events.csv"), data.dataset_events, empty_keys=["kind", "segment", "raw_total_samples", "curated_n_samples", "auto_steps_per_epoch"])
    with open(os.path.join(save_dir, "health.json"), "w", encoding="utf-8") as f:
        json.dump(health, f, indent=2, ensure_ascii=False)
    with open(os.path.join(save_dir, "runtime_events.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "oom_events": data.oom_events,
                "exclude_events": data.exclude_events,
                "dataset_events": data.dataset_events,
                "checkpoint_events": data.checkpoint_events,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    write_summary(os.path.join(save_dir, "summary.txt"), points, data, health, args)
    write_alerts(os.path.join(save_dir, "alerts.txt"), health, data)

    # Backward-compatible names for older notes/scripts.
    alias = {
        "dashboard_overview.png": "dashboard_00_overview.png",
        "dashboard_diagnostics.png": "dashboard_02_torsion_alive.png",
        "dashboard_coflow.png": "dashboard_04_coflow.png",
        "dashboard_branches.png": "dashboard_05_protein_flex.png",
        "dashboard_losses.png": "dashboard_01_fm_pose.png",
        "dashboard_runtime.png": "dashboard_06_runtime_health.png",
        "dashboard_full_dof.png": "dashboard_08_full_dof.png",
        "dashboard_static_trunk.png": "dashboard_09_static_trunk.png",
    }
    for dst_name, src_name in alias.items():
        try:
            src = os.path.join(save_dir, src_name)
            dst = os.path.join(save_dir, dst_name)
            if os.path.exists(src):
                with open(src, "rb") as a, open(dst, "wb") as b:
                    b.write(a.read())
        except Exception:
            pass

    log(f"[DRAW] saved {save_dir}")
    log(f"[HEALTH] status={health.get('status')} stage={health.get('stage')} points={len(points)} latest_step={health.get('latest_step')}")
    for x in (health.get("failures") or [])[:5]:
        log(f"[FAIL] {x}")
    for x in (health.get("warnings") or [])[:8]:
        log(f"[WARN] {x}")
    return data


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=f"MultiFlowDock live dashboard {VERSION}")
    p.add_argument("--outdirs", nargs="+", action="append", required=True, help="One or more output dirs, or a log file path.")
    p.add_argument("--save-dir", required=True)
    p.add_argument("--stage", choices=["auto", "stage1_fm", "stage1b_torsion", "coflow", "protein", "joint", "static_trunk"], default="auto")
    p.add_argument("--auto-sort", action="store_true")
    p.add_argument("--once", action="store_true")
    p.add_argument("--headless", action="store_true", help="Accepted for compatibility; Agg backend is used by default.")
    p.add_argument("--refresh", type=float, default=20.0)
    p.add_argument("--start", choices=["history", "tail"], default="history", help="Compatibility only; full history is re-parsed each refresh.")
    p.add_argument("--dpi", type=int, default=140)
    p.add_argument("--smooth-window", type=int, default=5)
    p.add_argument("--health-window", type=int, default=80)
    p.add_argument("--max-points", type=int, default=8000)
    p.add_argument("--max-log-lines", type=int, default=0, help="Parse only the last N log lines per log file; 0 parses full logs.")

    # Figure sizes.
    p.add_argument("--figsize-overview", default="21,13")
    p.add_argument("--figsize-diagnostics", default="21,13")
    p.add_argument("--figsize-torsion", default="22,16")
    p.add_argument("--figsize-coflow", default="22,16")
    p.add_argument("--figsize-protein", default="22,16")
    p.add_argument("--figsize-full-dof", default="23,16")
    p.add_argument("--figsize-static", default="23,16")
    p.add_argument("--figsize-runtime", default="24,16")
    p.add_argument("--figsize-epoch", default="21,13")

    # Health thresholds; tune without editing script.
    p.add_argument("--loss-worse-delta", type=float, default=0.35)
    p.add_argument("--torsion-target-alive-eps", type=float, default=0.05)
    p.add_argument("--torsion-pred-abs-min", type=float, default=0.08)
    p.add_argument("--torsion-amp-min", type=float, default=0.25)
    p.add_argument("--torsion-sign-min", type=float, default=0.45)
    p.add_argument("--cos-th-min", type=float, default=-0.05)
    p.add_argument("--torsion-active-frac-min", type=float, default=0.25)
    p.add_argument("--rdkit-valid-frac-min", type=float, default=0.95)
    p.add_argument("--frame-gate-all-on-warn", type=float, default=0.98)
    p.add_argument("--vram-limit-mb", type=float, default=80000.0)
    p.add_argument("--vram-warn-frac", type=float, default=0.90)

    # Old argument compatibility no-ops.
    p.add_argument("--block-size", type=int, default=2500)
    p.add_argument("--dataset-topn", type=int, default=8)
    p.add_argument("--detail-topk", type=int, default=18)
    p.add_argument("--drop-partial-epoch", type=int, default=0)
    p.add_argument("--dataset-unknown-name", default="unknown")
    p.add_argument("--figsize-datasets", default="20,12")
    p.add_argument("--figsize-hardsamples", default="20,10")
    p.add_argument("--figsize-pose-repair", default="18,10")
    p.add_argument("--figsize-learning", default="20,12")
    return p


def main() -> int:
    args = build_argparser().parse_args()
    if matplotlib is None or plt is None:
        print("[ERROR] matplotlib is required", file=sys.stderr)
        return 3
    setup_matplotlib()
    while True:
        try:
            render_once(args)
        except Exception as exc:
            print(f"[ERROR] dashboard render failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            if args.once:
                return 2
        if args.once:
            return 0
        time.sleep(max(2.0, float(args.refresh)))


if __name__ == "__main__":
    raise SystemExit(main())
