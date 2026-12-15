#!/usr/bin/env python3
from __future__ import annotations

"""Read-only fixed-512 routing replay for Static V6C Phase II.

The frozen Static forward is run in FRONT mode first. Holo/GT geometry is built
only after that forward returns. Formal routing candidates use prediction-only
Workspace8 logits; GT is used solely for evaluation and two explicit oracle
ceilings. The 512-row manifest is deterministically split by manifest order:
first 256 calibration, last 256 evaluation. Evaluation never changes tau/cap.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from typing import Any, Iterable

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

import evaluate_static_gate12_u8_decision as gate12  # noqa: E402
from multiflowdock.data.static_trunk_labels import build_static_endpoint_labels  # noqa: E402
from multiflowdock.train.static_pocket_recovery_diagnostics import build_static_heavy_pocket_labels  # noqa: E402
from multiflowdock.train.static_trunk_losses import _static_complex_coverage  # noqa: E402

SHELLS = (
    ("lt4p5", 0.0, 4.5),
    ("4p5_6", 4.5, 6.0),
    ("6_7", 6.0, 7.0),
    ("7_8", 7.0, 8.0),
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _safe_div(num: float, den: float) -> float | None:
    return None if den <= 0 else float(num / den)


def _quantile(values: Iterable[float], p: float) -> float | None:
    xs = sorted(float(x) for x in values)
    if not xs:
        return None
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * float(p)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    w = pos - lo
    return xs[lo] * (1.0 - w) + xs[hi] * w


def _dist(values: Iterable[float]) -> dict[str, float | None]:
    xs = [float(x) for x in values]
    if not xs:
        return {k: None for k in ("mean", "p50", "p90", "p95", "p99", "max")}
    return {
        "mean": float(statistics.fmean(xs)),
        "p50": _quantile(xs, 0.50),
        "p90": _quantile(xs, 0.90),
        "p95": _quantile(xs, 0.95),
        "p99": _quantile(xs, 0.99),
        "max": max(xs),
    }


def _source_family(cache_root: str) -> str:
    text = str(cache_root).lower()
    if "apo2mol" in text:
        return "Apo2Mol"
    if "apobind" in text:
        return "APObind"
    return "Other"


def _flat_best_ids(score: torch.Tensor, valid: torch.Tensor, *, axis: str) -> torch.Tensor:
    """Deterministic best flat pair id for each valid residue or ligand atom."""
    A, R = score.shape
    valid_flat = torch.nonzero(valid.reshape(-1), as_tuple=False).view(-1)
    if valid_flat.numel() == 0:
        return valid_flat
    groups = (
        valid_flat.remainder(R)
        if axis == "residue"
        else torch.div(valid_flat, R, rounding_mode="floor")
    )
    group_count = R if axis == "residue" else A
    values = score.reshape(-1)[valid_flat]
    best = values.new_full((group_count,), -torch.inf)
    best.scatter_reduce_(0, groups, values, reduce="amax", include_self=True)
    sentinel = A * R
    tied = torch.where(
        values == best[groups], valid_flat, valid_flat.new_full(valid_flat.shape, sentinel)
    )
    best_ids = valid_flat.new_full((group_count,), sentinel)
    best_ids.scatter_reduce_(0, groups, tied, reduce="amin", include_self=True)
    return best_ids[best_ids != sentinel]


def _cap_with_protected(
    score: torch.Tensor,
    candidate: torch.Tensor,
    protected: torch.Tensor,
    cap: int,
) -> tuple[torch.Tensor, bool]:
    flat_score = score.reshape(-1)
    candidate_ids = torch.nonzero(candidate.reshape(-1), as_tuple=False).view(-1)
    protected_ids = torch.nonzero(protected.reshape(-1), as_tuple=False).view(-1)
    if protected_ids.numel() > int(cap):
        raise RuntimeError(
            f"WORKSPACE8_ANCHOR_CAP_INFEASIBLE unique_anchors={protected_ids.numel()} cap={cap}"
        )
    if candidate_ids.numel() <= int(cap):
        return candidate_ids, False
    remain = int(cap) - int(protected_ids.numel())
    nonprotected = candidate_ids[~protected.reshape(-1)[candidate_ids]]
    if remain > 0 and nonprotected.numel():
        order = torch.argsort(flat_score[nonprotected], descending=True, stable=True)[:remain]
        return torch.cat([protected_ids, nonprotected[order]]), True
    return protected_ids, True


def _replay_variant(
    *,
    model: Any,
    score: torch.Tensor,
    valid: torch.Tensor,
    lig_ids: torch.Tensor,
    broad_res_ids: torch.Tensor,
    variant: str,
    cap: int,
    tau_core: float = 0.0,
    tau_low: float = -0.5,
) -> dict[str, Any]:
    """Prediction-only routing replay. No target geometry is accepted."""
    old_cap = int(model.max_refined_edges)
    model.max_refined_edges = int(cap)
    try:
        if variant == "threshold_v1":
            li, ri, _, prov, diag = model._select_workspace8_edges(  # noqa: SLF001
                score,
                valid,
                lig_ids,
                broad_res_ids,
                threshold_logit=float(tau_core),
                selector_protocol="threshold_v1",
                return_provenance=True,
                return_diagnostics=True,
            )
            return {"lig": li, "res": ri, "provenance": prov, "diag": diag}
        if variant == "recall_safety_v1":
            li, ri, _, prov, diag = model._select_workspace8_edges(  # noqa: SLF001
                score,
                valid,
                lig_ids,
                broad_res_ids,
                threshold_logit=float(tau_core),
                selector_protocol="recall_safety_v1",
                tau_low_logit=float(tau_low),
                return_provenance=True,
                return_diagnostics=True,
            )
            return {"lig": li, "res": ri, "provenance": prov, "diag": diag}

        # Replay-only ablations. They intentionally do not become formal model
        # protocols: they isolate the value of residue and ligand anchors.
        A, R = score.shape
        valid = valid.to(torch.bool) & torch.isfinite(score)
        res_ids = _flat_best_ids(score, valid, axis="residue")
        lig_anchor_ids = _flat_best_ids(score, valid, axis="ligand")
        res_anchor = torch.zeros((A * R,), device=score.device, dtype=torch.bool)
        lig_anchor = torch.zeros_like(res_anchor)
        res_anchor[res_ids] = True
        if variant == "residue_ligand_anchor":
            lig_anchor[lig_anchor_ids] = True
        elif variant != "residue_anchor":
            raise ValueError(f"unknown replay variant {variant!r}")
        core = (valid & (score >= float(tau_core))).reshape(-1)
        protected = res_anchor | lig_anchor
        candidate = protected | core
        chosen, cap_applied = _cap_with_protected(
            score, candidate.reshape(A, R), protected.reshape(A, R), int(cap)
        )
        ll = torch.div(chosen, R, rounding_mode="floor")
        rr = chosen.remainder(R)
        prov = {
            "residue_anchor": res_anchor[chosen],
            "ligand_anchor": lig_anchor[chosen],
            "core": core[chosen],
            "boundary": torch.zeros_like(chosen, dtype=torch.bool),
        }
        diag = {
            "selector_protocol": variant,
            "configured_cap": float(cap),
            "tau_core": float(tau_core),
            "tau_low": float("nan"),
            "pre_cap_candidate_n": float(candidate.sum().item()),
            "post_cap_pair_n": float(chosen.numel()),
            "cap_applied": float(cap_applied),
            "residue_anchor_n": float(prov["residue_anchor"].sum().item()),
            "ligand_anchor_n": float(prov["ligand_anchor"].sum().item()),
            "unique_anchor_n": float(protected[chosen].sum().item()),
            "core_n": float(prov["core"].sum().item()),
            "boundary_n": 0.0,
            "anchor_cap_infeasible": 0.0,
        }
        return {"lig": lig_ids[ll], "res": broad_res_ids[rr], "provenance": prov, "diag": diag}
    finally:
        model.max_refined_edges = old_cap


def _score_matrix(output: Any, geom: dict[str, Any], broad_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = geom["d_res"].device
    broad_local = torch.nonzero(broad_mask, as_tuple=False).view(-1)
    broad_res_ids = geom["res_ids"][broad_local]
    A, Rb = int(geom["A"]), int(broad_res_ids.numel())
    score = torch.full((A, Rb), -torch.inf, device=device, dtype=torch.float32)
    valid = torch.zeros((A, Rb), device=device, dtype=torch.bool)
    if Rb == 0:
        return score, valid, broad_res_ids

    pf_batch = output.pairformer_edge_batch.to(device=device, dtype=torch.long).view(-1)
    m = pf_batch == 0
    pf_lig = output.pairformer_edge_lig_index.to(device=device, dtype=torch.long).view(-1)[m]
    pf_res = output.pairformer_edge_res_index.to(device=device, dtype=torch.long).view(-1)[m]
    ws = output.workspace8_pair_logits.to(device=device, dtype=torch.float32).view(-1)[m]
    cv = output.workspace8_pair_candidate_valid.to(device=device, dtype=torch.bool).view(-1)[m]
    if not (pf_lig.numel() == pf_res.numel() == ws.numel() == cv.numel()):
        raise RuntimeError("WORKSPACE8_PAIRFORMER_ALIGNMENT_FAILURE")

    lig_lut = torch.full((int(geom["lig_ids"].max().item()) + 1,), -1, device=device, dtype=torch.long)
    lig_lut[geom["lig_ids"]] = torch.arange(A, device=device)
    res_lut = torch.full((int(geom["res_ids"].max().item()) + 1,), -1, device=device, dtype=torch.long)
    local_broad_position = torch.full((int(geom["R"]),), -1, device=device, dtype=torch.long)
    local_broad_position[broad_local] = torch.arange(Rb, device=device)
    res_lut[geom["res_ids"]] = torch.arange(int(geom["R"]), device=device)
    ll = lig_lut[pf_lig]
    rr_full = res_lut[pf_res]
    rr = local_broad_position[rr_full]
    if bool(((ll < 0) | (rr < 0)).any()):
        raise RuntimeError("PAIRFORMER_BROAD_LOCAL_MAP_FAILED")
    score[ll, rr] = ws
    valid[ll, rr] = cv
    return score, valid, broad_res_ids


def _selected_masks(
    selection: dict[str, Any], geom: dict[str, Any]
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    device = geom["d_res"].device
    A, R = int(geom["A"]), int(geom["R"])
    pair = torch.zeros((A, R), device=device, dtype=torch.bool)
    residue = torch.zeros((R,), device=device, dtype=torch.bool)
    prov_masks = {k: torch.zeros((A, R), device=device, dtype=torch.bool) for k in ("residue_anchor", "ligand_anchor", "core", "boundary")}
    li = selection["lig"].to(device=device, dtype=torch.long).view(-1)
    ri = selection["res"].to(device=device, dtype=torch.long).view(-1)
    if li.numel() == 0:
        return pair, residue, prov_masks
    lig_lut = torch.full((int(geom["lig_ids"].max().item()) + 1,), -1, device=device, dtype=torch.long)
    lig_lut[geom["lig_ids"]] = torch.arange(A, device=device)
    res_lut = torch.full((int(geom["res_ids"].max().item()) + 1,), -1, device=device, dtype=torch.long)
    res_lut[geom["res_ids"]] = torch.arange(R, device=device)
    ll, rr = lig_lut[li], res_lut[ri]
    if bool(((ll < 0) | (rr < 0)).any()):
        raise RuntimeError("SELECTED_EDGE_LOCAL_MAP_FAILED")
    pair[ll, rr] = True
    residue[torch.unique(rr, sorted=False)] = True
    for name, aligned in selection["provenance"].items():
        aligned = aligned.to(device=device, dtype=torch.bool).view(-1)
        if aligned.numel() != li.numel():
            raise RuntimeError("PROVENANCE_ALIGNMENT_FAILURE")
        if bool(aligned.any()):
            prov_masks[name][ll[aligned], rr[aligned]] = True
    return pair, residue, prov_masks


def _counts_for_masks(
    *,
    selected_pair: torch.Tensor,
    selected_residue: torch.Tensor,
    broad_mask: torch.Tensor,
    geom: dict[str, Any],
    provenance: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    gt_res = geom["analysis_mask"] & (geom["d_res"] < 8.0)
    broad_gt_res = gt_res & broad_mask
    gt_pair = geom["pair_eval"] & (geom["pair_d"] < 8.0)
    broad_pair_mask = broad_mask.unsqueeze(0).expand(int(geom["A"]), -1)
    broad_gt_pair = gt_pair & broad_pair_mask
    selected_eval_pair = selected_pair & geom["pair_eval"]
    selected_eval_res = selected_residue & geom["analysis_mask"]
    out: dict[str, Any] = {
        "gt_res_n": int(gt_res.sum().item()),
        "broad_gt_res_n": int(broad_gt_res.sum().item()),
        "selected_gt_res_n": int((selected_residue & gt_res).sum().item()),
        "gt_pair_n": int(gt_pair.sum().item()),
        "broad_gt_pair_n": int(broad_gt_pair.sum().item()),
        "selected_gt_pair_n": int((selected_pair & gt_pair).sum().item()),
        "selected_pair_n": int(selected_pair.sum().item()),
        "selected_residue_n": int(selected_residue.sum().item()),
        "selected_pair_eval_n": int(selected_eval_pair.sum().item()),
        "selected_pair_ge8_n": int((selected_eval_pair & (geom["pair_d"] >= 8.0)).sum().item()),
        "selected_pair_ge10_n": int((selected_eval_pair & (geom["pair_d"] >= 10.0)).sum().item()),
        "selected_res_eval_n": int(selected_eval_res.sum().item()),
        "selected_res_ge8_n": int((selected_eval_res & (geom["d_res"] >= 8.0)).sum().item()),
        "selected_res_ge10_n": int((selected_eval_res & (geom["d_res"] >= 10.0)).sum().item()),
        "ligand_atom_covered_n": int(selected_pair.any(dim=1).sum().item()),
        "ligand_atom_evaluable_n": int((geom["pair_eval"] & broad_pair_mask).any(dim=1).sum().item()),
        "shell_res": {},
        "shell_pair": {},
        "anchor": {},
    }
    for name, lo, hi in SHELLS:
        target_res = geom["analysis_mask"] & (geom["d_res"] >= lo) & (geom["d_res"] < hi)
        target_pair = geom["pair_eval"] & (geom["pair_d"] >= lo) & (geom["pair_d"] < hi)
        out["shell_res"][name] = {
            "target_n": int(target_res.sum().item()),
            "hit_n": int((selected_residue & target_res).sum().item()),
        }
        out["shell_pair"][name] = {
            "target_n": int(target_pair.sum().item()),
            "hit_n": int((selected_pair & target_pair).sum().item()),
        }
    if provenance is not None:
        for source in ("residue_anchor", "ligand_anchor"):
            pm = provenance[source]
            pe = pm & geom["pair_eval"]
            out["anchor"][source] = {
                "n": int(pm.sum().item()),
                "eval_n": int(pe.sum().item()),
                "u8_n": int((pe & (geom["pair_d"] < 8.0)).sum().item()),
                "ge8_n": int((pe & (geom["pair_d"] >= 8.0)).sum().item()),
                "ge10_n": int((pe & (geom["pair_d"] >= 10.0)).sum().item()),
            }
        union = provenance["residue_anchor"] | provenance["ligand_anchor"]
        ue = union & geom["pair_eval"]
        out["anchor"]["unique"] = {
            "n": int(union.sum().item()),
            "eval_n": int(ue.sum().item()),
            "u8_n": int((ue & (geom["pair_d"] < 8.0)).sum().item()),
            "ge8_n": int((ue & (geom["pair_d"] >= 8.0)).sum().item()),
            "ge10_n": int((ue & (geom["pair_d"] >= 10.0)).sum().item()),
        }
    return out


def _oracle_selection(
    *,
    score: torch.Tensor,
    valid: torch.Tensor,
    broad_mask: torch.Tensor,
    broad_res_ids: torch.Tensor,
    geom: dict[str, Any],
    cap: int,
    anchor_constrained: bool,
) -> dict[str, Any]:
    A, Rb = score.shape
    broad_local = torch.nonzero(broad_mask, as_tuple=False).view(-1)
    gt_local = geom["pair_eval"][:, broad_local] & (geom["pair_d"][:, broad_local] < 8.0)
    protected = torch.zeros((A * Rb,), device=score.device, dtype=torch.bool)
    prov = {k: torch.zeros((A * Rb,), device=score.device, dtype=torch.bool) for k in ("residue_anchor", "ligand_anchor", "core", "boundary")}
    if anchor_constrained:
        rid = _flat_best_ids(score, valid, axis="residue")
        lid = _flat_best_ids(score, valid, axis="ligand")
        prov["residue_anchor"][rid] = True
        prov["ligand_anchor"][lid] = True
        protected = prov["residue_anchor"] | prov["ligand_anchor"]
        if protected.sum().item() > int(cap):
            raise RuntimeError("WORKSPACE8_ANCHOR_CAP_INFEASIBLE_ORACLE")
    chosen = torch.nonzero(protected, as_tuple=False).view(-1)
    remaining = int(cap) - int(chosen.numel())
    gt_ids = torch.nonzero(gt_local.reshape(-1), as_tuple=False).view(-1)
    if chosen.numel():
        gt_ids = gt_ids[~protected[gt_ids]]
    if remaining > 0 and gt_ids.numel():
        chosen = torch.cat([chosen, gt_ids[:remaining]])
    ll = torch.div(chosen, Rb, rounding_mode="floor") if chosen.numel() else chosen
    rr = chosen.remainder(Rb) if chosen.numel() else chosen
    selected_prov = {k: v[chosen] for k, v in prov.items()}
    return {
        "lig": geom["lig_ids"][ll],
        "res": broad_res_ids[rr],
        "provenance": selected_prov,
        "diag": {
            "configured_cap": float(cap),
            "pre_cap_candidate_n": float(protected.sum().item() + gt_ids.numel()),
            "post_cap_pair_n": float(chosen.numel()),
            "cap_applied": float((protected.sum().item() + gt_ids.numel()) > cap),
            "unique_anchor_n": float(protected.sum().item()),
        },
    }


def _prepare_analysis(batch: Any, output: Any, checkpoint: dict[str, Any]) -> tuple[dict[str, Any], torch.Tensor] | tuple[None, str]:
    device = output.s_lig.device
    endpoint = build_static_endpoint_labels(batch, device=device)
    if endpoint is None or not endpoint.valid:
        return None, "SKIP_ENDPOINT_INVALID"
    if int(endpoint.ligand_complex_valid.numel()) != 1:
        raise RuntimeError("ROUTING_REPLAY_REQUIRES_BATCH1")
    cfg_loss = gate12.loss_config(checkpoint, selector_diagnostics=False)
    eligible, _, _ = _static_complex_coverage(endpoint, cfg_loss, 1)
    if not bool(eligible[0].item()):
        return None, "SKIP_COVERAGE_INELIGIBLE"
    labels = build_static_heavy_pocket_labels(
        batch=batch,
        endpoint=endpoint,
        complex_eligible=eligible,
        positive_cutoff=8.0,
        core_cutoff=4.5,
        far_cutoff=10.0,
    )
    geom = gate12.build_geometry(batch=batch, endpoint=endpoint, labels=labels)
    gt_res = geom["analysis_mask"] & (geom["d_res"] < 8.0)
    if not bool(gt_res.any()):
        return None, "SKIP_NO_U8_POSITIVE"
    broad_global = output.broad_res_mask.to(device=device, dtype=torch.bool)
    broad_mask = broad_global[geom["res_ids"]]
    return geom, broad_mask


def _binary_average_precision(scores: torch.Tensor, positive: torch.Tensor) -> float | None:
    scores = scores.to(dtype=torch.float32).reshape(-1)
    positive = positive.to(dtype=torch.bool).reshape(-1)
    if scores.numel() == 0 or int(positive.sum().item()) == 0:
        return None
    order = torch.argsort(scores, descending=True, stable=True)
    ranked_positive = positive[order].to(dtype=torch.float32)
    cumulative_positive = torch.cumsum(ranked_positive, dim=0)
    ranks = torch.arange(
        1,
        int(ranked_positive.numel()) + 1,
        device=scores.device,
        dtype=torch.float32,
    )
    precision = cumulative_positive / ranks
    return float(
        (precision * ranked_positive).sum().item()
        / max(1, int(positive.sum().item()))
    )


def _score_ranking_diagnostics(
    *,
    score: torch.Tensor,
    valid: torch.Tensor,
    broad_mask: torch.Tensor,
    geom: dict[str, Any],
    top_cap: int = 1024,
    hard_k: int = 32,
    margin: float = 1.0,
) -> dict[str, Any]:
    """Threshold-free readability diagnostics for the frozen Workspace8 score."""

    broad_local = torch.nonzero(broad_mask, as_tuple=False).view(-1)
    pair_eval = geom["pair_eval"][:, broad_local].to(dtype=torch.bool)
    pair_distance = geom["pair_d"][:, broad_local].to(dtype=torch.float32)
    evaluable = valid.to(dtype=torch.bool) & pair_eval & torch.isfinite(score)
    values = score[evaluable].to(dtype=torch.float32)
    distances = pair_distance[evaluable]
    positive = distances < 8.0
    far_negative = distances >= 10.0
    positive_values = values[positive]
    far_values = values[far_negative]
    positive_n = int(positive_values.numel())
    far_n = int(far_values.numel())

    def _top_hits(k: int) -> int:
        if values.numel() == 0 or k <= 0:
            return 0
        chosen = torch.topk(
            values,
            k=min(int(k), int(values.numel())),
            largest=True,
            sorted=False,
        ).indices
        return int(positive[chosen].sum().item())

    hard_violation_n = 0
    hard_comparison_n = 0
    if positive_n > 0 and far_n > 0:
        hard_positive = torch.topk(
            positive_values,
            k=min(int(hard_k), positive_n),
            largest=False,
            sorted=True,
        ).values
        hard_negative = torch.topk(
            far_values,
            k=min(int(hard_k), far_n),
            largest=True,
            sorted=True,
        ).values
        margins = float(margin) - hard_positive[:, None] + hard_negative[None, :]
        hard_violation_n = int((margins > 0.0).sum().item())
        hard_comparison_n = int(margins.numel())

    return {
        "evaluable_pair_n": int(values.numel()),
        "u8_positive_n": positive_n,
        "ge10_negative_n": far_n,
        "u8_positive_score_sum": float(positive_values.sum().item()),
        "ge10_negative_score_sum": float(far_values.sum().item()),
        "u8_positive_ge0_n": int((positive_values >= 0.0).sum().item()),
        "ge10_negative_ge0_n": int((far_values >= 0.0).sum().item()),
        "top1024_positive_hit_n": _top_hits(int(top_cap)),
        "oracle_count_positive_hit_n": _top_hits(positive_n),
        "pair_average_precision": _binary_average_precision(values, positive),
        "hard_margin_violation_n": hard_violation_n,
        "hard_margin_comparison_n": hard_comparison_n,
        "hard_k": int(hard_k),
        "margin": float(margin),
    }


def _analyze_one(
    *,
    model: Any,
    output: Any,
    batch: Any,
    checkpoint: dict[str, Any],
    tau_lows: list[float],
    caps: list[int],
) -> dict[str, Any]:
    prepared = _prepare_analysis(batch, output, checkpoint)
    if prepared[0] is None:
        return {"status": prepared[1]}
    geom, broad_mask = prepared
    score, valid, broad_res_ids = _score_matrix(output, geom, broad_mask)
    broad_pair = broad_mask.unsqueeze(0).expand(int(geom["A"]), -1)
    broad_res_selected = broad_mask
    broad_counts = _counts_for_masks(
        selected_pair=broad_pair,
        selected_residue=broad_res_selected,
        broad_mask=broad_mask,
        geom=geom,
    )
    result: dict[str, Any] = {
        "status": "OK",
        "A": int(geom["A"]),
        "R": int(geom["R"]),
        "broad_residue_n": int(broad_mask.sum().item()),
        "broad_candidate_pair_n": int(valid.sum().item()),
        "cost_proxy": int(geom["A"] * int(broad_mask.sum().item())),
        "broad": broad_counts,
        "score_ranking_diagnostics": _score_ranking_diagnostics(
            score=score,
            valid=valid,
            broad_mask=broad_mask,
            geom=geom,
        ),
        "variants": {},
        "oracles": {},
    }
    for cap in caps:
        for variant in ("threshold_v1", "residue_anchor", "residue_ligand_anchor"):
            key = f"{variant}|cap={cap}"
            sel = _replay_variant(
                model=model,
                score=score,
                valid=valid,
                lig_ids=geom["lig_ids"],
                broad_res_ids=broad_res_ids,
                variant=variant,
                cap=cap,
            )
            pm, rm, prov = _selected_masks(sel, geom)
            result["variants"][key] = {
                "protocol": variant,
                "cap": int(cap),
                "tau_core": 0.0,
                "tau_low": None,
                "diag": sel["diag"],
                "counts": _counts_for_masks(
                    selected_pair=pm, selected_residue=rm, broad_mask=broad_mask, geom=geom, provenance=prov
                ),
            }
        for tau in tau_lows:
            key = f"recall_safety_v1|tau_low={tau:g}|cap={cap}"
            sel = _replay_variant(
                model=model,
                score=score,
                valid=valid,
                lig_ids=geom["lig_ids"],
                broad_res_ids=broad_res_ids,
                variant="recall_safety_v1",
                cap=cap,
                tau_low=tau,
            )
            pm, rm, prov = _selected_masks(sel, geom)
            result["variants"][key] = {
                "protocol": "recall_safety_v1",
                "cap": int(cap),
                "tau_core": 0.0,
                "tau_low": float(tau),
                "diag": sel["diag"],
                "counts": _counts_for_masks(
                    selected_pair=pm, selected_residue=rm, broad_mask=broad_mask, geom=geom, provenance=prov
                ),
            }
        for anchor_constrained, label in ((False, "pure_oracle"), (True, "anchor_constrained_oracle")):
            key = f"{label}|cap={cap}"
            sel = _oracle_selection(
                score=score,
                valid=valid,
                broad_mask=broad_mask,
                broad_res_ids=broad_res_ids,
                geom=geom,
                cap=cap,
                anchor_constrained=anchor_constrained,
            )
            pm, rm, prov = _selected_masks(sel, geom)
            result["oracles"][key] = {
                "cap": int(cap),
                "anchor_constrained": bool(anchor_constrained),
                "diag": sel["diag"],
                "counts": _counts_for_masks(
                    selected_pair=pm, selected_residue=rm, broad_mask=broad_mask, geom=geom, provenance=prov
                ),
            }
    return result


def _aggregate_score_ranking_diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    blocks = [
        row["score_ranking_diagnostics"]
        for row in rows
        if row.get("status") == "OK" and isinstance(row.get("score_ranking_diagnostics"), dict)
    ]
    if not blocks:
        return {"complex_n": 0}

    def _sum_int(key: str) -> int:
        return sum(int(block.get(key, 0)) for block in blocks)

    def _sum_float(key: str) -> float:
        return sum(float(block.get(key, 0.0)) for block in blocks)

    positive_n = _sum_int("u8_positive_n")
    far_n = _sum_int("ge10_negative_n")
    ap_values = [
        float(block["pair_average_precision"])
        for block in blocks
        if block.get("pair_average_precision") is not None
    ]
    positive_mean = _safe_div(_sum_float("u8_positive_score_sum"), positive_n)
    far_mean = _safe_div(_sum_float("ge10_negative_score_sum"), far_n)
    return {
        "complex_n": len(blocks),
        "evaluable_pair_n": _sum_int("evaluable_pair_n"),
        "u8_positive_n": positive_n,
        "ge10_negative_n": far_n,
        "pair_average_precision_macro": (
            float(statistics.fmean(ap_values)) if ap_values else None
        ),
        "pair_average_precision_complex_n": len(ap_values),
        "score_only_top1024_u8_recall": _safe_div(
            _sum_int("top1024_positive_hit_n"), positive_n
        ),
        "score_only_oracle_count_u8_recall": _safe_div(
            _sum_int("oracle_count_positive_hit_n"), positive_n
        ),
        "u8_positive_logit_mean": positive_mean,
        "ge10_negative_logit_mean": far_mean,
        "u8_vs_ge10_logit_gap": (
            None if positive_mean is None or far_mean is None else positive_mean - far_mean
        ),
        "u8_threshold0_recall": _safe_div(
            _sum_int("u8_positive_ge0_n"), positive_n
        ),
        "ge10_threshold0_false_positive_rate": _safe_div(
            _sum_int("ge10_negative_ge0_n"), far_n
        ),
        "hard_margin_violation_rate": _safe_div(
            _sum_int("hard_margin_violation_n"),
            _sum_int("hard_margin_comparison_n"),
        ),
        "hard_margin_comparison_n": _sum_int("hard_margin_comparison_n"),
        "hard_k": int(blocks[0].get("hard_k", 32)),
        "margin": float(blocks[0].get("margin", 1.0)),
    }


def _aggregate_counts(items: list[dict[str, Any]]) -> dict[str, Any]:
    if not items:
        return {"complex_n": 0}
    sumkey = lambda k: sum(int(x.get(k, 0)) for x in items)
    out: dict[str, Any] = {
        "complex_n": len(items),
        "broad_u8_residue_recall_ceiling": _safe_div(sumkey("broad_gt_res_n"), sumkey("gt_res_n")),
        "broad_u8_pair_recall_ceiling": _safe_div(sumkey("broad_gt_pair_n"), sumkey("gt_pair_n")),
        "sparse_given_broad_residue_recall": _safe_div(sumkey("selected_gt_res_n"), sumkey("broad_gt_res_n")),
        "sparse_given_broad_pair_recall": _safe_div(sumkey("selected_gt_pair_n"), sumkey("broad_gt_pair_n")),
        "end_to_end_u8_residue_recall": _safe_div(sumkey("selected_gt_res_n"), sumkey("gt_res_n")),
        "end_to_end_u8_pair_recall": _safe_div(sumkey("selected_gt_pair_n"), sumkey("gt_pair_n")),
        "pair_ge8_pollution": _safe_div(sumkey("selected_pair_ge8_n"), sumkey("selected_pair_eval_n")),
        "pair_ge10_pollution": _safe_div(sumkey("selected_pair_ge10_n"), sumkey("selected_pair_eval_n")),
        "residue_ge8_pollution": _safe_div(sumkey("selected_res_ge8_n"), sumkey("selected_res_eval_n")),
        "residue_ge10_pollution": _safe_div(sumkey("selected_res_ge10_n"), sumkey("selected_res_eval_n")),
        "ligand_atom_coverage": _safe_div(sumkey("ligand_atom_covered_n"), sumkey("ligand_atom_evaluable_n")),
        "selected_pair_count": _dist(x["selected_pair_n"] for x in items),
        "selected_residue_count": _dist(x["selected_residue_n"] for x in items),
        "shell_residue_recall": {},
        "shell_pair_recall": {},
        "anchors": {},
    }
    for name, _, _ in SHELLS:
        rt = sum(int(x["shell_res"][name]["target_n"]) for x in items)
        rh = sum(int(x["shell_res"][name]["hit_n"]) for x in items)
        pt = sum(int(x["shell_pair"][name]["target_n"]) for x in items)
        ph = sum(int(x["shell_pair"][name]["hit_n"]) for x in items)
        out["shell_residue_recall"][name] = _safe_div(rh, rt)
        out["shell_pair_recall"][name] = _safe_div(ph, pt)
    for source in ("residue_anchor", "ligand_anchor", "unique"):
        blocks = [x.get("anchor", {}).get(source, {}) for x in items]
        n = sum(int(x.get("n", 0)) for x in blocks)
        ev = sum(int(x.get("eval_n", 0)) for x in blocks)
        out["anchors"][source] = {
            "n": n,
            "mean_per_complex": n / len(items),
            "u8_frac": _safe_div(sum(int(x.get("u8_n", 0)) for x in blocks), ev),
            "ge8_pollution": _safe_div(sum(int(x.get("ge8_n", 0)) for x in blocks), ev),
            "ge10_pollution": _safe_div(sum(int(x.get("ge10_n", 0)) for x in blocks), ev),
        }
    return out


def _aggregate_variant(rows: list[dict[str, Any]], key: str, *, oracle: bool = False) -> dict[str, Any]:
    owner = "oracles" if oracle else "variants"
    blocks = [r[owner][key] for r in rows if r.get("status") == "OK" and key in r.get(owner, {})]
    counts = [b["counts"] for b in blocks]
    out = _aggregate_counts(counts)
    if not blocks:
        return out
    out.update({k: blocks[0].get(k) for k in ("protocol", "cap", "tau_core", "tau_low", "anchor_constrained") if k in blocks[0]})
    out["cap_hit_frac"] = float(statistics.fmean(float(b["diag"].get("cap_applied", 0.0)) for b in blocks))
    out["pre_cap_candidate_count"] = _dist(float(b["diag"].get("pre_cap_candidate_n", 0.0)) for b in blocks)
    return out


def _subgroup_summary(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    ok = [r for r in rows if r.get("status") == "OK"]
    if not ok:
        return {}
    cost_threshold = _quantile([r["cost_proxy"] for r in ok], 0.75)
    groups: dict[str, list[dict[str, Any]]] = {
        "Apo2Mol": [r for r in ok if r.get("source_family") == "Apo2Mol"],
        "APObind": [r for r in ok if r.get("source_family") == "APObind"],
        "high_cost_p75": [r for r in ok if cost_threshold is not None and r["cost_proxy"] >= cost_threshold],
    }
    return {
        name: {
            "cost_threshold": cost_threshold if name == "high_cost_p75" else None,
            "summary": _aggregate_variant(group, key),
        }
        for name, group in groups.items()
    }


def _pareto(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def val(p: dict[str, Any], key: str, default: float) -> float:
        x = p.get(key)
        return default if x is None else float(x)

    front = []
    for p in points:
        dominated = False
        for q in points:
            if q is p:
                continue
            better_or_equal = (
                val(q, "sparse_given_broad_residue_recall", -1) >= val(p, "sparse_given_broad_residue_recall", -1)
                and val(q, "sparse_given_broad_pair_recall", -1) >= val(p, "sparse_given_broad_pair_recall", -1)
                and val(q, "pair_ge10_pollution", 1e9) <= val(p, "pair_ge10_pollution", 1e9)
                and val(q, "cap_hit_frac", 1e9) <= val(p, "cap_hit_frac", 1e9)
                and val(q.get("selected_pair_count", {}), "mean", 1e9) <= val(p.get("selected_pair_count", {}), "mean", 1e9)
            )
            strictly = (
                val(q, "sparse_given_broad_pair_recall", -1) > val(p, "sparse_given_broad_pair_recall", -1)
                or val(q, "pair_ge10_pollution", 1e9) < val(p, "pair_ge10_pollution", 1e9)
                or val(q.get("selected_pair_count", {}), "mean", 1e9) < val(p.get("selected_pair_count", {}), "mean", 1e9)
            )
            if better_or_equal and strictly:
                dominated = True
                break
        if not dominated:
            front.append(p)
    return front


def choose_calibration(calibration_summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    points = []
    for key, summary in calibration_summaries.items():
        if summary.get("protocol") != "recall_safety_v1" or summary.get("complex_n", 0) <= 0:
            continue
        points.append({"variant_key": key, **summary})
    if not points:
        raise RuntimeError("NO_RECALL_SAFETY_CALIBRATION_POINTS")
    best_pair = max(float(p.get("sparse_given_broad_pair_recall") or 0.0) for p in points)
    # Explicit engineering suggestion, not a pass threshold: stay within 0.5
    # percentage points of the best calibration pair recall, then prefer lower
    # capacity/pollution/pair count. Evaluation is never consulted here.
    near = [p for p in points if best_pair - float(p.get("sparse_given_broad_pair_recall") or 0.0) <= 0.005]
    near.sort(
        key=lambda p: (
            int(p.get("cap", 10**9)),
            float(p.get("pair_ge10_pollution") if p.get("pair_ge10_pollution") is not None else 1e9),
            float(p.get("selected_pair_count", {}).get("mean") or 1e9),
            -float(p.get("tau_low") if p.get("tau_low") is not None else -1e9),
        )
    )
    chosen = near[0]
    return {
        "selection_scope": "calibration_manifest_indices_0_255_only",
        "rule": "maximize pair recall; retain points within 0.005 absolute of best, then prefer smaller cap, lower >=10A pollution, fewer pairs, and higher tau_low",
        "not_a_pass_threshold": True,
        "best_calibration_pair_recall": best_pair,
        "chosen_variant_key": chosen["variant_key"],
        "chosen": {
            "tau_low": chosen.get("tau_low"),
            "tau_core": chosen.get("tau_core"),
            "cap": chosen.get("cap"),
        },
        "pareto_frontier": [
            {
                "variant_key": p["variant_key"],
                "tau_low": p.get("tau_low"),
                "cap": p.get("cap"),
                "sparse_given_broad_residue_recall": p.get("sparse_given_broad_residue_recall"),
                "sparse_given_broad_pair_recall": p.get("sparse_given_broad_pair_recall"),
                "pair_ge8_pollution": p.get("pair_ge8_pollution"),
                "pair_ge10_pollution": p.get("pair_ge10_pollution"),
                "selected_pair_mean": p.get("selected_pair_count", {}).get("mean"),
                "cap_hit_frac": p.get("cap_hit_frac"),
            }
            for p in _pareto(points)
        ],
    }


def split_fixed512_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    indices = sorted(int(r["manifest_index"]) for r in rows)
    if indices != list(range(512)):
        raise RuntimeError("FIXED512_SPLIT_REQUIRES_EXACT_MANIFEST_INDICES_0_511")
    calibration = [r for r in rows if int(r["manifest_index"]) < 256]
    evaluation = [r for r in rows if int(r["manifest_index"]) >= 256]
    if {int(r["manifest_index"]) for r in calibration} & {int(r["manifest_index"]) for r in evaluation}:
        raise RuntimeError("CALIBRATION_EVALUATION_SPLIT_OVERLAP")
    return calibration, evaluation


def _finalize(rows: list[dict[str, Any]], args: argparse.Namespace, outdir: Path, *, metadata: dict[str, Any]) -> None:
    rows = sorted(rows, key=lambda r: int(r["manifest_index"]))
    if bool(getattr(args, "fixed64_overfit_diagnostic", False)):
        indices = [int(row["manifest_index"]) for row in rows]
        if indices != list(range(64)):
            raise RuntimeError("FIXED64_OVERFIT_REPLAY_REQUIRES_EXACT_INDICES_0_63")
        ok_rows = [row for row in rows if row.get("status") == "OK"]
        variant_keys = sorted({key for row in ok_rows for key in row.get("variants", {})})
        oracle_keys = sorted({key for row in ok_rows for key in row.get("oracles", {})})
        summary = {
            **metadata,
            "diagnostic_contract": "static-v6c-workspace8-fixed64-overfit-replay-v1",
            "status_counts": {
                status: sum(row.get("status") == status for row in rows)
                for status in sorted({row.get("status") for row in rows})
            },
            "all64_variants": {
                key: _aggregate_variant(ok_rows, key) for key in variant_keys
            },
            "all64_oracles": {
                key: _aggregate_variant(ok_rows, key, oracle=True)
                for key in oracle_keys
            },
            "score_ranking_diagnostics": _aggregate_score_ranking_diagnostics(ok_rows),
        }
        per_path = outdir / "routing_replay_per_complex.jsonl"
        with per_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        (outdir / "routing_replay_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return
    calibration_all, evaluation_all = split_fixed512_rows(rows)
    calibration = [r for r in calibration_all if r.get("status") == "OK"]
    evaluation = [r for r in evaluation_all if r.get("status") == "OK"]
    variant_keys = sorted({k for r in calibration for k in r.get("variants", {})})
    calibration_summaries = {k: _aggregate_variant(calibration, k) for k in variant_keys}
    oracle_keys = sorted({k for r in calibration for k in r.get("oracles", {})})
    oracle_calibration = {k: _aggregate_variant(calibration, k, oracle=True) for k in oracle_keys}
    decision = choose_calibration(calibration_summaries)
    chosen_key = decision["chosen_variant_key"]
    chosen_eval = _aggregate_variant(evaluation, chosen_key)
    chosen_cap = int(decision["chosen"]["cap"])
    baseline_key = f"threshold_v1|cap={chosen_cap}"
    baseline_eval = _aggregate_variant(evaluation, baseline_key)
    evaluation_report = {
        "selection_frozen_from_calibration": decision["chosen"],
        "chosen_variant_key": chosen_key,
        "evaluation_manifest_indices": [256, 511],
        "evaluation_tuning_performed": False,
        "selected": chosen_eval,
        "threshold_v1_reference_same_cap": baseline_eval,
        "subgroups": _subgroup_summary(evaluation, chosen_key),
    }
    # Broad ceiling is independent of routing variant; aggregate using any
    # selected variant's counts because denominators are carried in each block.
    broad_summary = _aggregate_variant(calibration + evaluation, chosen_key)
    summary = {
        **metadata,
        "status_counts": {status: sum(r.get("status") == status for r in rows) for status in sorted({r.get("status") for r in rows})},
        "split_contract": {"calibration": "manifest_index 0..255", "evaluation": "manifest_index 256..511"},
        "broad_ceiling": {
            "u8_residue_recall": broad_summary.get("broad_u8_residue_recall_ceiling"),
            "u8_pair_recall": broad_summary.get("broad_u8_pair_recall_ceiling"),
        },
        "calibration_variants": calibration_summaries,
        "calibration_oracles": oracle_calibration,
        "decision": decision,
        "evaluation": evaluation_report,
        "score_ranking_diagnostics": {
            "calibration": _aggregate_score_ranking_diagnostics(calibration),
            "evaluation": _aggregate_score_ranking_diagnostics(evaluation),
        },
    }
    per_path = outdir / "routing_replay_per_complex.jsonl"
    with per_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    (outdir / "routing_replay_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (outdir / "calibration_decision.json").write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8")
    (outdir / "evaluation_report.json").write_text(json.dumps(evaluation_report, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fixed-512 read-only Phase-II routing replay")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--cache-root", action="append", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--manifest-size", type=int, default=512)
    p.add_argument("--manifest-strategy", choices=("random", "cost_stratified", "high_cost"), default="cost_stratified")
    p.add_argument("--tau-low", action="append", type=float, default=[])
    p.add_argument("--caps", default="768,1024")
    p.add_argument("--device", default="cuda")
    p.add_argument("--devices", default="")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--progress-every", type=int, default=16)
    p.add_argument("--fixed64-overfit-diagnostic", action="store_true")
    p.add_argument("--num-shards", type=int, default=1, help=argparse.SUPPRESS)
    p.add_argument("--shard-index", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--worker", type=int, default=0, help=argparse.SUPPRESS)
    return p.parse_args()


def _resolved_grid(args: argparse.Namespace) -> tuple[list[float], list[int]]:
    tau = args.tau_low or [-0.25, -0.5, -0.75, -1.0, -1.5]
    tau = sorted(set(float(x) for x in tau), reverse=True)
    if any(x > 0.0 for x in tau):
        raise ValueError("tau_low must be <= tau_core=0")
    caps = [int(x.strip()) for x in str(args.caps).split(",") if x.strip()]
    if not caps or any(x <= 0 for x in caps):
        raise ValueError("invalid caps")
    return tau, sorted(set(caps))


def _run_worker(args: argparse.Namespace) -> list[dict[str, Any]]:
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA_REQUESTED_BUT_UNAVAILABLE")
    tau_lows, caps = _resolved_grid(args)
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    roots = [str(Path(x).expanduser().resolve()) for x in args.cache_root]
    manifest_path = Path(args.manifest).expanduser().resolve()
    rows_all = gate12.load_manifest(manifest_path)
    expected_size = 64 if bool(args.fixed64_overfit_diagnostic) else 512
    if int(args.manifest_size) != expected_size:
        raise RuntimeError(
            f"ROUTING_REPLAY_MANIFEST_SIZE_MISMATCH:expected={expected_size}:actual={args.manifest_size}"
        )
    gate12.validate_manifest(
        rows_all,
        roots,
        expected_size=expected_size,
        expected_strategy=str(args.manifest_strategy),
    )
    indexed = [(i, row) for i, row in enumerate(rows_all) if i % int(args.num_shards) == int(args.shard_index)]
    if not indexed:
        raise RuntimeError("EMPTY_SHARD")
    checkpoint_pre, _ = gate12.checkpoint_static_state(checkpoint_path)
    cfg_pre = gate12.checkpoint_cfg_ns(checkpoint_pre)
    seed_sidecar = gate12.resolve_clean_seed_contract(checkpoint_pre, checkpoint_path, cfg_pre)
    first_item = next(gate12.manifest_items_with_clean_seed([indexed[0][1]], seed_sidecar))
    checkpoint, model, cfg, seed_sidecar = gate12.build_model_and_cfg(checkpoint_path, device, first_item)
    items = gate12.manifest_items_with_clean_seed([row for _, row in indexed], seed_sidecar)
    results = []
    with torch.no_grad():
        for local_i, ((manifest_index, manifest_row), item) in enumerate(zip(indexed, items), start=1):
            batch = gate12.prepare_batch(item, device)
            kwargs = gate12.static_kwargs(batch, device, cfg)
            # Read-only FRONT forward: generate Broad/Pairformer/Workspace scores
            # without running any Sparse selector. No GT has been built yet.
            kwargs["workspace8_stage"] = "FRONT"
            kwargs["workspace8_selector_protocol"] = "threshold_v1"
            kwargs["workspace8_tau_low_logit"] = -0.5
            with gate12.autocast_context(device):
                output = model(**kwargs)
            stats = _analyze_one(
                model=model,
                output=output,
                batch=batch,
                checkpoint=checkpoint,
                tau_lows=tau_lows,
                caps=caps,
            )
            cache_root = str(item.meta.get("source_cache_root", manifest_row.get("cache_root", "")))
            results.append({
                "manifest_index": int(manifest_index),
                "split": (
                    "overfit64"
                    if bool(args.fixed64_overfit_diagnostic)
                    else ("calibration" if int(manifest_index) < 256 else "evaluation")
                ),
                "complex_id": str(item.complex_id),
                "cache_root": cache_root,
                "source_family": _source_family(cache_root),
                **stats,
            })
            if args.progress_every > 0 and local_i % int(args.progress_every) == 0:
                print(f"[PHASE2_REPLAY] shard={args.shard_index}/{args.num_shards} {local_i}/{len(indexed)}", flush=True)
    return results


def _write_support_files(args: argparse.Namespace, outdir: Path, rows_manifest: list[dict[str, Any]], metadata: dict[str, Any]) -> None:
    with (outdir / "manifest_snapshot.jsonl").open("w", encoding="utf-8") as f:
        for i, row in enumerate(rows_manifest):
            split = "overfit64" if bool(args.fixed64_overfit_diagnostic) else ("calibration" if i < 256 else "evaluation")
            f.write(json.dumps({"manifest_index": i, "split": split, **row}, ensure_ascii=False, separators=(",", ":")) + "\n")
    (outdir / "command.json").write_text(json.dumps({"argv": sys.argv, "cwd": os.getcwd()}, indent=2, ensure_ascii=False), encoding="utf-8")
    (outdir / "runtime.json").write_text(json.dumps({
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "timestamp_unix": time.time(),
        **metadata,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    hashes = {
        "checkpoint_sha256": _sha256(Path(args.checkpoint).expanduser().resolve()),
        "manifest_sha256": _sha256(Path(args.manifest).expanduser().resolve()),
        "replay_script_sha256": _sha256(Path(__file__).resolve()),
        "gate12_script_sha256": _sha256((PROJECT_ROOT / "scripts/evaluate_static_gate12_u8_decision.py").resolve()),
    }
    (outdir / "evidence_hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")


def _single_or_worker(args: argparse.Namespace) -> int:
    outdir = Path(args.output_dir).expanduser().resolve()
    if outdir.exists() and any(outdir.iterdir()):
        raise RuntimeError(f"OUTPUT_DIR_NOT_EMPTY:{outdir}")
    outdir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    rows = _run_worker(args)
    if args.worker:
        with (outdir / "worker_rows.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        return 0
    manifest_rows = gate12.load_manifest(Path(args.manifest).expanduser().resolve())
    metadata = {
        "checkpoint": str(Path(args.checkpoint).expanduser().resolve()),
        "manifest": str(Path(args.manifest).expanduser().resolve()),
        "elapsed_sec": time.time() - start,
        "device": str(args.device),
        "tau_lows": _resolved_grid(args)[0],
        "caps": _resolved_grid(args)[1],
        "no_leak_contract": "GT/holo built only after frozen FRONT forward; formal selectors receive prediction-only logits/validity/indices/config",
    }
    _finalize(rows, args, outdir, metadata=metadata)
    _write_support_files(args, outdir, manifest_rows, metadata)
    (outdir / "run.log").write_text("[PASS] fixed512 Phase-II routing replay completed\n", encoding="utf-8")
    print(f"OUTPUT_DIR={outdir}")
    return 0


def _orchestrate(args: argparse.Namespace) -> int:
    gpu_ids = [x.strip() for x in str(args.devices).split(",") if x.strip()]
    if not gpu_ids:
        return _single_or_worker(args)
    outdir = Path(args.output_dir).expanduser().resolve()
    if outdir.exists() and any(outdir.iterdir()):
        raise RuntimeError(f"OUTPUT_DIR_NOT_EMPTY:{outdir}")
    outdir.mkdir(parents=True, exist_ok=True)
    shards = outdir / "shards"
    shards.mkdir()
    tau_lows, caps = _resolved_grid(args)
    processes = []
    start = time.time()
    for i, gpu in enumerate(gpu_ids):
        shard_out = shards / f"shard{i}"
        log_path = outdir / f"gpu{gpu}_shard{i}.log"
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--checkpoint", args.checkpoint,
            "--manifest", args.manifest,
            "--manifest-size", str(args.manifest_size),
            "--manifest-strategy", args.manifest_strategy,
            "--device", "cuda",
            "--output-dir", str(shard_out),
            "--progress-every", str(args.progress_every),
            "--num-shards", str(len(gpu_ids)),
            "--shard-index", str(i),
            "--worker", "1",
            "--caps", ",".join(str(x) for x in caps),
        ]
        if bool(args.fixed64_overfit_diagnostic):
            cmd.append("--fixed64-overfit-diagnostic")
        for tau in tau_lows:
            cmd += ["--tau-low", str(tau)]
        for root in args.cache_root:
            cmd += ["--cache-root", root]
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = gpu
        fh = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
        processes.append((i, proc, fh))
        print(f"[LAUNCH] shard={i} physical_gpu={gpu} pid={proc.pid}", flush=True)
    failures = []
    for i, proc, fh in processes:
        rc = proc.wait()
        fh.close()
        if rc != 0:
            failures.append((i, rc))
    if failures:
        raise RuntimeError(f"SHARD_FAILURES:{failures}")
    merged = []
    seen = set()
    for i in range(len(gpu_ids)):
        p = shards / f"shard{i}" / "worker_rows.jsonl"
        for line in p.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            idx = int(row["manifest_index"])
            if idx in seen:
                raise RuntimeError(f"DUPLICATE_MANIFEST_INDEX:{idx}")
            seen.add(idx)
            merged.append(row)
    expected_size = 64 if bool(args.fixed64_overfit_diagnostic) else 512
    if len(merged) != expected_size or seen != set(range(expected_size)):
        raise RuntimeError(
            f"MERGE_EXPECTED_FIXED{expected_size}_GOT:{len(merged)}"
        )
    manifest_rows = gate12.load_manifest(Path(args.manifest).expanduser().resolve())
    metadata = {
        "checkpoint": str(Path(args.checkpoint).expanduser().resolve()),
        "manifest": str(Path(args.manifest).expanduser().resolve()),
        "elapsed_sec": time.time() - start,
        "devices": gpu_ids,
        "tau_lows": tau_lows,
        "caps": caps,
        "no_leak_contract": "GT/holo built only after frozen FRONT forward; formal selectors receive prediction-only logits/validity/indices/config",
    }
    _finalize(merged, args, outdir, metadata=metadata)
    _write_support_files(args, outdir, manifest_rows, metadata)
    with (outdir / "run.log").open("w", encoding="utf-8") as f:
        f.write("[PASS] fixed512 Phase-II routing replay completed via multi-GPU shards\n")
        for gpu in gpu_ids:
            f.write(f"gpu={gpu}\n")
    print(f"OUTPUT_DIR={outdir}")
    return 0


def main() -> int:
    args = parse_args()
    if not (0 <= int(args.shard_index) < int(args.num_shards)):
        raise ValueError("INVALID_SHARD_CONFIG")
    if args.devices and args.worker:
        raise ValueError("WORKER_MUST_NOT_RECEIVE_DEVICES")
    return _orchestrate(args)


if __name__ == "__main__":
    raise SystemExit(main())
