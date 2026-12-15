from __future__ import annotations

"""Anchor-free, loss-only diagnostics and labels for pocket residues.

Holo-aligned heavy atoms are consumed only after Static forward has completed.
They may construct targets and metrics, but never Broad/Pairformer/Sparse edges.
"""

from dataclasses import dataclass
from typing import Any, Dict

import torch

from multiflowdock.data.static_trunk_labels import StaticEndpointLabels
from multiflowdock.models.static_trunk_types import StaticApoLigandPriorOutput


STATIC_POCKET_RECOVERY_BUDGETS: tuple[int, ...] = (16, 24, 32, 48, 64, 96)


@dataclass
class StaticHeavyPocketLabels:
    residue_dmin: torch.Tensor
    mapped_mask: torch.Tensor
    positive_mask: torch.Tensor
    core_mask: torch.Tensor
    shell_mask: torch.Tensor
    far_mask: torch.Tensor
    evaluable_complex: torch.Tensor
    stats: Dict[str, float]


def stable_heavy_atom_cdist(
    x: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    """Compute float32 Euclidean distances independently of matrix shape.

    CUDA's default ``torch.cdist`` policy may switch to a matrix-multiplication
    implementation when either point count exceeds 25.  The same physical pair
    can then differ slightly depending on whether the caller supplied the full
    protein or a predicted Broad subset.  Workspace8 treats whole-protein and
    Broad-restricted heavy-atom reductions as one authoritative geometry, so
    use the direct Euclidean kernel in both paths.
    """
    return torch.cdist(
        x.to(dtype=torch.float32),
        y.to(dtype=torch.float32),
        p=2.0,
        compute_mode="donot_use_mm_for_euclid_dist",
    )


def _raw_keys() -> tuple[str, ...]:
    keys = [
        "static_pocket_batch_complex_n",
        "static_pocket_tensor_contract_n",
        "static_pocket_same_frame_n",
        "static_pocket_evaluable_n",
        "static_pocket_nonfinite_score_n",
        "static_pocket_endpoint_res_n",
        "static_pocket_mapped_res_n",
        "static_pocket_positive_res_n",
        "static_pocket_core_res_n",
        "static_pocket_shell_res_n",
        "static_pocket_far_res_n",
        "static_pocket_route_eval_n",
        "static_pocket_route_ap_sum",
        "static_pocket_route_strict_eval_n",
        "static_pocket_route_strict_ap_sum",
        "static_pocket_final_eval_n",
        "static_pocket_final_ap_sum",
        "static_pocket_final_strict_eval_n",
        "static_pocket_final_strict_ap_sum",
        "static_pocket_local_exact_eval_n",
        "static_pocket_local_exact_ap_sum",
        "static_pocket_local_strict_eval_n",
        "static_pocket_local_strict_ap_sum",
        "static_pocket_good_far_gap_sum",
        "static_pocket_good_far_gap_n",
        "static_pocket_good_beats_far_n",
        "static_pocket_best_positive_far_gap_sum",
        "static_pocket_best_positive_far_gap_n",
        "static_pocket_best_positive_beats_far_n",
        "static_pocket_worst_positive_far_gap_sum",
        "static_pocket_worst_positive_far_gap_n",
        "static_pocket_worst_positive_beats_far_n",
        "static_pocket_positive_p10_far_gap_sum",
        "static_pocket_positive_p10_far_gap_n",
        "static_pocket_positive_p10_beats_far_n",
        "static_pocket_positive_p25_far_gap_sum",
        "static_pocket_positive_p25_far_gap_n",
        "static_pocket_positive_p25_beats_far_n",
        "static_pocket_positive_p50_far_gap_sum",
        "static_pocket_positive_p50_far_gap_n",
        "static_pocket_positive_p50_beats_far_n",
        "static_pocket_broad_eval_n",
        "static_pocket_broad_gt_n",
        "static_pocket_broad_hit_n",
        "static_pocket_broad_recall_sum",
        "static_pocket_broad_res_n",
    ]
    for budget in STATIC_POCKET_RECOVERY_BUDGETS:
        prefix = f"static_pocket_top{budget}"
        keys.extend(
            [
                f"{prefix}_eval_n",
                f"{prefix}_pred_n",
                f"{prefix}_gt_n",
                f"{prefix}_hit_n",
                f"{prefix}_precision_sum",
                f"{prefix}_recall_sum",
                f"{prefix}_f1_sum",
                f"{prefix}_core_n",
                f"{prefix}_core_hit_n",
                f"{prefix}_far_pred_n",
                f"{prefix}_strict_eval_n",
                f"{prefix}_strict_pred_n",
                f"{prefix}_strict_gt_n",
                f"{prefix}_strict_hit_n",
                f"{prefix}_strict_precision_sum",
                f"{prefix}_strict_recall_sum",
                f"{prefix}_strict_f1_sum",
                f"{prefix}_strict_far_pred_n",
            ]
        )
    return tuple(keys)


STATIC_POCKET_RECOVERY_RAW_KEYS: tuple[str, ...] = _raw_keys()


def _put_ratio(
    stats: Dict[str, float], key: str, numerator: float, denominator: float
) -> None:
    denominator = float(denominator)
    if denominator <= 0.0:
        stats.pop(key, None)
    else:
        stats[key] = float(numerator) / denominator


def derive_static_pocket_recovery_rates(stats: Dict[str, float]) -> None:
    """Derive JSON-safe rates from fixed DDP-summed raw fields."""

    if "static_pocket_batch_complex_n" not in stats:
        return
    batch_n = float(stats.get("static_pocket_batch_complex_n", 0.0))
    eval_n = float(stats.get("static_pocket_evaluable_n", 0.0))
    _put_ratio(
        stats,
        "static_pocket_tensor_contract_frac",
        stats.get("static_pocket_tensor_contract_n", 0.0),
        batch_n,
    )
    _put_ratio(stats, "static_pocket_evaluable_frac", eval_n, batch_n)
    _put_ratio(
        stats,
        "static_pocket_nonfinite_score_frac",
        stats.get("static_pocket_nonfinite_score_n", 0.0),
        eval_n,
    )
    _put_ratio(
        stats,
        "static_pocket_mapping_coverage",
        stats.get("static_pocket_mapped_res_n", 0.0),
        stats.get("static_pocket_endpoint_res_n", 0.0),
    )
    _put_ratio(
        stats,
        "static_pocket_route_ap",
        stats.get("static_pocket_route_ap_sum", 0.0),
        stats.get("static_pocket_route_eval_n", 0.0),
    )
    if "static_pocket_route_ap" in stats:
        stats["static_pocket_route_ap_exact"] = stats["static_pocket_route_ap"]
    _put_ratio(
        stats,
        "static_pocket_route_ap_strict",
        stats.get("static_pocket_route_strict_ap_sum", 0.0),
        stats.get("static_pocket_route_strict_eval_n", 0.0),
    )
    _put_ratio(
        stats,
        "static_pocket_final_ap",
        stats.get("static_pocket_final_ap_sum", 0.0),
        stats.get("static_pocket_final_eval_n", 0.0),
    )
    if "static_pocket_final_ap" in stats:
        stats["static_pocket_final_ap_exact"] = stats["static_pocket_final_ap"]
    _put_ratio(
        stats,
        "static_pocket_final_ap_strict",
        stats.get("static_pocket_final_strict_ap_sum", 0.0),
        stats.get("static_pocket_final_strict_eval_n", 0.0),
    )
    _put_ratio(
        stats,
        "static_pocket_local_ap_exact",
        stats.get("static_pocket_local_exact_ap_sum", 0.0),
        stats.get("static_pocket_local_exact_eval_n", 0.0),
    )
    _put_ratio(
        stats,
        "static_pocket_local_ap_strict",
        stats.get("static_pocket_local_strict_ap_sum", 0.0),
        stats.get("static_pocket_local_strict_eval_n", 0.0),
    )
    _put_ratio(
        stats,
        "static_pocket_good_far_gap_mean",
        stats.get("static_pocket_good_far_gap_sum", 0.0),
        stats.get("static_pocket_good_far_gap_n", 0.0),
    )
    _put_ratio(
        stats,
        "static_pocket_good_beats_far_frac",
        stats.get("static_pocket_good_beats_far_n", 0.0),
        stats.get("static_pocket_good_far_gap_n", 0.0),
    )
    for label in ("best_positive", "worst_positive", "positive_p10", "positive_p25", "positive_p50"):
        _put_ratio(
            stats,
            f"static_pocket_{label}_far_gap_mean",
            stats.get(f"static_pocket_{label}_far_gap_sum", 0.0),
            stats.get(f"static_pocket_{label}_far_gap_n", 0.0),
        )
        _put_ratio(
            stats,
            f"static_pocket_{label}_beats_far_frac",
            stats.get(f"static_pocket_{label}_beats_far_n", 0.0),
            stats.get(f"static_pocket_{label}_far_gap_n", 0.0),
        )
    _put_ratio(
        stats,
        "static_pocket_broad_recall_micro",
        stats.get("static_pocket_broad_hit_n", 0.0),
        stats.get("static_pocket_broad_gt_n", 0.0),
    )
    _put_ratio(
        stats,
        "static_pocket_broad_recall_macro",
        stats.get("static_pocket_broad_recall_sum", 0.0),
        stats.get("static_pocket_broad_eval_n", 0.0),
    )
    _put_ratio(
        stats,
        "static_pocket_broad_res_mean",
        stats.get("static_pocket_broad_res_n", 0.0),
        stats.get("static_pocket_broad_eval_n", 0.0),
    )
    for budget in STATIC_POCKET_RECOVERY_BUDGETS:
        prefix = f"static_pocket_top{budget}"
        n = float(stats.get(f"{prefix}_eval_n", 0.0))
        _put_ratio(stats, f"{prefix}_precision_macro", stats.get(f"{prefix}_precision_sum", 0.0), n)
        _put_ratio(stats, f"{prefix}_recall_macro", stats.get(f"{prefix}_recall_sum", 0.0), n)
        _put_ratio(stats, f"{prefix}_f1_macro", stats.get(f"{prefix}_f1_sum", 0.0), n)
        _put_ratio(stats, f"{prefix}_precision_micro", stats.get(f"{prefix}_hit_n", 0.0), stats.get(f"{prefix}_pred_n", 0.0))
        _put_ratio(stats, f"{prefix}_recall_micro", stats.get(f"{prefix}_hit_n", 0.0), stats.get(f"{prefix}_gt_n", 0.0))
        _put_ratio(stats, f"{prefix}_core_recall", stats.get(f"{prefix}_core_hit_n", 0.0), stats.get(f"{prefix}_core_n", 0.0))
        _put_ratio(stats, f"{prefix}_far_pred_frac", stats.get(f"{prefix}_far_pred_n", 0.0), stats.get(f"{prefix}_pred_n", 0.0))
        strict_n = float(stats.get(f"{prefix}_strict_eval_n", 0.0))
        _put_ratio(stats, f"{prefix}_strict_precision_macro", stats.get(f"{prefix}_strict_precision_sum", 0.0), strict_n)
        _put_ratio(stats, f"{prefix}_strict_recall_macro", stats.get(f"{prefix}_strict_recall_sum", 0.0), strict_n)
        _put_ratio(stats, f"{prefix}_strict_f1_macro", stats.get(f"{prefix}_strict_f1_sum", 0.0), strict_n)
        _put_ratio(stats, f"{prefix}_strict_precision_micro", stats.get(f"{prefix}_strict_hit_n", 0.0), stats.get(f"{prefix}_strict_pred_n", 0.0))
        _put_ratio(stats, f"{prefix}_strict_recall_micro", stats.get(f"{prefix}_strict_hit_n", 0.0), stats.get(f"{prefix}_strict_gt_n", 0.0))
        _put_ratio(stats, f"{prefix}_strict_far_pred_frac", stats.get(f"{prefix}_strict_far_pred_n", 0.0), stats.get(f"{prefix}_strict_pred_n", 0.0))


@torch.no_grad()
def build_static_heavy_pocket_labels(
    *,
    batch: Any,
    endpoint: StaticEndpointLabels,
    complex_eligible: torch.Tensor,
    positive_cutoff: float = 6.0,
    core_cutoff: float = 4.5,
    far_cutoff: float = 10.0,
) -> StaticHeavyPocketLabels:
    """Build mapped heavy-atom residue targets without touching forward state."""

    device = endpoint.ligand_pos.device
    total_res = int(endpoint.res_batch.numel())
    B = int(endpoint.ligand_complex_valid.numel())
    residue_dmin = torch.full((total_res,), float("inf"), device=device, dtype=torch.float32)
    mapped_mask = torch.zeros((total_res,), device=device, dtype=torch.bool)
    evaluable = torch.zeros((B,), device=device, dtype=torch.bool)
    stats = {
        "static_pocket_batch_complex_n": float(B),
        "static_pocket_tensor_contract_n": 0.0,
        "static_pocket_same_frame_n": 0.0,
        "static_pocket_evaluable_n": 0.0,
        "static_pocket_endpoint_res_n": 0.0,
        "static_pocket_mapped_res_n": 0.0,
    }

    lig_feat = getattr(batch, "lig_atom_feat", None)
    prot_pos = getattr(batch, "coflow_cold_protein_atom_pos_holo_aligned", None)
    prot_valid = getattr(batch, "coflow_cold_protein_atom_valid", None)
    prot_res = getattr(batch, "coflow_cold_protein_atom_res_index", None)
    prot_batch = getattr(batch, "coflow_cold_protein_atom_batch", None)
    prot_feat = getattr(batch, "coflow_cold_protein_atom_feat", None)
    prot_feat_valid = getattr(batch, "coflow_cold_protein_atom_feat_valid", None)
    tensors = (lig_feat, prot_pos, prot_valid, prot_res, prot_batch, prot_feat, prot_feat_valid)
    if not all(torch.is_tensor(value) for value in tensors):
        return StaticHeavyPocketLabels(
            residue_dmin, mapped_mask, mapped_mask.clone(), mapped_mask.clone(),
            mapped_mask.clone(), mapped_mask.clone(), evaluable, stats
        )

    lig_feat = lig_feat.to(device=device, dtype=torch.float32)
    prot_pos = prot_pos.to(device=device, dtype=torch.float32)
    prot_valid = prot_valid.to(device=device, dtype=torch.bool).view(-1)
    prot_res = prot_res.to(device=device, dtype=torch.long).view(-1)
    prot_batch = prot_batch.to(device=device, dtype=torch.long).view(-1)
    prot_feat = prot_feat.to(device=device, dtype=torch.float32)
    prot_feat_valid = prot_feat_valid.to(device=device, dtype=torch.bool).view(-1)
    protein_n = int(prot_pos.shape[0]) if prot_pos.ndim == 2 else -1
    shape_ok = (
        lig_feat.ndim == 2
        and int(lig_feat.shape[0]) == int(endpoint.atom_batch.numel())
        and int(lig_feat.shape[1]) > 20
        and prot_pos.ndim == 2
        and tuple(prot_pos.shape[1:]) == (3,)
        and prot_feat.ndim == 2
        and int(prot_feat.shape[0]) == protein_n
        and int(prot_feat.shape[1]) > 11
        and int(prot_valid.numel()) == protein_n
        and int(prot_res.numel()) == protein_n
        and int(prot_batch.numel()) == protein_n
        and int(prot_feat_valid.numel()) == protein_n
    )
    if not shape_ok:
        return StaticHeavyPocketLabels(
            residue_dmin, mapped_mask, mapped_mask.clone(), mapped_mask.clone(),
            mapped_mask.clone(), mapped_mask.clone(), evaluable, stats
        )
    stats["static_pocket_tensor_contract_n"] = float(B)

    ligand_heavy = lig_feat[:, 20] > 0.015
    protein_heavy = (
        prot_valid
        & prot_feat_valid
        & torch.isfinite(prot_pos).all(dim=-1)
        & (prot_feat[:, 11] > 0.05)
    )
    atom_batch = endpoint.atom_batch.to(device=device, dtype=torch.long)
    res_batch = endpoint.res_batch.to(device=device, dtype=torch.long)
    ligand_valid = endpoint.ligand_valid.to(device=device, dtype=torch.bool)
    residue_valid = endpoint.residue_valid.to(device=device, dtype=torch.bool)
    ligand_pos_all = endpoint.ligand_pos.to(device=device, dtype=torch.float32)

    for b in range(B):
        if b >= int(complex_eligible.numel()) or not bool(complex_eligible[b].item()):
            continue
        if not bool(endpoint.same_frame_contract_valid[b].item()):
            continue
        stats["static_pocket_same_frame_n"] += 1.0
        ligand_ids = torch.nonzero(
            (atom_batch == b) & ligand_valid & ligand_heavy, as_tuple=False
        ).view(-1)
        endpoint_res_ids = torch.nonzero(
            (res_batch == b) & residue_valid, as_tuple=False
        ).view(-1)
        stats["static_pocket_endpoint_res_n"] += float(endpoint_res_ids.numel())
        protein_ids = torch.nonzero(
            (prot_batch == b)
            & protein_heavy
            & (prot_res >= 0)
            & (prot_res < total_res),
            as_tuple=False,
        ).view(-1)
        if ligand_ids.numel() == 0 or endpoint_res_ids.numel() == 0 or protein_ids.numel() == 0:
            continue
        endpoint_mask = torch.zeros((total_res,), device=device, dtype=torch.bool)
        endpoint_mask[endpoint_res_ids] = True
        protein_ids = protein_ids[endpoint_mask[prot_res[protein_ids]]]
        if protein_ids.numel() == 0:
            continue
        mapped = torch.unique(prot_res[protein_ids], sorted=True)
        lut = torch.full((total_res,), -1, device=device, dtype=torch.long)
        lut[mapped] = torch.arange(int(mapped.numel()), device=device)
        protein_res_local = lut[prot_res[protein_ids]]
        distance = stable_heavy_atom_cdist(
            ligand_pos_all[ligand_ids],
            prot_pos[protein_ids],
        )
        lig_res_dmin = torch.full(
            (int(ligand_ids.numel()), int(mapped.numel())),
            float("inf"), device=device, dtype=torch.float32,
        )
        lig_res_dmin.scatter_reduce_(
            1,
            protein_res_local[None, :].expand(int(ligand_ids.numel()), -1),
            distance,
            reduce="amin",
            include_self=True,
        )
        dmin = lig_res_dmin.amin(dim=0)
        finite = torch.isfinite(dmin)
        mapped = mapped[finite]
        dmin = dmin[finite]
        if mapped.numel() == 0:
            continue
        residue_dmin[mapped] = dmin
        mapped_mask[mapped] = True
        stats["static_pocket_mapped_res_n"] += float(mapped.numel())
        if bool((dmin < float(positive_cutoff)).any()):
            evaluable[b] = True
            stats["static_pocket_evaluable_n"] += 1.0

    positive = mapped_mask & (residue_dmin < float(positive_cutoff))
    core = mapped_mask & (residue_dmin < float(core_cutoff))
    shell = mapped_mask & (residue_dmin >= float(positive_cutoff)) & (residue_dmin < float(far_cutoff))
    far = mapped_mask & (residue_dmin >= float(far_cutoff))
    stats.update(
        {
            "static_pocket_positive_res_n": float(positive.sum().item()),
            "static_pocket_core_res_n": float(core.sum().item()),
            "static_pocket_shell_res_n": float(shell.sum().item()),
            "static_pocket_far_res_n": float(far.sum().item()),
        }
    )
    return StaticHeavyPocketLabels(
        residue_dmin, mapped_mask, positive, core, shell, far, evaluable, stats
    )


def _average_precision(scores: torch.Tensor, target: torch.Tensor) -> float | None:
    if (
        scores.numel() == 0
        or not bool(target.any())
        or not bool(torch.isfinite(scores).all())
    ):
        return None
    scores = scores.to(torch.float64)
    target = target.to(torch.bool)
    unique_scores = torch.unique(scores, sorted=True).flip(0)
    tp = 0.0
    fp = 0.0
    area = 0.0
    positives = float(target.sum().item())
    recall_prev = 0.0
    for score in unique_scores:
        tie = scores == score
        tp += float(target[tie].sum().item())
        fp += float((~target[tie]).sum().item())
        recall = tp / positives
        precision = tp / max(tp + fp, 1.0)
        area += (recall - recall_prev) * precision
        recall_prev = recall
    return float(area)


@torch.no_grad()
def compute_static_pocket_recovery_diagnostics(
    *,
    static: StaticApoLigandPriorOutput,
    batch: Any,
    endpoint: StaticEndpointLabels,
    complex_eligible: torch.Tensor,
    cfg: Any,
    labels: StaticHeavyPocketLabels | None = None,
) -> Dict[str, float]:
    """Evaluate Global retrieval, Broad coverage, and final residue recovery."""

    stats = {key: 0.0 for key in STATIC_POCKET_RECOVERY_RAW_KEYS}
    if labels is None:
        labels = build_static_heavy_pocket_labels(
            batch=batch,
            endpoint=endpoint,
            complex_eligible=complex_eligible,
            positive_cutoff=float(getattr(cfg, "static_pocket_positive_cutoff", 6.0)),
            core_cutoff=float(getattr(cfg, "static_pocket_core_cutoff", 4.5)),
            far_cutoff=float(getattr(cfg, "static_pocket_far_cutoff", 10.0)),
        )
    stats.update(labels.stats)
    route = static.route_logits_res.detach().to(torch.float32)
    local = static.local_pocket_logits_res.detach().to(torch.float32)
    final = static.final_pocket_logits_res.detach().to(torch.float32)
    broad = static.broad_res_mask.detach().to(torch.bool)
    res_batch = endpoint.res_batch.to(device=route.device, dtype=torch.long)
    B = int(labels.evaluable_complex.numel())
    if (
        int(route.numel()) != int(res_batch.numel())
        or local.shape != route.shape
        or final.shape != route.shape
        or broad.shape != route.shape
    ):
        derive_static_pocket_recovery_rates(stats)
        return stats

    for b in range(B):
        if not bool(labels.evaluable_complex[b].item()):
            continue
        ids = torch.nonzero((res_batch == b) & labels.mapped_mask, as_tuple=False).view(-1)
        if ids.numel() == 0:
            continue
        finite_scores = torch.isfinite(route[ids]).all() & torch.isfinite(final[ids]).all()
        broad_ids_for_finite = ids[broad[ids]]
        if broad_ids_for_finite.numel() > 0:
            finite_scores = finite_scores & torch.isfinite(local[broad_ids_for_finite]).all()
        if not bool(finite_scores.item()):
            stats["static_pocket_nonfinite_score_n"] += 1.0
            continue
        positive = labels.positive_mask[ids]
        core = labels.core_mask[ids]
        far = labels.far_mask[ids]
        route_ap = _average_precision(route[ids], positive)
        final_ap = _average_precision(final[ids], positive)
        if route_ap is not None:
            stats["static_pocket_route_eval_n"] += 1.0
            stats["static_pocket_route_ap_sum"] += route_ap
        if final_ap is not None:
            stats["static_pocket_final_eval_n"] += 1.0
            stats["static_pocket_final_ap_sum"] += final_ap
        strict = positive | far
        route_strict_ap = _average_precision(route[ids][strict], positive[strict])
        final_strict_ap = _average_precision(final[ids][strict], positive[strict])
        if route_strict_ap is not None:
            stats["static_pocket_route_strict_eval_n"] += 1.0
            stats["static_pocket_route_strict_ap_sum"] += route_strict_ap
        if final_strict_ap is not None:
            stats["static_pocket_final_strict_eval_n"] += 1.0
            stats["static_pocket_final_strict_ap_sum"] += final_strict_ap

        broad_local = broad[ids]
        local_ids = ids[broad_local]
        if local_ids.numel() > 0:
            local_positive = labels.positive_mask[local_ids]
            local_far = labels.far_mask[local_ids]
            local_exact_ap = _average_precision(local[local_ids], local_positive)
            local_strict = local_positive | local_far
            local_strict_ap = _average_precision(
                local[local_ids][local_strict], local_positive[local_strict]
            )
            if local_exact_ap is not None:
                stats["static_pocket_local_exact_eval_n"] += 1.0
                stats["static_pocket_local_exact_ap_sum"] += local_exact_ap
            if local_strict_ap is not None:
                stats["static_pocket_local_strict_eval_n"] += 1.0
                stats["static_pocket_local_strict_ap_sum"] += local_strict_ap
        if bool(far.any()):
            positive_scores = final[ids][positive]
            far_max = final[ids][far].max()
            gap_values = {
                "best_positive": positive_scores.max() - far_max,
                "worst_positive": positive_scores.min() - far_max,
                "positive_p10": torch.quantile(positive_scores, 0.10) - far_max,
                "positive_p25": torch.quantile(positive_scores, 0.25) - far_max,
                "positive_p50": torch.quantile(positive_scores, 0.50) - far_max,
            }
            best_gap = float(gap_values["best_positive"].item())
            stats["static_pocket_good_far_gap_sum"] += best_gap
            stats["static_pocket_good_far_gap_n"] += 1.0
            stats["static_pocket_good_beats_far_n"] += float(best_gap > 0.0)
            for label, value in gap_values.items():
                gap = float(value.item())
                stats[f"static_pocket_{label}_far_gap_sum"] += gap
                stats[f"static_pocket_{label}_far_gap_n"] += 1.0
                stats[f"static_pocket_{label}_beats_far_n"] += float(gap > 0.0)

        gt_n = float(positive.sum().item())
        hit_n = float((positive & broad_local).sum().item())
        stats["static_pocket_broad_eval_n"] += 1.0
        stats["static_pocket_broad_gt_n"] += gt_n
        stats["static_pocket_broad_hit_n"] += hit_n
        stats["static_pocket_broad_recall_sum"] += hit_n / max(gt_n, 1.0)
        stats["static_pocket_broad_res_n"] += float(broad_local.sum().item())

        for budget in STATIC_POCKET_RECOVERY_BUDGETS:
            prefix = f"static_pocket_top{budget}"
            k = min(int(budget), int(ids.numel()))
            selected_local = torch.topk(final[ids], k=k).indices
            selected = torch.zeros_like(positive)
            selected[selected_local] = True
            pred_n = float(selected.sum().item())
            hit_n = float((selected & positive).sum().item())
            precision = hit_n / max(pred_n, 1.0)
            recall = hit_n / max(gt_n, 1.0)
            f1 = 2.0 * precision * recall / max(precision + recall, 1e-8)
            stats[f"{prefix}_eval_n"] += 1.0
            stats[f"{prefix}_pred_n"] += pred_n
            stats[f"{prefix}_gt_n"] += gt_n
            stats[f"{prefix}_hit_n"] += hit_n
            stats[f"{prefix}_precision_sum"] += precision
            stats[f"{prefix}_recall_sum"] += recall
            stats[f"{prefix}_f1_sum"] += f1
            stats[f"{prefix}_core_n"] += float(core.sum().item())
            stats[f"{prefix}_core_hit_n"] += float((selected & core).sum().item())
            stats[f"{prefix}_far_pred_n"] += float((selected & far).sum().item())

            strict_ids = ids[strict]
            strict_positive = labels.positive_mask[strict_ids]
            strict_far = labels.far_mask[strict_ids]
            strict_k = min(int(budget), int(strict_ids.numel()))
            strict_selected = torch.zeros_like(strict_positive)
            if strict_k > 0:
                strict_selected_local = torch.topk(final[strict_ids], k=strict_k).indices
                strict_selected[strict_selected_local] = True
            strict_pred_n = float(strict_selected.sum().item())
            strict_gt_n = float(strict_positive.sum().item())
            strict_hit_n = float((strict_selected & strict_positive).sum().item())
            strict_precision = strict_hit_n / max(strict_pred_n, 1.0)
            strict_recall = strict_hit_n / max(strict_gt_n, 1.0)
            strict_f1 = 2.0 * strict_precision * strict_recall / max(
                strict_precision + strict_recall, 1e-8
            )
            stats[f"{prefix}_strict_eval_n"] += 1.0
            stats[f"{prefix}_strict_pred_n"] += strict_pred_n
            stats[f"{prefix}_strict_gt_n"] += strict_gt_n
            stats[f"{prefix}_strict_hit_n"] += strict_hit_n
            stats[f"{prefix}_strict_precision_sum"] += strict_precision
            stats[f"{prefix}_strict_recall_sum"] += strict_recall
            stats[f"{prefix}_strict_f1_sum"] += strict_f1
            stats[f"{prefix}_strict_far_pred_n"] += float(
                (strict_selected & strict_far).sum().item()
            )

    derive_static_pocket_recovery_rates(stats)
    return stats
