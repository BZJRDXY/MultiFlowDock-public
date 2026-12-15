from __future__ import annotations

"""V6C Workspace8 loss-only targets, objective components, and diagnostics.

The forward path exposes only inference-safe candidate validity.  This module
is the sole owner of holo/heavy-atom Workspace8 target validity and labels.
Those tensors are never attached to ``StaticApoLigandPriorOutput``.
"""

from dataclasses import dataclass
from typing import Any, Dict

import torch
import torch.nn.functional as F

from multiflowdock.data.static_trunk_labels import StaticEndpointLabels
from multiflowdock.models.static_trunk_types import StaticApoLigandPriorOutput
from multiflowdock.train.static_pocket_recovery_diagnostics import StaticHeavyPocketLabels
from multiflowdock.train.static_workspace8_geometry import (
    build_static_workspace8_complex_geometry,
)


STATIC_WORKSPACE8_RAW_KEYS: tuple[str, ...] = (
    "static_workspace8_loss_pair_pos_sum",
    "static_workspace8_loss_pair_pos_n",
    "static_workspace8_loss_pair_neg_sum",
    "static_workspace8_loss_pair_neg_n",
    "static_workspace8_loss_res_pos_sum",
    "static_workspace8_loss_res_pos_n",
    "static_workspace8_loss_res_neg_sum",
    "static_workspace8_loss_res_neg_n",
    "static_workspace8_valid_complex_n",
    "static_workspace8_pair_target_valid_n",
    "static_workspace8_pair_positive_n",
    "static_workspace8_pair_negative_n",
    "static_workspace8_pair_tp_n",
    "static_workspace8_pair_fn_n",
    "static_workspace8_pair_fp_n",
    "static_workspace8_pair_tn_n",
    "static_workspace8_res_target_valid_n",
    "static_workspace8_res_positive_n",
    "static_workspace8_res_negative_n",
    "static_workspace8_res_tp_n",
    "static_workspace8_res_fn_n",
    "static_workspace8_res_fp_n",
    "static_workspace8_res_tn_n",
    "static_workspace8_res_7_8_n",
    "static_workspace8_res_7_8_hit_n",
    "static_workspace8_pair_lt4p5_n",
    "static_workspace8_pair_lt4p5_hit_n",
    "static_workspace8_pair_4p5_6_n",
    "static_workspace8_pair_4p5_6_hit_n",
    "static_workspace8_pair_6_7_n",
    "static_workspace8_pair_6_7_hit_n",
    "static_workspace8_pair_7_8_n",
    "static_workspace8_pair_7_8_hit_n",
    "static_workspace8_pair_selected_eval_n",
    "static_workspace8_pair_selected_8_9_n",
    "static_workspace8_pair_selected_9_10_n",
    "static_workspace8_pair_selected_ge10_n",
    "static_workspace8_res_lt4p5_n",
    "static_workspace8_res_lt4p5_hit_n",
    "static_workspace8_res_4p5_6_n",
    "static_workspace8_res_4p5_6_hit_n",
    "static_workspace8_res_6_7_n",
    "static_workspace8_res_6_7_hit_n",
    "static_workspace8_res_selected_eval_n",
    "static_workspace8_res_selected_8_9_n",
    "static_workspace8_res_selected_9_10_n",
    "static_workspace8_res_selected_ge10_n",
    "static_workspace8_shadow_ligand_atom_covered_n",
    "static_workspace8_shadow_ligand_atom_evaluable_n",
    "static_workspace8_forward_ligand_atom_covered_n",
    "static_workspace8_forward_ligand_atom_evaluable_n",
    "static_workspace8_takeover_active_n",
    "static_workspace8_takeover_evaluable_n",
    "static_workspace8_positive_logit_sum",
    "static_workspace8_positive_logit_n",
    "static_workspace8_negative_logit_sum",
    "static_workspace8_negative_logit_n",
    "static_workspace8_shadow_selected_pair_sum",
    "static_workspace8_shadow_selected_res_sum",
    "static_workspace8_shadow_complex_n",
    "static_workspace8_shadow_emergency_n",
    "static_workspace8_shadow_cap_hit_n",
    "static_workspace8_forward_selected_pair_sum",
    "static_workspace8_forward_selected_res_sum",
    "static_workspace8_forward_complex_n",
    "static_workspace8_forward_emergency_n",
    "static_workspace8_forward_cap_hit_n",
    "static_workspace8_rank_pair_loss_sum",
    "static_workspace8_rank_pair_comparison_n",
    "static_workspace8_rank_pair_violation_n",
    "static_workspace8_rank_res_loss_sum",
    "static_workspace8_rank_res_comparison_n",
    "static_workspace8_rank_res_violation_n",
)


@dataclass
class StaticWorkspace8Targets:
    pair_distance: torch.Tensor
    pair_target: torch.Tensor
    pair_target_valid: torch.Tensor
    residue_distance: torch.Tensor
    residue_target: torch.Tensor
    residue_target_valid: torch.Tensor
    complex_valid: torch.Tensor


def _put_ratio(stats: Dict[str, float], key: str, num_key: str, den_key: str) -> None:
    denominator = float(stats.get(den_key, 0.0) or 0.0)
    if denominator > 0.0:
        stats[key] = float(stats.get(num_key, 0.0) or 0.0) / denominator
    else:
        stats.pop(key, None)


def derive_static_workspace8_rates(stats: Dict[str, float]) -> None:
    if "static_workspace8_valid_complex_n" not in stats:
        return
    _put_ratio(stats, "static_workspace8_pair_recall_u8", "static_workspace8_pair_tp_n", "static_workspace8_pair_positive_n")
    selected_pair_valid = float(stats.get("static_workspace8_pair_tp_n", 0.0)) + float(
        stats.get("static_workspace8_pair_fp_n", 0.0)
    )
    if selected_pair_valid > 0.0:
        stats["static_workspace8_pair_precision_u8"] = float(
            stats.get("static_workspace8_pair_tp_n", 0.0)
        ) / selected_pair_valid
        stats["static_workspace8_pair_ge8_false_frac"] = float(
            stats.get("static_workspace8_pair_fp_n", 0.0)
        ) / selected_pair_valid
    _put_ratio(stats, "static_workspace8_res_recall_u8", "static_workspace8_res_tp_n", "static_workspace8_res_positive_n")
    selected_res_valid = float(stats.get("static_workspace8_res_tp_n", 0.0)) + float(
        stats.get("static_workspace8_res_fp_n", 0.0)
    )
    if selected_res_valid > 0.0:
        stats["static_workspace8_res_precision_u8"] = float(
            stats.get("static_workspace8_res_tp_n", 0.0)
        ) / selected_res_valid
        stats["static_workspace8_res_ge8_false_frac"] = float(
            stats.get("static_workspace8_res_fp_n", 0.0)
        ) / selected_res_valid
    _put_ratio(stats, "static_workspace8_res_7_8_recall", "static_workspace8_res_7_8_hit_n", "static_workspace8_res_7_8_n")
    for scope in ("pair", "res"):
        for bin_name in ("lt4p5", "4p5_6", "6_7", "7_8"):
            _put_ratio(
                stats,
                f"static_workspace8_{scope}_{bin_name}_recall",
                f"static_workspace8_{scope}_{bin_name}_hit_n",
                f"static_workspace8_{scope}_{bin_name}_n",
            )
        for bin_name in ("8_9", "9_10", "ge10"):
            _put_ratio(
                stats,
                f"static_workspace8_{scope}_selected_{bin_name}_frac",
                f"static_workspace8_{scope}_selected_{bin_name}_n",
                f"static_workspace8_{scope}_selected_eval_n",
            )
    _put_ratio(
        stats,
        "static_workspace8_shadow_ligand_atom_edge_coverage",
        "static_workspace8_shadow_ligand_atom_covered_n",
        "static_workspace8_shadow_ligand_atom_evaluable_n",
    )
    _put_ratio(
        stats,
        "static_workspace8_forward_ligand_atom_edge_coverage",
        "static_workspace8_forward_ligand_atom_covered_n",
        "static_workspace8_forward_ligand_atom_evaluable_n",
    )
    _put_ratio(
        stats,
        "static_workspace8_takeover_active_frac",
        "static_workspace8_takeover_active_n",
        "static_workspace8_takeover_evaluable_n",
    )
    _put_ratio(stats, "static_workspace8_positive_logit_mean", "static_workspace8_positive_logit_sum", "static_workspace8_positive_logit_n")
    _put_ratio(stats, "static_workspace8_negative_logit_mean", "static_workspace8_negative_logit_sum", "static_workspace8_negative_logit_n")
    if "static_workspace8_positive_logit_mean" in stats and "static_workspace8_negative_logit_mean" in stats:
        stats["static_workspace8_logit_gap"] = (
            stats["static_workspace8_positive_logit_mean"]
            - stats["static_workspace8_negative_logit_mean"]
        )
    for prefix in ("shadow", "forward"):
        _put_ratio(stats, f"static_workspace8_{prefix}_selected_pair_mean", f"static_workspace8_{prefix}_selected_pair_sum", f"static_workspace8_{prefix}_complex_n")
        _put_ratio(stats, f"static_workspace8_{prefix}_selected_res_mean", f"static_workspace8_{prefix}_selected_res_sum", f"static_workspace8_{prefix}_complex_n")
        _put_ratio(stats, f"static_workspace8_{prefix}_emergency_frac", f"static_workspace8_{prefix}_emergency_n", f"static_workspace8_{prefix}_complex_n")
        _put_ratio(stats, f"static_workspace8_{prefix}_cap_hit_frac", f"static_workspace8_{prefix}_cap_hit_n", f"static_workspace8_{prefix}_complex_n")
    for scope in ("pair", "res"):
        _put_ratio(
            stats,
            f"static_workspace8_rank_{scope}_violation_frac",
            f"static_workspace8_rank_{scope}_violation_n",
            f"static_workspace8_rank_{scope}_comparison_n",
        )
        _put_ratio(
            stats,
            f"static_workspace8_rank_{scope}_loss_mean",
            f"static_workspace8_rank_{scope}_loss_sum",
            f"static_workspace8_rank_{scope}_comparison_n",
        )


@torch.no_grad()
def build_static_workspace8_targets(
    *,
    static: StaticApoLigandPriorOutput,
    batch: Any,
    endpoint: StaticEndpointLabels,
    heavy_labels: StaticHeavyPocketLabels,
    complex_eligible: torch.Tensor,
    cutoff: float = 8.0,
) -> StaticWorkspace8Targets:
    """Build Gate12-exact heavy-aware pair/residue labels after forward."""

    device = endpoint.ligand_pos.device
    pf_li = static.pairformer_edge_lig_index
    pf_ri = static.pairformer_edge_res_index
    pf_pb = static.pairformer_edge_batch
    if not all(torch.is_tensor(v) for v in (pf_li, pf_ri, pf_pb)):
        pf_li = torch.zeros((0,), device=device, dtype=torch.long)
        pf_ri = torch.zeros((0,), device=device, dtype=torch.long)
        pf_pb = torch.zeros((0,), device=device, dtype=torch.long)
    pf_li = pf_li.to(device=device, dtype=torch.long).view(-1)
    pf_ri = pf_ri.to(device=device, dtype=torch.long).view(-1)
    pf_pb = pf_pb.to(device=device, dtype=torch.long).view(-1)
    pair_distance = torch.full((pf_li.numel(),), float("inf"), device=device)
    pair_valid = torch.zeros_like(pair_distance, dtype=torch.bool)

    total_res = int(endpoint.res_batch.numel())
    residue_distance = torch.full((total_res,), float("inf"), device=device)
    residue_valid = torch.zeros((total_res,), device=device, dtype=torch.bool)
    B = int(endpoint.ligand_complex_valid.numel())
    complex_valid = torch.zeros((B,), device=device, dtype=torch.bool)

    candidate_valid = static.workspace8_pair_candidate_valid
    if not torch.is_tensor(candidate_valid) or int(candidate_valid.numel()) != int(pf_li.numel()):
        raise ValueError("Workspace8 candidate-valid tensor is missing or not PF-pair aligned.")
    candidate_valid = candidate_valid.to(device=device, dtype=torch.bool).view(-1)

    atom_batch = endpoint.atom_batch.to(device=device, dtype=torch.long)
    res_batch = endpoint.res_batch.to(device=device, dtype=torch.long)
    for b in range(B):
        if b >= int(complex_eligible.numel()) or not bool(complex_eligible[b].item()):
            continue
        try:
            complex_res_ids = torch.nonzero(
                res_batch == b, as_tuple=False
            ).view(-1)
            broad_subset = complex_res_ids[
                static.broad_res_mask.to(device=device, dtype=torch.bool)[
                    complex_res_ids
                ]
            ]
            geometry = build_static_workspace8_complex_geometry(
                batch=batch,
                endpoint=endpoint,
                labels=heavy_labels,
                complex_index=b,
                residue_subset_global=broad_subset,
            )
        except RuntimeError as exc:
            if str(exc) == "EMPTY_FORWARD_COMPLEX":
                continue
            raise
        li = geometry.lig_ids
        ri = geometry.res_ids
        if geometry.A == 0 or geometry.R == 0:
            continue
        residue_distance[ri] = geometry.d_res
        broad_local = static.broad_res_mask.to(device=device, dtype=torch.bool)[ri]
        # Workspace8 is downstream of Broad.  A complex without a Broad-local
        # U8 positive cannot evaluate this head and must not satisfy readiness
        # or train the head by contributing only easy negatives.
        complex_valid[b] = bool(
            (
                geometry.analysis_mask
                & broad_local
                & (geometry.d_res < float(cutoff))
            ).any().item()
        )
        if not bool(complex_valid[b].item()):
            continue
        residue_valid[ri] = geometry.analysis_mask & broad_local

        pair_ids = torch.nonzero(pf_pb == b, as_tuple=False).view(-1)
        if pair_ids.numel():
            li_lut = torch.full((int(atom_batch.numel()),), -1, device=device, dtype=torch.long)
            ri_lut = torch.full((total_res,), -1, device=device, dtype=torch.long)
            li_lut[li] = torch.arange(int(li.numel()), device=device)
            ri_lut[ri] = torch.arange(int(ri.numel()), device=device)
            pl = li_lut[pf_li[pair_ids]]
            pr = ri_lut[pf_ri[pair_ids]]
            local_ok = (pl >= 0) & (pr >= 0)
            if bool(local_ok.any()):
                ids = pair_ids[local_ok]
                d = geometry.pair_d[pl[local_ok], pr[local_ok]]
                pair_distance[ids] = d
                pair_valid[ids] = (
                    candidate_valid[ids]
                    & geometry.pair_eval[pl[local_ok], pr[local_ok]]
                )

    pair_target = pair_valid & (pair_distance < float(cutoff))
    residue_target = residue_valid & (residue_distance < float(cutoff))
    return StaticWorkspace8Targets(
        pair_distance=pair_distance,
        pair_target=pair_target,
        pair_target_valid=pair_valid,
        residue_distance=residue_distance,
        residue_target=residue_target,
        residue_target_valid=residue_valid,
        complex_valid=complex_valid,
    )


def compute_static_workspace8_loss(
    *,
    static: StaticApoLigandPriorOutput,
    targets: StaticWorkspace8Targets,
    endpoint: StaticEndpointLabels,
    complex_eligible: torch.Tensor,
    max_edges: int,
    rank_enabled: bool = False,
    rank_margin: float = 1.0,
    rank_far_cutoff: float = 10.0,
    rank_hard_positive_k: int = 32,
    rank_hard_negative_k: int = 32,
) -> Dict[str, Any]:
    logits = static.workspace8_pair_logits
    residue_logits = static.workspace8_residue_logits
    pair_keep = static.workspace8_pair_shadow_keep
    residue_keep = static.workspace8_residue_shadow_keep
    zero = static.s_lig.sum() * 0.0
    stats = {key: 0.0 for key in STATIC_WORKSPACE8_RAW_KEYS}
    if not all(torch.is_tensor(v) for v in (logits, residue_logits, pair_keep, residue_keep)):
        return {
            "loss": zero,
            "pair_pos_numerator": zero,
            "pair_pos_denominator": zero.detach(),
            "pair_neg_numerator": zero,
            "pair_neg_denominator": zero.detach(),
            "res_pos_numerator": zero,
            "res_pos_denominator": zero.detach(),
            "res_neg_numerator": zero,
            "res_neg_denominator": zero.detach(),
            "rank_pair_numerator": zero,
            "rank_pair_denominator": zero.detach(),
            "rank_res_numerator": zero,
            "rank_res_denominator": zero.detach(),
            "stats": stats,
        }
    logits = logits.to(torch.float32).view(-1)
    residue_logits = residue_logits.to(torch.float32).view(-1)
    pair_keep = pair_keep.to(torch.bool).view(-1)
    residue_keep = residue_keep.to(torch.bool).view(-1)
    if logits.shape != targets.pair_target.shape or residue_logits.shape != targets.residue_target.shape:
        raise ValueError("Workspace8 loss tensors are not target aligned.")

    pair_pos = targets.pair_target_valid & targets.pair_target
    pair_neg = targets.pair_target_valid & ~targets.pair_target
    res_pos = targets.residue_target_valid & targets.residue_target
    res_neg = targets.residue_target_valid & ~targets.residue_target

    def components(values: torch.Tensor, mask: torch.Tensor, positive: bool):
        if not bool(mask.any()):
            return zero, zero.detach().new_zeros(())
        loss = F.softplus(-values[mask]) if positive else F.softplus(values[mask])
        return loss.sum(), loss.detach().new_tensor(float(mask.sum().item()))

    pp_sum, pp_n = components(logits, pair_pos, True)
    pn_sum, pn_n = components(logits, pair_neg, False)
    rp_sum, rp_n = components(residue_logits, res_pos, True)
    rn_sum, rn_n = components(residue_logits, res_neg, False)
    terms = []
    for numerator, denominator in ((pp_sum, pp_n), (pn_sum, pn_n), (rp_sum, rp_n), (rn_sum, rn_n)):
        terms.append(numerator / denominator.clamp_min(1.0))
    loss = 0.25 * sum(terms)

    rank_pair_sum = zero
    rank_pair_n = zero.detach().new_zeros(())
    rank_res_sum = zero
    rank_res_n = zero.detach().new_zeros(())
    rank_pair_violation_n = 0.0
    rank_res_violation_n = 0.0
    if bool(rank_enabled):
        if float(rank_margin) <= 0.0:
            raise ValueError("Workspace8 ranking margin must be positive.")
        if float(rank_far_cutoff) < 8.0:
            raise ValueError("Workspace8 ranking far cutoff must be >=8 Angstrom.")
        hard_positive_k = max(1, int(rank_hard_positive_k))
        hard_negative_k = max(1, int(rank_hard_negative_k))
        pf_pb = static.pairformer_edge_batch
        if not torch.is_tensor(pf_pb) or int(pf_pb.numel()) != int(logits.numel()):
            raise ValueError("Workspace8 ranking requires PF-pair-aligned batch indices.")
        pf_pb = pf_pb.to(device=logits.device, dtype=torch.long).view(-1)
        res_batch = endpoint.res_batch.to(device=logits.device, dtype=torch.long).view(-1)

        def _hard_rank_components(
            values: torch.Tensor,
            positive_mask: torch.Tensor,
            negative_mask: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, float]:
            positive_values = values[positive_mask]
            negative_values = values[negative_mask]
            if positive_values.numel() == 0 or negative_values.numel() == 0:
                return zero, zero.detach().new_zeros(()), 0.0
            # Low-scoring positives and high-scoring far negatives are the
            # exact boundary errors that can damage recall-first selection.
            positive_values = torch.topk(
                positive_values,
                k=min(hard_positive_k, int(positive_values.numel())),
                largest=False,
                sorted=True,
            ).values
            negative_values = torch.topk(
                negative_values,
                k=min(hard_negative_k, int(negative_values.numel())),
                largest=True,
                sorted=True,
            ).values
            margins = (
                float(rank_margin)
                - positive_values[:, None]
                + negative_values[None, :]
            )
            losses = F.softplus(margins)
            return (
                losses.sum(),
                losses.detach().new_tensor(float(losses.numel())),
                float((margins.detach() > 0.0).sum().item()),
            )

        for b in range(int(endpoint.ligand_complex_valid.numel())):
            if b >= int(targets.complex_valid.numel()) or not bool(
                targets.complex_valid[b].item()
            ):
                continue
            pair_in_complex = pf_pb == b
            pair_positive = (
                pair_in_complex
                & targets.pair_target_valid
                & targets.pair_target
            )
            pair_negative = (
                pair_in_complex
                & targets.pair_target_valid
                & (targets.pair_distance >= float(rank_far_cutoff))
            )
            pair_sum_b, pair_n_b, pair_violation_b = _hard_rank_components(
                logits, pair_positive, pair_negative
            )
            rank_pair_sum = rank_pair_sum + pair_sum_b
            rank_pair_n = rank_pair_n + pair_n_b
            rank_pair_violation_n += pair_violation_b

            residue_in_complex = res_batch == b
            residue_positive = (
                residue_in_complex
                & targets.residue_target_valid
                & targets.residue_target
            )
            residue_negative = (
                residue_in_complex
                & targets.residue_target_valid
                & (targets.residue_distance >= float(rank_far_cutoff))
            )
            res_sum_b, res_n_b, res_violation_b = _hard_rank_components(
                residue_logits, residue_positive, residue_negative
            )
            rank_res_sum = rank_res_sum + res_sum_b
            rank_res_n = rank_res_n + res_n_b
            rank_res_violation_n += res_violation_b

    pair_tp = pair_keep & pair_pos
    pair_fp = pair_keep & pair_neg
    res_tp = residue_keep & res_pos
    res_fp = residue_keep & res_neg
    stats.update({
        "static_workspace8_loss_pair_pos_sum": float(pp_sum.detach().item()),
        "static_workspace8_loss_pair_pos_n": float(pp_n.item()),
        "static_workspace8_loss_pair_neg_sum": float(pn_sum.detach().item()),
        "static_workspace8_loss_pair_neg_n": float(pn_n.item()),
        "static_workspace8_loss_res_pos_sum": float(rp_sum.detach().item()),
        "static_workspace8_loss_res_pos_n": float(rp_n.item()),
        "static_workspace8_loss_res_neg_sum": float(rn_sum.detach().item()),
        "static_workspace8_loss_res_neg_n": float(rn_n.item()),
        "static_workspace8_valid_complex_n": float(targets.complex_valid.sum().item()),
        "static_workspace8_pair_target_valid_n": float(targets.pair_target_valid.sum().item()),
        "static_workspace8_pair_positive_n": float(pair_pos.sum().item()),
        "static_workspace8_pair_negative_n": float(pair_neg.sum().item()),
        "static_workspace8_pair_tp_n": float(pair_tp.sum().item()),
        "static_workspace8_pair_fn_n": float((pair_pos & ~pair_keep).sum().item()),
        "static_workspace8_pair_fp_n": float(pair_fp.sum().item()),
        "static_workspace8_pair_tn_n": float((pair_neg & ~pair_keep).sum().item()),
        "static_workspace8_res_target_valid_n": float(targets.residue_target_valid.sum().item()),
        "static_workspace8_res_positive_n": float(res_pos.sum().item()),
        "static_workspace8_res_negative_n": float(res_neg.sum().item()),
        "static_workspace8_res_tp_n": float(res_tp.sum().item()),
        "static_workspace8_res_fn_n": float((res_pos & ~residue_keep).sum().item()),
        "static_workspace8_res_fp_n": float(res_fp.sum().item()),
        "static_workspace8_res_tn_n": float((res_neg & ~residue_keep).sum().item()),
        "static_workspace8_res_7_8_n": float((targets.residue_target_valid & (targets.residue_distance >= 7.0) & (targets.residue_distance < 8.0)).sum().item()),
        "static_workspace8_res_7_8_hit_n": float((residue_keep & targets.residue_target_valid & (targets.residue_distance >= 7.0) & (targets.residue_distance < 8.0)).sum().item()),
        "static_workspace8_positive_logit_sum": float(logits[pair_pos].detach().sum().item()),
        "static_workspace8_positive_logit_n": float(pair_pos.sum().item()),
        "static_workspace8_negative_logit_sum": float(logits[pair_neg].detach().sum().item()),
        "static_workspace8_negative_logit_n": float(pair_neg.sum().item()),
        "static_workspace8_rank_pair_loss_sum": float(rank_pair_sum.detach().item()),
        "static_workspace8_rank_pair_comparison_n": float(rank_pair_n.item()),
        "static_workspace8_rank_pair_violation_n": float(rank_pair_violation_n),
        "static_workspace8_rank_res_loss_sum": float(rank_res_sum.detach().item()),
        "static_workspace8_rank_res_comparison_n": float(rank_res_n.item()),
        "static_workspace8_rank_res_violation_n": float(rank_res_violation_n),
    })

    pair_bins = {
        "lt4p5": targets.pair_distance < 4.5,
        "4p5_6": (targets.pair_distance >= 4.5) & (targets.pair_distance < 6.0),
        "6_7": (targets.pair_distance >= 6.0) & (targets.pair_distance < 7.0),
        "7_8": (targets.pair_distance >= 7.0) & (targets.pair_distance < 8.0),
    }
    res_bins = {
        "lt4p5": targets.residue_distance < 4.5,
        "4p5_6": (targets.residue_distance >= 4.5) & (targets.residue_distance < 6.0),
        "6_7": (targets.residue_distance >= 6.0) & (targets.residue_distance < 7.0),
        "7_8": (targets.residue_distance >= 7.0) & (targets.residue_distance < 8.0),
    }
    for name, mask in pair_bins.items():
        evaluable = targets.pair_target_valid & mask
        stats[f"static_workspace8_pair_{name}_n"] = float(evaluable.sum().item())
        stats[f"static_workspace8_pair_{name}_hit_n"] = float(
            (evaluable & pair_keep).sum().item()
        )
    for name, mask in res_bins.items():
        evaluable = targets.residue_target_valid & mask
        stats[f"static_workspace8_res_{name}_n"] = float(evaluable.sum().item())
        stats[f"static_workspace8_res_{name}_hit_n"] = float(
            (evaluable & residue_keep).sum().item()
        )
    pair_selected_eval = targets.pair_target_valid & pair_keep
    res_selected_eval = targets.residue_target_valid & residue_keep
    stats["static_workspace8_pair_selected_eval_n"] = float(pair_selected_eval.sum().item())
    stats["static_workspace8_res_selected_eval_n"] = float(res_selected_eval.sum().item())
    for name, lower, upper in (("8_9", 8.0, 9.0), ("9_10", 9.0, 10.0)):
        stats[f"static_workspace8_pair_selected_{name}_n"] = float(
            (pair_selected_eval & (targets.pair_distance >= lower) & (targets.pair_distance < upper)).sum().item()
        )
        stats[f"static_workspace8_res_selected_{name}_n"] = float(
            (res_selected_eval & (targets.residue_distance >= lower) & (targets.residue_distance < upper)).sum().item()
        )
    stats["static_workspace8_pair_selected_ge10_n"] = float(
        (pair_selected_eval & (targets.pair_distance >= 10.0)).sum().item()
    )
    stats["static_workspace8_res_selected_ge10_n"] = float(
        (res_selected_eval & (targets.residue_distance >= 10.0)).sum().item()
    )

    pf_pb = static.pairformer_edge_batch.to(device=logits.device, dtype=torch.long)
    edge_batch = static.edge_batch.to(device=logits.device, dtype=torch.long)
    for b in range(int(endpoint.ligand_complex_valid.numel())):
        if b >= int(targets.complex_valid.numel()) or not bool(targets.complex_valid[b].item()):
            continue
        pids = torch.nonzero(pf_pb == b, as_tuple=False).view(-1)
        shadow_pairs = int(pair_keep[pids].sum().item()) if pids.numel() else 0
        shadow_res = int(torch.unique(static.pairformer_edge_res_index[pids][pair_keep[pids]]).numel()) if shadow_pairs else 0
        raw_shadow_admitted = int(
            (
                static.workspace8_pair_candidate_valid[pids].to(
                    device=logits.device, dtype=torch.bool
                )
                & (logits[pids] >= 0.0)
            ).sum().item()
        ) if pids.numel() else 0
        shadow_emergency = raw_shadow_admitted == 0
        shadow_cap_hit = raw_shadow_admitted > int(max_edges)
        stats["static_workspace8_shadow_complex_n"] += 1.0
        stats["static_workspace8_shadow_selected_pair_sum"] += float(shadow_pairs)
        stats["static_workspace8_shadow_selected_res_sum"] += float(shadow_res)
        stats["static_workspace8_shadow_emergency_n"] += float(shadow_emergency)
        stats["static_workspace8_shadow_cap_hit_n"] += float(shadow_cap_hit)
        eids = torch.nonzero(edge_batch == b, as_tuple=False).view(-1)
        forward_pairs = int(eids.numel())
        forward_res = int(torch.unique(static.edge_res_index[eids]).numel()) if forward_pairs else 0
        stats["static_workspace8_forward_complex_n"] += 1.0
        stats["static_workspace8_forward_selected_pair_sum"] += float(forward_pairs)
        stats["static_workspace8_forward_selected_res_sum"] += float(forward_res)
        candidate_lig = torch.unique(static.pairformer_edge_lig_index[pids]) if pids.numel() else pids
        shadow_lig = torch.unique(
            static.pairformer_edge_lig_index[pids][pair_keep[pids]]
        ) if shadow_pairs else pids
        stats["static_workspace8_shadow_ligand_atom_evaluable_n"] += float(candidate_lig.numel())
        stats["static_workspace8_shadow_ligand_atom_covered_n"] += float(shadow_lig.numel())
        forward_lig = torch.unique(static.edge_lig_index[eids]) if forward_pairs else eids
        stats["static_workspace8_forward_ligand_atom_evaluable_n"] += float(candidate_lig.numel())
        stats["static_workspace8_forward_ligand_atom_covered_n"] += float(forward_lig.numel())
        stats["static_workspace8_takeover_evaluable_n"] += 1.0
        stats["static_workspace8_takeover_active_n"] += float(
            str(static.workspace8_stage).upper() in {"B_PROBATION", "B"}
        )
        if str(static.workspace8_stage).upper() in {"B_PROBATION", "B"}:
            stats["static_workspace8_forward_emergency_n"] += float(shadow_emergency)
            stats["static_workspace8_forward_cap_hit_n"] += float(shadow_cap_hit)

    derive_static_workspace8_rates(stats)
    return {
        "loss": loss,
        "pair_pos_numerator": pp_sum,
        "pair_pos_denominator": pp_n,
        "pair_neg_numerator": pn_sum,
        "pair_neg_denominator": pn_n,
        "res_pos_numerator": rp_sum,
        "res_pos_denominator": rp_n,
        "res_neg_numerator": rn_sum,
        "res_neg_denominator": rn_n,
        "rank_pair_numerator": rank_pair_sum,
        "rank_pair_denominator": rank_pair_n,
        "rank_res_numerator": rank_res_sum,
        "rank_res_denominator": rank_res_n,
        "stats": stats,
    }
