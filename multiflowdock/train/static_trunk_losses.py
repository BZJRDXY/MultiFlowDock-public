from __future__ import annotations

"""Anchor-free losses for the Static Constraint Trunk.

Static forward is apo/seed-only.  Holo coordinates are consumed exclusively
here to build representative-distance and heavy-atom pocket-residue targets.
"""

from typing import Any, Dict

import torch
import torch.nn.functional as F

from multiflowdock.data.static_trunk_labels import build_static_endpoint_labels
from multiflowdock.models.static_trunk_scoring import (
    pair_proximity_from_distogram,
    selector_score_for_topk,
)
from multiflowdock.models.static_trunk_types import StaticApoLigandPriorOutput
from multiflowdock.train.static_pocket_recovery_diagnostics import (
    STATIC_POCKET_RECOVERY_RAW_KEYS,
    StaticHeavyPocketLabels,
    build_static_heavy_pocket_labels,
    compute_static_pocket_recovery_diagnostics,
    derive_static_pocket_recovery_rates,
)
from multiflowdock.train.static_workspace8 import (
    STATIC_WORKSPACE8_RAW_KEYS,
    build_static_workspace8_targets,
    compute_static_workspace8_loss,
    derive_static_workspace8_rates,
)


STATIC_RETRIEVAL_SUPPORT_RAW_KEYS: tuple[str, ...] = (
    "static_pf_respoint_near_4p5_n",
    "static_sparse_retained_pf_respoint_near_4p5_n",
    "static_pf_respoint_near_6A_n",
    "static_sparse_retained_pf_respoint_near_6A_n",
)

STATIC_PF_SELECTOR_RANK_RAW_KEYS: tuple[str, ...] = (
    "static_pf_selector_rank_loss_sum",
    "static_pf_selector_rank_weight_sum",
    "static_pf_selector_rank_valid_complex_n",
    "static_pf_selector_rank_valid_atom_n",
    "static_pf_selector_rank_positive_pair_n",
    "static_pf_selector_rank_negative_pair_n",
    "static_pf_selector_rank_available_positive_pair_n",
    "static_pf_selector_rank_available_negative_pair_n",
    "static_pf_selector_rank_comparison_n",
    "static_pf_selector_rank_violation_n",
    "static_pf_selector_rank_nonfinite_pair_n",
    "static_pf_selector_rank_hard_positive_score_sum",
    "static_pf_selector_rank_hard_positive_score_n",
    "static_pf_selector_rank_hard_negative_score_sum",
    "static_pf_selector_rank_hard_negative_score_n",
    "static_pf_selector_rank_gap_sum",
    "static_pf_selector_rank_gap_n",
    "static_pf_selector_rank_weakest_positive_score_sum",
    "static_pf_selector_rank_weakest_positive_score_n",
    "static_pf_selector_rank_strongest_negative_score_sum",
    "static_pf_selector_rank_strongest_negative_score_n",
)


# These are raw numerators/denominators, not per-rank display means.  They are
# deliberately part of the fixed DDP collective below so a rank without a
# valid endpoint cannot make the visible distance metrics or the effective
# coverage weighting disagree with the objective being optimized.
STATIC_DISTANCE_BRANCHES: tuple[str, ...] = ("global", "pairformer", "sparse")


def _static_distance_raw_keys() -> tuple[str, ...]:
    keys: list[str] = []
    for branch in STATIC_DISTANCE_BRANCHES:
        prefix = f"static_{branch}_distance"
        keys.extend(
            [
                f"{prefix}_loss_sum",
                f"{prefix}_loss_weight_sum",
                f"{prefix}_pair_n",
                f"{prefix}_ce_sum",
                f"{prefix}_abs_error_sum",
                f"{prefix}_target_bin_sum",
                f"{prefix}_pred_expected_sum",
            ]
        )
        for region in ("near", "mid", "far"):
            keys.extend(
                [
                    f"{prefix}_ce_{region}_sum",
                    f"{prefix}_pair_{region}_n",
                ]
            )
    return tuple(keys)


STATIC_DISTANCE_RAW_KEYS: tuple[str, ...] = _static_distance_raw_keys()


# Coverage terms are also raw because the eligibility/weight statistics shown
# next to DDP-global selector and Sparse diagnostics must have the same scope.
STATIC_COVERAGE_RAW_KEYS: tuple[str, ...] = (
    "static_complex_total_n",
    "static_complex_eligible_n",
    "static_complex_dropped_n",
    "static_complete_ligand_endpoint_n",
    "static_same_frame_contract_valid_n",
    "static_holo_res_valid_frac_sum",
    "static_holo_res_valid_frac_den_n",
    "static_holo_res_valid_n_sum",
    "static_valid_pair_n_sum",
    "static_coverage_weight_sum",
    "static_coverage_weight_active_n",
)


STATIC_POCKET_LOSS_RAW_KEYS: tuple[str, ...] = (
    "static_pocket_retrieval_loss_sum",
    "static_pocket_retrieval_loss_weight_sum",
    "static_pocket_local_rank_loss_sum",
    "static_pocket_local_rank_loss_weight_sum",
    "static_pocket_calibration_loss_sum",
    "static_pocket_calibration_loss_weight_sum",
    "static_pocket_retrieval_active_n",
    "static_pocket_local_rank_active_n",
    "static_pocket_calibration_active_n",
    "static_pocket_retrieval_hard_positive_n",
    "static_pocket_retrieval_hard_negative_n",
    "static_pocket_local_hard_positive_n",
    "static_pocket_local_hard_negative_n",
)


def _static_sparse_interface_raw_keys() -> tuple[str, ...]:
    keys: list[str] = []
    for suffix in ("4p5", "6A"):
        keys.extend(
            [
                f"static_pf_ca_near_{suffix}_pair_n",
                f"static_sparse_retained_pf_ca_near_{suffix}_pair_n",
                f"static_pf_to_sparse_ca_near_{suffix}_retention_sum",
                f"static_pf_to_sparse_ca_near_{suffix}_retention_eval_n",
                f"static_sparse_ca_near_{suffix}_res_gt_n",
                f"static_sparse_ca_near_{suffix}_res_hit_n",
                f"static_sparse_ca_near_{suffix}_res_recall_sum",
                f"static_sparse_ca_near_{suffix}_res_eval_n",
            ]
        )
    keys.extend(
        [
            "static_sparse_heavy_only_res_gt_n",
            "static_sparse_heavy_only_res_hit_n",
            "static_sparse_heavy_only_res_recall_sum",
            "static_sparse_heavy_only_res_eval_n",
            "static_sparse_union_res_gt_n",
            "static_sparse_union_res_hit_n",
            "static_sparse_union_res_selected_evaluable_n",
            "static_sparse_union_res_selected_all_n",
            "static_sparse_union_res_recall_sum",
            "static_sparse_union_res_precision_sum",
            "static_sparse_union_res_precision_all_selected_sum",
            "static_sparse_union_res_eval_n",
            "static_sparse_unknown_res_n",
            "static_sparse_unknown_res_den_n",
            "static_sparse_unknown_res_frac_sum",
            "static_sparse_unknown_res_eval_n",
            "static_sparse_true_far_res_n",
            "static_sparse_true_far_res_den_n",
            "static_sparse_true_far_res_frac_sum",
            "static_sparse_true_far_res_eval_n",
            "static_sparse_true_far_pair_n",
            "static_sparse_true_far_pair_den_n",
            "static_sparse_true_far_pair_frac_sum",
            "static_sparse_true_far_pair_eval_n",
            "static_sparse_unknown_pair_n",
            "static_sparse_unknown_pair_den_n",
            "static_sparse_unknown_pair_frac_sum",
            "static_sparse_unknown_pair_eval_n",
        ]
    )
    # The two selector branches are not independent scorers: Route quota first
    # chooses residues and then uses the same Pairformer score to choose atoms.
    # Preserve that exact provenance after merge/dedup/cap with mutually
    # exclusive pair/residue categories.
    keys.append("static_sparse_source_provenance_available_n")
    for source in ("atomwise_only", "route_quota_only", "both"):
        prefix = f"static_sparse_{source}"
        keys.extend(
            [
                f"{prefix}_pair_n",
                f"{prefix}_unique_res_n",
                f"{prefix}_ca_near_6A_res_gt_n",
                f"{prefix}_ca_near_6A_res_hit_n",
                f"{prefix}_heavy_only_res_gt_n",
                f"{prefix}_heavy_only_res_hit_n",
                f"{prefix}_union_res_gt_n",
                f"{prefix}_union_res_hit_n",
                f"{prefix}_true_far_res_n",
                f"{prefix}_true_far_res_den_n",
                f"{prefix}_true_far_pair_n",
                f"{prefix}_true_far_pair_den_n",
            ]
        )
    return tuple(keys)


STATIC_SPARSE_INTERFACE_RAW_KEYS: tuple[str, ...] = _static_sparse_interface_raw_keys()

STATIC_SPARSE_CAP_RAW_KEYS: tuple[str, ...] = (
    "static_sparse_pre_cap_unique_pair_sum",
    "static_sparse_post_cap_pair_sum",
    "static_sparse_feasible_pair_sum",
    "static_sparse_cap_evaluable_n",
    "static_sparse_cap_applied_n",
    # Phase-II Workspace8 recall-first routing provenance/coverage. These are
    # forward-only prediction statistics and contain no GT/holo labels.
    "static_workspace8_pre_cap_candidate_sum",
    "static_workspace8_residue_anchor_sum",
    "static_workspace8_ligand_anchor_sum",
    "static_workspace8_unique_anchor_sum",
    "static_workspace8_core_sum",
    "static_workspace8_boundary_sum",
    "static_workspace8_selected_residue_sum_phase2",
    "static_workspace8_ligand_atom_covered_sum",
    "static_workspace8_ligand_atom_evaluable_sum",
    "static_workspace8_anchor_cap_infeasible_n",
)

STATIC_SPARSE_POCKET_RAW_KEYS: tuple[str, ...] = (
    "static_sparse_pocket_eval_n",
    "static_sparse_unique_res_sum",
    "static_sparse_unique_mapped_res_sum",
    "static_sparse_unique_pocket_res_sum",
    "static_sparse_gt_pocket_res_sum",
    "static_sparse_pair_n",
    "static_sparse_pair_mapped_n",
    "static_sparse_pair_pocket_res_n",
)

STATIC_RETRIEVAL_RAW_KEYS: tuple[str, ...] = (
    STATIC_DISTANCE_RAW_KEYS
    + STATIC_COVERAGE_RAW_KEYS
    + STATIC_POCKET_LOSS_RAW_KEYS
    + STATIC_RETRIEVAL_SUPPORT_RAW_KEYS
    + STATIC_PF_SELECTOR_RANK_RAW_KEYS
    + STATIC_SPARSE_INTERFACE_RAW_KEYS
    + STATIC_SPARSE_CAP_RAW_KEYS
    + STATIC_SPARSE_POCKET_RAW_KEYS
    + STATIC_POCKET_RECOVERY_RAW_KEYS
    + STATIC_WORKSPACE8_RAW_KEYS
)


def _zero(static: StaticApoLigandPriorOutput) -> torch.Tensor:
    return static.s_lig.sum() * 0.0


def _assign_ratio_or_drop(
    stats: Dict[str, float], key: str, numerator: float, denominator: float
) -> None:
    denominator = float(denominator)
    if denominator <= 0.0:
        stats.pop(key, None)
    else:
        stats[key] = float(numerator) / denominator


def derive_static_retrieval_rates(stats: Dict[str, float]) -> None:
    """Derive DDP-safe Static rates from fixed raw numerators/denominators.

    Call this only after reducing ``STATIC_RETRIEVAL_RAW_KEYS`` when a DDP
    metric is required.  It is also intentionally usable on an epoch-level sum
    of those same raw keys, so epoch ``pooled`` results never average already
    derived batch ratios.
    """

    derive_static_pocket_recovery_rates(stats)
    derive_static_workspace8_rates(stats)
    for branch in STATIC_DISTANCE_BRANCHES:
        prefix = f"static_{branch}_distance"
        _assign_ratio_or_drop(
            stats,
            f"{prefix}_loss_pooled",
            stats.get(f"{prefix}_loss_sum", 0.0),
            stats.get(f"{prefix}_loss_weight_sum", 0.0),
        )
        _assign_ratio_or_drop(
            stats,
            f"{prefix}_ce_unbalanced_pooled",
            stats.get(f"{prefix}_ce_sum", 0.0),
            stats.get(f"{prefix}_pair_n", 0.0),
        )
        _assign_ratio_or_drop(
            stats,
            f"{prefix}_expected_mae_pooled",
            stats.get(f"{prefix}_abs_error_sum", 0.0),
            stats.get(f"{prefix}_pair_n", 0.0),
        )
        _assign_ratio_or_drop(
            stats,
            f"{prefix}_target_bin_pooled",
            stats.get(f"{prefix}_target_bin_sum", 0.0),
            stats.get(f"{prefix}_pair_n", 0.0),
        )
        _assign_ratio_or_drop(
            stats,
            f"{prefix}_pred_expected_pooled",
            stats.get(f"{prefix}_pred_expected_sum", 0.0),
            stats.get(f"{prefix}_pair_n", 0.0),
        )
        for region in ("near", "mid", "far"):
            _assign_ratio_or_drop(
                stats,
                f"{prefix}_ce_{region}_pooled",
                stats.get(f"{prefix}_ce_{region}_sum", 0.0),
                stats.get(f"{prefix}_pair_{region}_n", 0.0),
            )

    _assign_ratio_or_drop(
        stats,
        "static_holo_res_valid_frac_mean_by_complex",
        stats.get("static_holo_res_valid_frac_sum", 0.0),
        stats.get("static_holo_res_valid_frac_den_n", 0.0),
    )
    _assign_ratio_or_drop(
        stats,
        "static_holo_res_valid_n_mean_by_complex",
        stats.get("static_holo_res_valid_n_sum", 0.0),
        stats.get("static_holo_res_valid_frac_den_n", 0.0),
    )
    _assign_ratio_or_drop(
        stats,
        "static_valid_pair_n_mean_by_complex",
        stats.get("static_valid_pair_n_sum", 0.0),
        stats.get("static_holo_res_valid_frac_den_n", 0.0),
    )
    _assign_ratio_or_drop(
        stats,
        "static_coverage_weight_mean",
        stats.get("static_coverage_weight_sum", 0.0),
        stats.get("static_coverage_weight_active_n", 0.0),
    )
    stats["static_labels_available"] = float(
        stats.get("static_complex_eligible_n", 0.0) > 0.0
    )

    for stem in ("retrieval", "local_rank", "calibration"):
        _assign_ratio_or_drop(
            stats,
            f"static_pocket_{stem}_loss_raw_pooled",
            stats.get(f"static_pocket_{stem}_loss_sum", 0.0),
            stats.get(f"static_pocket_{stem}_loss_weight_sum", 0.0),
        )
    for suffix in ("4p5", "6A"):
        _assign_ratio_or_drop(
            stats,
            f"static_pf_to_sparse_respoint_near_retention_{suffix}",
            stats.get(f"static_sparse_retained_pf_respoint_near_{suffix}_n", 0.0),
            stats.get(f"static_pf_respoint_near_{suffix}_n", 0.0),
        )
        # The legacy name is a micro ratio over all retained PF pairs. Keep it
        # stable while exposing explicit macro/micro semantics for new runs.
        legacy = f"static_pf_to_sparse_respoint_near_retention_{suffix}"
        if legacy in stats:
            stats[f"static_pf_to_sparse_ca_near_retention_{suffix}_micro"] = stats[legacy]
        _assign_ratio_or_drop(
            stats,
            f"static_pf_to_sparse_ca_near_retention_{suffix}_micro",
            stats.get(f"static_sparse_retained_pf_ca_near_{suffix}_pair_n", 0.0),
            stats.get(f"static_pf_ca_near_{suffix}_pair_n", 0.0),
        )
        _assign_ratio_or_drop(
            stats,
            f"static_pf_to_sparse_ca_near_retention_{suffix}_macro",
            stats.get(f"static_pf_to_sparse_ca_near_{suffix}_retention_sum", 0.0),
            stats.get(f"static_pf_to_sparse_ca_near_{suffix}_retention_eval_n", 0.0),
        )
        _assign_ratio_or_drop(
            stats,
            f"static_sparse_ca_near_{suffix}_res_recall_micro",
            stats.get(f"static_sparse_ca_near_{suffix}_res_hit_n", 0.0),
            stats.get(f"static_sparse_ca_near_{suffix}_res_gt_n", 0.0),
        )
        _assign_ratio_or_drop(
            stats,
            f"static_sparse_ca_near_{suffix}_res_recall_macro",
            stats.get(f"static_sparse_ca_near_{suffix}_res_recall_sum", 0.0),
            stats.get(f"static_sparse_ca_near_{suffix}_res_eval_n", 0.0),
        )

    _assign_ratio_or_drop(
        stats,
        "static_pf_selector_rank_loss_raw",
        stats.get("static_pf_selector_rank_loss_sum", 0.0),
        stats.get("static_pf_selector_rank_weight_sum", 0.0),
    )
    _assign_ratio_or_drop(
        stats,
        "static_pf_selector_rank_violation_frac",
        stats.get("static_pf_selector_rank_violation_n", 0.0),
        stats.get("static_pf_selector_rank_comparison_n", 0.0),
    )
    _assign_ratio_or_drop(
        stats,
        "static_pf_selector_rank_hard_positive_score_mean",
        stats.get("static_pf_selector_rank_hard_positive_score_sum", 0.0),
        stats.get("static_pf_selector_rank_hard_positive_score_n", 0.0),
    )
    _assign_ratio_or_drop(
        stats,
        "static_pf_selector_rank_hard_negative_score_mean",
        stats.get("static_pf_selector_rank_hard_negative_score_sum", 0.0),
        stats.get("static_pf_selector_rank_hard_negative_score_n", 0.0),
    )
    _assign_ratio_or_drop(
        stats,
        "static_pf_selector_rank_gap_mean",
        stats.get("static_pf_selector_rank_gap_sum", 0.0),
        stats.get("static_pf_selector_rank_gap_n", 0.0),
    )
    _assign_ratio_or_drop(
        stats,
        "static_pf_selector_rank_weakest_positive_score_mean",
        stats.get("static_pf_selector_rank_weakest_positive_score_sum", 0.0),
        stats.get("static_pf_selector_rank_weakest_positive_score_n", 0.0),
    )
    _assign_ratio_or_drop(
        stats,
        "static_pf_selector_rank_strongest_negative_score_mean",
        stats.get("static_pf_selector_rank_strongest_negative_score_sum", 0.0),
        stats.get("static_pf_selector_rank_strongest_negative_score_n", 0.0),
    )
    for stem in ("heavy_only", "union"):
        _assign_ratio_or_drop(
            stats,
            f"static_sparse_{stem}_res_recall_micro",
            stats.get(f"static_sparse_{stem}_res_hit_n", 0.0),
            stats.get(f"static_sparse_{stem}_res_gt_n", 0.0),
        )
        _assign_ratio_or_drop(
            stats,
            f"static_sparse_{stem}_res_recall_macro",
            stats.get(f"static_sparse_{stem}_res_recall_sum", 0.0),
            stats.get(f"static_sparse_{stem}_res_eval_n", 0.0),
        )
    for source in ("atomwise_only", "route_quota_only", "both"):
        prefix = f"static_sparse_{source}"
        _assign_ratio_or_drop(
            stats,
            f"{prefix}_ca_near_6A_res_recall_micro",
            stats.get(f"{prefix}_ca_near_6A_res_hit_n", 0.0),
            stats.get(f"{prefix}_ca_near_6A_res_gt_n", 0.0),
        )
        _assign_ratio_or_drop(
            stats,
            f"{prefix}_heavy_only_res_recall_micro",
            stats.get(f"{prefix}_heavy_only_res_hit_n", 0.0),
            stats.get(f"{prefix}_heavy_only_res_gt_n", 0.0),
        )
        # These are contributions to the final union recall.  The three source
        # categories partition selected residues, so their numerators add to
        # the end-to-end union hit count while each denominator is the common
        # all-protein union target count.
        _assign_ratio_or_drop(
            stats,
            f"{prefix}_union_recovery_contribution_micro",
            stats.get(f"{prefix}_union_res_hit_n", 0.0),
            stats.get(f"{prefix}_union_res_gt_n", 0.0),
        )
        for kind in ("res", "pair"):
            _assign_ratio_or_drop(
                stats,
                f"{prefix}_true_far_{kind}_frac_micro",
                stats.get(f"{prefix}_true_far_{kind}_n", 0.0),
                stats.get(f"{prefix}_true_far_{kind}_den_n", 0.0),
            )
    _assign_ratio_or_drop(
        stats,
        "static_sparse_union_res_precision_micro",
        stats.get("static_sparse_union_res_hit_n", 0.0),
        stats.get("static_sparse_union_res_selected_evaluable_n", 0.0),
    )
    _assign_ratio_or_drop(
        stats,
        "static_sparse_union_res_precision_macro",
        stats.get("static_sparse_union_res_precision_sum", 0.0),
        stats.get("static_sparse_union_res_eval_n", 0.0),
    )
    # Keep the historical names for dashboard compatibility, but publish the
    # denominator semantics explicitly. "evaluable" excludes selected residues
    # that are neither known C-alpha positives nor heavy-label mapped.
    for aggregation in ("micro", "macro"):
        legacy_key = f"static_sparse_union_res_precision_{aggregation}"
        if legacy_key in stats:
            stats[f"static_sparse_union_res_precision_evaluable_{aggregation}"] = stats[
                legacy_key
            ]
    _assign_ratio_or_drop(
        stats,
        "static_sparse_union_res_precision_all_selected_micro",
        stats.get("static_sparse_union_res_hit_n", 0.0),
        stats.get("static_sparse_union_res_selected_all_n", 0.0),
    )
    _assign_ratio_or_drop(
        stats,
        "static_sparse_union_res_precision_all_selected_macro",
        stats.get("static_sparse_union_res_precision_all_selected_sum", 0.0),
        stats.get("static_sparse_union_res_eval_n", 0.0),
    )
    for kind in ("res", "pair"):
        _assign_ratio_or_drop(
            stats,
            f"static_sparse_true_far_{kind}_frac_micro",
            stats.get(f"static_sparse_true_far_{kind}_n", 0.0),
            stats.get(f"static_sparse_true_far_{kind}_den_n", 0.0),
        )
        _assign_ratio_or_drop(
            stats,
            f"static_sparse_true_far_{kind}_frac_macro",
            stats.get(f"static_sparse_true_far_{kind}_frac_sum", 0.0),
            stats.get(f"static_sparse_true_far_{kind}_eval_n", 0.0),
        )
        for aggregation in ("micro", "macro"):
            legacy_key = f"static_sparse_true_far_{kind}_frac_{aggregation}"
            if legacy_key in stats:
                stats[f"static_sparse_true_far_{kind}_frac_mapped_{aggregation}"] = stats[
                    legacy_key
                ]
        _assign_ratio_or_drop(
            stats,
            f"static_sparse_unknown_{kind}_frac_micro",
            stats.get(f"static_sparse_unknown_{kind}_n", 0.0),
            stats.get(f"static_sparse_unknown_{kind}_den_n", 0.0),
        )
        _assign_ratio_or_drop(
            stats,
            f"static_sparse_unknown_{kind}_frac_macro",
            stats.get(f"static_sparse_unknown_{kind}_frac_sum", 0.0),
            stats.get(f"static_sparse_unknown_{kind}_eval_n", 0.0),
        )
    cap_n = float(stats.get("static_sparse_cap_evaluable_n", 0.0))
    _assign_ratio_or_drop(
        stats,
        "static_sparse_pre_cap_unique_pair_mean",
        stats.get("static_sparse_pre_cap_unique_pair_sum", 0.0),
        cap_n,
    )
    _assign_ratio_or_drop(
        stats,
        "static_sparse_post_cap_pair_mean",
        stats.get("static_sparse_post_cap_pair_sum", 0.0),
        cap_n,
    )
    _assign_ratio_or_drop(
        stats,
        "static_sparse_budget_utilization",
        stats.get("static_sparse_post_cap_pair_sum", 0.0),
        stats.get("static_sparse_feasible_pair_sum", 0.0),
    )
    _assign_ratio_or_drop(
        stats,
        "static_sparse_cap_applied_frac",
        stats.get("static_sparse_cap_applied_n", 0.0),
        cap_n,
    )
    for metric in (
        "pre_cap_candidate",
        "residue_anchor",
        "ligand_anchor",
        "unique_anchor",
        "core",
        "boundary",
        "selected_residue_phase2",
    ):
        source_key = {
            "pre_cap_candidate": "static_workspace8_pre_cap_candidate_sum",
            "residue_anchor": "static_workspace8_residue_anchor_sum",
            "ligand_anchor": "static_workspace8_ligand_anchor_sum",
            "unique_anchor": "static_workspace8_unique_anchor_sum",
            "core": "static_workspace8_core_sum",
            "boundary": "static_workspace8_boundary_sum",
            "selected_residue_phase2": "static_workspace8_selected_residue_sum_phase2",
        }[metric]
        _assign_ratio_or_drop(
            stats,
            f"static_workspace8_{metric}_mean",
            stats.get(source_key, 0.0),
            cap_n,
        )
    _assign_ratio_or_drop(
        stats,
        "static_workspace8_phase2_ligand_atom_coverage",
        stats.get("static_workspace8_ligand_atom_covered_sum", 0.0),
        stats.get("static_workspace8_ligand_atom_evaluable_sum", 0.0),
    )
    sparse_pocket_n = float(stats.get("static_sparse_pocket_eval_n", 0.0))
    for key, numerator_key in (
        ("static_sparse_pair_mean", "static_sparse_pair_n"),
        ("static_sparse_unique_res_mean", "static_sparse_unique_res_sum"),
        (
            "static_sparse_unique_mapped_res_mean",
            "static_sparse_unique_mapped_res_sum",
        ),
        (
            "static_sparse_unique_pocket_res_mean",
            "static_sparse_unique_pocket_res_sum",
        ),
    ):
        _assign_ratio_or_drop(
            stats,
            key,
            stats.get(numerator_key, 0.0),
            sparse_pocket_n,
        )
    _assign_ratio_or_drop(
        stats,
        "static_sparse_res_mapping_coverage",
        stats.get("static_sparse_unique_mapped_res_sum", 0.0),
        stats.get("static_sparse_unique_res_sum", 0.0),
    )
    _assign_ratio_or_drop(
        stats,
        "static_sparse_pocket_res_precision",
        stats.get("static_sparse_unique_pocket_res_sum", 0.0),
        stats.get("static_sparse_unique_mapped_res_sum", 0.0),
    )
    _assign_ratio_or_drop(
        stats,
        "static_sparse_pocket_res_recall",
        stats.get("static_sparse_unique_pocket_res_sum", 0.0),
        stats.get("static_sparse_gt_pocket_res_sum", 0.0),
    )
    _assign_ratio_or_drop(
        stats,
        "static_sparse_pair_mapping_coverage",
        stats.get("static_sparse_pair_mapped_n", 0.0),
        stats.get("static_sparse_pair_n", 0.0),
    )
    _assign_ratio_or_drop(
        stats,
        "static_sparse_pair_pocket_res_frac",
        stats.get("static_sparse_pair_pocket_res_n", 0.0),
        stats.get("static_sparse_pair_mapped_n", 0.0),
    )


@torch.no_grad()
def _static_sparse_pocket_stats(
    *,
    static: StaticApoLigandPriorOutput,
    endpoint: Any,
    labels: StaticHeavyPocketLabels,
) -> Dict[str, float]:
    """Describe which heavy-atom pocket residues the selected Sparse pairs cover."""

    stats = {key: 0.0 for key in STATIC_SPARSE_POCKET_RAW_KEYS}
    edge_res = static.edge_res_index
    edge_batch = static.edge_batch
    if not torch.is_tensor(edge_res) or not torch.is_tensor(edge_batch):
        return stats
    edge_res = edge_res.to(device=labels.positive_mask.device, dtype=torch.long).view(-1)
    edge_batch = edge_batch.to(device=edge_res.device, dtype=torch.long).view(-1)
    if edge_res.numel() != edge_batch.numel():
        raise ValueError("Sparse pocket diagnostics require aligned edge_res_index/edge_batch.")

    res_batch = endpoint.res_batch.to(device=edge_res.device, dtype=torch.long).view(-1)
    n_res = int(res_batch.numel())
    if edge_res.numel() and (
        int(edge_res.min().item()) < 0 or int(edge_res.max().item()) >= n_res
    ):
        raise ValueError("Sparse pocket diagnostics received an out-of-range residue index.")
    if int(labels.positive_mask.numel()) != n_res or int(labels.mapped_mask.numel()) != n_res:
        raise ValueError("Sparse pocket diagnostics require residue-aligned heavy-atom labels.")

    B = int(labels.evaluable_complex.numel())
    for b in range(B):
        if not bool(labels.evaluable_complex[b].item()):
            continue
        selected = edge_res[edge_batch == b]
        if selected.numel() and not bool((res_batch[selected] == b).all().item()):
            raise ValueError("Sparse edge_batch disagrees with the selected residue batch.")

        unique_res = torch.unique(selected, sorted=False)
        unique_mapped = unique_res[labels.mapped_mask[unique_res]]
        unique_pocket = unique_res[labels.positive_mask[unique_res]]
        gt_pocket = (res_batch == b) & labels.positive_mask
        pair_mapped = labels.mapped_mask[selected]
        pair_pocket = labels.positive_mask[selected]

        stats["static_sparse_pocket_eval_n"] += 1.0
        stats["static_sparse_unique_res_sum"] += float(unique_res.numel())
        stats["static_sparse_unique_mapped_res_sum"] += float(unique_mapped.numel())
        stats["static_sparse_unique_pocket_res_sum"] += float(unique_pocket.numel())
        stats["static_sparse_gt_pocket_res_sum"] += float(gt_pocket.sum().item())
        stats["static_sparse_pair_n"] += float(selected.numel())
        stats["static_sparse_pair_mapped_n"] += float(pair_mapped.sum().item())
        stats["static_sparse_pair_pocket_res_n"] += float(pair_pocket.sum().item())
    return stats


@torch.no_grad()
def _sparse_selection_source_masks(
    *,
    static: StaticApoLigandPriorOutput,
    sparse_li: torch.Tensor,
    sparse_ri: torch.Tensor,
    n_res: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Align final selected-edge provenance with loss-valid Sparse pairs.

    ``_distance_branch`` may remove label-invalid final edges.  Match by the
    packed pair key instead of relying on a prefix/slice relationship.
    """

    atomwise = getattr(static, "selected_pair_atomwise_mask", None)
    route_quota = getattr(static, "selected_pair_route_quota_mask", None)
    full_li = getattr(static, "edge_lig_index", None)
    full_ri = getattr(static, "edge_res_index", None)
    if not all(torch.is_tensor(value) for value in (atomwise, route_quota, full_li, full_ri)):
        return None
    device = sparse_li.device
    atomwise = atomwise.to(device=device, dtype=torch.bool).view(-1)
    route_quota = route_quota.to(device=device, dtype=torch.bool).view(-1)
    full_li = full_li.to(device=device, dtype=torch.long).view(-1)
    full_ri = full_ri.to(device=device, dtype=torch.long).view(-1)
    if not (
        atomwise.numel()
        == route_quota.numel()
        == full_li.numel()
        == full_ri.numel()
    ):
        raise ValueError("Static Sparse provenance masks are not final-edge aligned.")
    if sparse_li.numel() == 0:
        z = torch.zeros((0,), device=device, dtype=torch.bool)
        return z, z
    stride = max(int(n_res), 1)
    full_key = full_li.to(torch.int64) * stride + full_ri.to(torch.int64)
    selected_key = sparse_li.to(torch.int64) * stride + sparse_ri.to(torch.int64)
    order = torch.argsort(full_key, stable=True)
    sorted_key = full_key[order]
    pos = torch.searchsorted(sorted_key, selected_key)
    found = (pos < sorted_key.numel()) & (
        sorted_key[pos.clamp_max(int(sorted_key.numel()) - 1)] == selected_key
    )
    if not bool(found.all().item()):
        raise ValueError("Static Sparse provenance cannot match a loss-valid selected edge.")
    aligned = order[pos]
    return atomwise[aligned], route_quota[aligned]


@torch.no_grad()
def _static_sparse_interface_stats(
    *,
    static: StaticApoLigandPriorOutput,
    endpoint: Any,
    labels: StaticHeavyPocketLabels,
    complex_eligible: torch.Tensor,
    global_ri: torch.Tensor,
    global_pb: torch.Tensor,
    global_distance: torch.Tensor,
    pf_li: torch.Tensor,
    pf_ri: torch.Tensor,
    pf_pb: torch.Tensor,
    pf_distance: torch.Tensor,
    sparse_li: torch.Tensor,
    sparse_ri: torch.Tensor,
    sparse_pb: torch.Tensor,
    sparse_distance: torch.Tensor,
) -> Dict[str, float]:
    """Measure C-alpha coverage, heavy-only rescue, union, and true-far pollution."""

    stats = {key: 0.0 for key in STATIC_SPARSE_INTERFACE_RAW_KEYS}
    device = labels.positive_mask.device
    res_batch = endpoint.res_batch.to(device=device, dtype=torch.long).view(-1)
    global_ri = global_ri.to(device=device, dtype=torch.long).view(-1)
    global_pb = global_pb.to(device=device, dtype=torch.long).view(-1)
    global_distance = global_distance.to(device=device, dtype=torch.float32).view(-1)
    pf_li = pf_li.to(device=device, dtype=torch.long).view(-1)
    pf_ri = pf_ri.to(device=device, dtype=torch.long).view(-1)
    pf_pb = pf_pb.to(device=device, dtype=torch.long).view(-1)
    pf_distance = pf_distance.to(device=device, dtype=torch.float32).view(-1)
    sparse_li = sparse_li.to(device=device, dtype=torch.long).view(-1)
    sparse_ri = sparse_ri.to(device=device, dtype=torch.long).view(-1)
    sparse_pb = sparse_pb.to(device=device, dtype=torch.long).view(-1)
    sparse_distance = sparse_distance.to(device=device, dtype=torch.float32).view(-1)
    if not (
        global_ri.numel() == global_pb.numel() == global_distance.numel()
        and pf_li.numel() == pf_ri.numel() == pf_pb.numel() == pf_distance.numel()
        and sparse_li.numel()
        == sparse_ri.numel()
        == sparse_pb.numel()
        == sparse_distance.numel()
    ):
        raise ValueError("Static Sparse interface diagnostics require aligned pair tensors.")

    n_res = int(res_batch.numel())
    if global_ri.numel() and (
        int(global_ri.min()) < 0 or int(global_ri.max()) >= n_res
    ):
        raise ValueError("Global residue index is out of range.")
    if pf_ri.numel() and (int(pf_ri.min()) < 0 or int(pf_ri.max()) >= n_res):
        raise ValueError("Pairformer residue index is out of range.")
    if sparse_ri.numel() and (
        int(sparse_ri.min()) < 0 or int(sparse_ri.max()) >= n_res
    ):
        raise ValueError("Sparse residue index is out of range.")
    source_masks = _sparse_selection_source_masks(
        static=static,
        sparse_li=sparse_li,
        sparse_ri=sparse_ri,
        n_res=n_res,
    )
    if source_masks is None:
        sparse_atomwise = torch.zeros_like(sparse_li, dtype=torch.bool)
        sparse_route_quota = torch.zeros_like(sparse_li, dtype=torch.bool)
        provenance_available = False
    else:
        sparse_atomwise, sparse_route_quota = source_masks
        provenance_available = True

    # Pair retention is evaluated against the complete Broad Pairformer map.
    stride = max(n_res, 1)
    sparse_key = sparse_li.to(torch.int64) * stride + sparse_ri.to(torch.int64)
    sparse_sorted = torch.sort(sparse_key).values
    pf_key = pf_li.to(torch.int64) * stride + pf_ri.to(torch.int64)
    if pf_key.numel() and sparse_sorted.numel():
        position = torch.searchsorted(sparse_sorted, pf_key)
        retained = (position < sparse_sorted.numel()) & (
            sparse_sorted[position.clamp_max(int(sparse_sorted.numel()) - 1)] == pf_key
        )
    else:
        retained = torch.zeros_like(pf_key, dtype=torch.bool)

    B = int(labels.evaluable_complex.numel())
    complex_eligible = complex_eligible.to(device=device, dtype=torch.bool).view(-1)
    if int(complex_eligible.numel()) != B:
        raise ValueError("Static Sparse interface complex mask is not batch-aligned.")
    for b in range(B):
        if not bool(complex_eligible[b].item()):
            continue
        pf_b = pf_pb == b
        global_b = global_pb == b
        sparse_b = sparse_pb == b
        selected_res = torch.unique(sparse_ri[sparse_b], sorted=False)
        source_pair_masks = {
            "atomwise_only": sparse_atomwise & ~sparse_route_quota,
            "route_quota_only": sparse_route_quota & ~sparse_atomwise,
            "both": sparse_atomwise & sparse_route_quota,
        }
        source_res_masks: Dict[str, torch.Tensor] = {}
        if provenance_available:
            stats["static_sparse_source_provenance_available_n"] += 1.0
            # A residue may carry multiple final pairs.  Classify it from the
            # union of its pair provenance, rather than classifying each pair
            # independently and counting the same residue in several buckets.
            # Consequently the three residue masks below are a true partition
            # of the final unique Sparse residues for this complex.
            atomwise_res_any = torch.zeros(
                (n_res,), device=device, dtype=torch.bool
            )
            route_quota_res_any = torch.zeros(
                (n_res,), device=device, dtype=torch.bool
            )
            atomwise_selected_pair = sparse_b & sparse_atomwise
            route_quota_selected_pair = sparse_b & sparse_route_quota
            if bool(atomwise_selected_pair.any()):
                atomwise_res_any[
                    torch.unique(
                        sparse_ri[atomwise_selected_pair],
                        sorted=False,
                    )
                ] = True
            if bool(route_quota_selected_pair.any()):
                route_quota_res_any[
                    torch.unique(
                        sparse_ri[route_quota_selected_pair],
                        sorted=False,
                    )
                ] = True
            source_res_masks = {
                "atomwise_only": atomwise_res_any & ~route_quota_res_any,
                "route_quota_only": route_quota_res_any & ~atomwise_res_any,
                "both": atomwise_res_any & route_quota_res_any,
            }
            selected_res_mask = torch.zeros(
                (n_res,), device=device, dtype=torch.bool
            )
            if selected_res.numel():
                selected_res_mask[selected_res] = True
            if not bool(
                torch.equal(
                    (source_res_masks["atomwise_only"]
                     | source_res_masks["route_quota_only"]
                     | source_res_masks["both"]),
                    selected_res_mask,
                )
            ):
                raise ValueError(
                    "Static Sparse source residue provenance does not "
                    "partition final selected residues."
                )
            for source, source_pair_mask in source_pair_masks.items():
                selected_source_pair = sparse_b & source_pair_mask
                source_res = source_res_masks[source]
                prefix = f"static_sparse_{source}"
                stats[f"{prefix}_pair_n"] += float(selected_source_pair.sum().item())
                stats[f"{prefix}_unique_res_n"] += float(source_res.sum().item())

        ca_near_masks: Dict[str, torch.Tensor] = {}
        for suffix, cutoff in (("4p5", 4.5), ("6A", 6.0)):
            near_pair = pf_b & (pf_distance < cutoff)
            near_n = int(near_pair.sum().item())
            retained_n = int((near_pair & retained).sum().item())
            stats[f"static_pf_ca_near_{suffix}_pair_n"] += float(near_n)
            stats[f"static_sparse_retained_pf_ca_near_{suffix}_pair_n"] += float(
                retained_n
            )
            if near_n > 0:
                stats[f"static_pf_to_sparse_ca_near_{suffix}_retention_sum"] += (
                    float(retained_n) / float(near_n)
                )
                stats[f"static_pf_to_sparse_ca_near_{suffix}_retention_eval_n"] += 1.0

            # Unique-residue recovery is end-to-end: the denominator is the
            # complete all-protein C-alpha target, not only the residues that
            # Broad/Pairformer already admitted. Pair retention above remains
            # conditional on the PF map by design.
            global_near_pair = global_b & (global_distance < cutoff)
            ca_near_res = torch.zeros((n_res,), device=device, dtype=torch.bool)
            if bool(global_near_pair.any()):
                ca_near_res[
                    torch.unique(global_ri[global_near_pair], sorted=False)
                ] = True
            ca_near_res &= res_batch == b
            ca_near_masks[suffix] = ca_near_res
            gt_n = int(ca_near_res.sum().item())
            hit_n = int(ca_near_res[selected_res].sum().item())
            stats[f"static_sparse_ca_near_{suffix}_res_gt_n"] += float(gt_n)
            stats[f"static_sparse_ca_near_{suffix}_res_hit_n"] += float(hit_n)
            if gt_n > 0:
                stats[f"static_sparse_ca_near_{suffix}_res_recall_sum"] += (
                    float(hit_n) / float(gt_n)
                )
                stats[f"static_sparse_ca_near_{suffix}_res_eval_n"] += 1.0
            if provenance_available and suffix == "6A":
                for source, source_res in source_res_masks.items():
                    prefix = f"static_sparse_{source}"
                    stats[f"{prefix}_ca_near_6A_res_gt_n"] += float(gt_n)
                    stats[f"{prefix}_ca_near_6A_res_hit_n"] += float(
                        ca_near_res[source_res].sum().item()
                    )

        ca_near_6 = ca_near_masks["6A"]
        global_near_10_pair = global_b & (global_distance < 10.0)
        ca_near_10 = torch.zeros((n_res,), device=device, dtype=torch.bool)
        if bool(global_near_10_pair.any()):
            ca_near_10[
                torch.unique(global_ri[global_near_10_pair], sorted=False)
            ] = True
        ca_near_10 &= res_batch == b
        # The heavy-only/union/pollution metrics require authoritative heavy-
        # atom mapping. They are deliberately absent for non-evaluable samples;
        # the C-alpha metrics above remain independently evaluable.
        if not bool(labels.evaluable_complex[b].item()):
            continue
        residue_ids = torch.nonzero(
            (res_batch == b) & labels.mapped_mask,
            as_tuple=False,
        ).view(-1)
        selected_mapped = selected_res[labels.mapped_mask[selected_res]]
        heavy_only = labels.positive_mask & labels.mapped_mask & ~ca_near_6 & (res_batch == b)
        heavy_gt = int(heavy_only.sum().item())
        heavy_hit = int(heavy_only[selected_mapped].sum().item())
        stats["static_sparse_heavy_only_res_gt_n"] += float(heavy_gt)
        stats["static_sparse_heavy_only_res_hit_n"] += float(heavy_hit)
        if heavy_gt > 0:
            stats["static_sparse_heavy_only_res_recall_sum"] += float(heavy_hit) / float(
                heavy_gt
            )
            stats["static_sparse_heavy_only_res_eval_n"] += 1.0
        if provenance_available:
            for source, source_res in source_res_masks.items():
                prefix = f"static_sparse_{source}"
                mapped_source_res = source_res & labels.mapped_mask
                stats[f"{prefix}_heavy_only_res_gt_n"] += float(heavy_gt)
                stats[f"{prefix}_heavy_only_res_hit_n"] += float(
                    heavy_only[mapped_source_res].sum().item()
                )

        union = ca_near_6 | (
            labels.positive_mask & labels.mapped_mask & (res_batch == b)
        )
        union_evaluable = ca_near_6 | (
            labels.mapped_mask & (res_batch == b)
        )
        selected_union_evaluable = selected_res[union_evaluable[selected_res]]
        selected_unknown = selected_res[~union_evaluable[selected_res]]
        union_gt = int(union.sum().item())
        union_hit = int(union[selected_res].sum().item())
        selected_union_evaluable_n = int(selected_union_evaluable.numel())
        selected_all_n = int(selected_res.numel())
        selected_unknown_n = int(selected_unknown.numel())
        stats["static_sparse_union_res_gt_n"] += float(union_gt)
        stats["static_sparse_union_res_hit_n"] += float(union_hit)
        stats["static_sparse_union_res_selected_evaluable_n"] += float(
            selected_union_evaluable_n
        )
        stats["static_sparse_union_res_selected_all_n"] += float(selected_all_n)
        stats["static_sparse_unknown_res_n"] += float(selected_unknown_n)
        stats["static_sparse_unknown_res_den_n"] += float(selected_all_n)
        if selected_all_n > 0:
            stats["static_sparse_unknown_res_frac_sum"] += float(
                selected_unknown_n
            ) / float(selected_all_n)
            stats["static_sparse_unknown_res_eval_n"] += 1.0
        if union_gt > 0:
            stats["static_sparse_union_res_recall_sum"] += float(union_hit) / float(union_gt)
            stats["static_sparse_union_res_eval_n"] += 1.0
            stats["static_sparse_union_res_precision_sum"] += (
                float(union_hit) / float(max(selected_union_evaluable_n, 1))
            )
            stats["static_sparse_union_res_precision_all_selected_sum"] += (
                float(union_hit) / float(max(selected_all_n, 1))
            )
        if provenance_available:
            for source, source_res in source_res_masks.items():
                prefix = f"static_sparse_{source}"
                stats[f"{prefix}_union_res_gt_n"] += float(union_gt)
                stats[f"{prefix}_union_res_hit_n"] += float(
                    union[source_res].sum().item()
                )

        true_far_res = (
            labels.far_mask
            & labels.mapped_mask
            & ~ca_near_10
            & (res_batch == b)
        )
        selected_mapped_n = int(selected_mapped.numel())
        far_res_n = int(true_far_res[selected_mapped].sum().item())
        stats["static_sparse_true_far_res_n"] += float(far_res_n)
        stats["static_sparse_true_far_res_den_n"] += float(selected_mapped_n)
        if selected_mapped_n > 0:
            stats["static_sparse_true_far_res_frac_sum"] += float(far_res_n) / float(
                selected_mapped_n
            )
            stats["static_sparse_true_far_res_eval_n"] += 1.0
        if provenance_available:
            for source, source_res in source_res_masks.items():
                prefix = f"static_sparse_{source}"
                mapped_source_res = source_res & labels.mapped_mask
                source_den = int(mapped_source_res.sum().item())
                stats[f"{prefix}_true_far_res_n"] += float(
                    true_far_res[mapped_source_res].sum().item()
                )
                stats[f"{prefix}_true_far_res_den_n"] += float(source_den)

        mapped_pair = sparse_b & labels.mapped_mask[sparse_ri]
        true_far_pair = (
            mapped_pair
            & (sparse_distance >= 10.0)
            & labels.far_mask[sparse_ri]
        )
        pair_den = int(mapped_pair.sum().item())
        pair_far = int(true_far_pair.sum().item())
        # A pair is known-positive from C-alpha geometry even without a heavy
        # mapping. Otherwise an unmapped residue is unknown, not a confirmed
        # far negative.
        unknown_pair = sparse_b & ~labels.mapped_mask[sparse_ri] & (
            sparse_distance >= 6.0
        )
        all_pair_den = int(sparse_b.sum().item())
        pair_unknown = int(unknown_pair.sum().item())
        stats["static_sparse_true_far_pair_n"] += float(pair_far)
        stats["static_sparse_true_far_pair_den_n"] += float(pair_den)
        if pair_den > 0:
            stats["static_sparse_true_far_pair_frac_sum"] += float(pair_far) / float(pair_den)
            stats["static_sparse_true_far_pair_eval_n"] += 1.0
        stats["static_sparse_unknown_pair_n"] += float(pair_unknown)
        stats["static_sparse_unknown_pair_den_n"] += float(all_pair_den)
        if all_pair_den > 0:
            stats["static_sparse_unknown_pair_frac_sum"] += float(
                pair_unknown
            ) / float(all_pair_den)
            stats["static_sparse_unknown_pair_eval_n"] += 1.0
        if provenance_available:
            for source, source_pair_mask in source_pair_masks.items():
                prefix = f"static_sparse_{source}"
                mapped_source_pair = sparse_b & source_pair_mask & labels.mapped_mask[
                    sparse_ri
                ]
                source_pair_den = int(mapped_source_pair.sum().item())
                source_pair_far = int(
                    (mapped_source_pair & (sparse_distance >= 10.0) & labels.far_mask[sparse_ri])
                    .sum()
                    .item()
                )
                stats[f"{prefix}_true_far_pair_n"] += float(source_pair_far)
                stats[f"{prefix}_true_far_pair_den_n"] += float(source_pair_den)

        # A mapped complex with no selected residues is still a valid zero-
        # precision union evaluation, while a complex without mapped residues
        # is deliberately ignored.
        if residue_ids.numel() == 0:
            raise ValueError("Evaluable Static complex unexpectedly has no mapped residues.")
    return stats


def _resolve_static_refine_weight(
    cfg: Any,
    static_arch_update_step: int,
    *,
    prefix: str,
    default_weight: float,
    default_warmup: int,
    default_ramp: int,
) -> tuple[float, float, int, int]:
    target = float(max(0.0, getattr(cfg, f"{prefix}_weight", default_weight)))
    warmup = int(max(0, getattr(cfg, f"{prefix}_warmup_updates", default_warmup)))
    ramp = int(max(0, getattr(cfg, f"{prefix}_ramp_updates", default_ramp)))
    step = max(0, int(static_arch_update_step))
    if step < warmup:
        weight = 0.0
    elif ramp <= 0:
        weight = target
    else:
        weight = target * min(1.0, max(0.0, (step - warmup) / float(ramp)))
    return float(weight), target, warmup, ramp


def resolve_static_pairformer_refine_weight(
    cfg: Any, static_arch_update_step: int
) -> tuple[float, float, int, int]:
    return _resolve_static_refine_weight(
        cfg,
        static_arch_update_step,
        prefix="static_distance_pairformer_refine",
        default_weight=0.25,
        default_warmup=0,
        default_ramp=0,
    )


def resolve_static_sparse_refine_weight(
    cfg: Any, static_arch_update_step: int
) -> tuple[float, float, int, int]:
    return _resolve_static_refine_weight(
        cfg,
        static_arch_update_step,
        prefix="static_distance_sparse_refine",
        default_weight=0.25,
        default_warmup=500,
        default_ramp=1500,
    )


def resolve_static_pocket_loss_scale(cfg: Any, static_arch_update_step: int) -> float:
    warmup = int(max(0, getattr(cfg, "static_pocket_loss_warmup_updates", 500)))
    if warmup <= 0:
        return 1.0
    return float(min(1.0, (max(0, int(static_arch_update_step)) + 1) / float(warmup)))


def resolve_static_pf_selector_rank_scale(cfg: Any, static_arch_update_step: int) -> float:
    """Ramp the new selector objective without changing any model parameter."""

    ramp = int(max(0, getattr(cfg, "static_pf_selector_rank_ramp_updates", 1000)))
    if ramp <= 0:
        return 1.0
    origin = int(getattr(cfg, "static_pf_selector_rank_start_update", 0))
    elapsed = max(0, int(static_arch_update_step) - origin)
    return float(min(1.0, (elapsed + 1) / float(ramp)))


def _static_complex_coverage(
    endpoint: Any, cfg: Any, B: int
) -> tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Hard-filter unusable endpoint mappings and downweight partial mappings."""

    device = endpoint.ligand_pos.device
    total_res = torch.bincount(endpoint.res_batch.clamp_min(0), minlength=B).to(device=device, dtype=torch.float32)
    valid_res = torch.bincount(endpoint.res_batch[endpoint.residue_valid].clamp_min(0), minlength=B).to(device=device, dtype=torch.float32)
    total_lig = torch.bincount(endpoint.atom_batch.clamp_min(0), minlength=B).to(device=device, dtype=torch.float32)
    valid_lig = torch.bincount(endpoint.atom_batch[endpoint.ligand_valid].clamp_min(0), minlength=B).to(device=device, dtype=torch.float32)
    res_frac = valid_res / total_res.clamp_min(1.0)
    lig_complete = valid_lig == total_lig
    require_complete_lig = bool(getattr(cfg, "static_require_complete_ligand_endpoint", True))
    min_frac = float(max(0.0, getattr(cfg, "static_min_holo_res_valid_frac", 0.50)))
    min_res = int(max(0, getattr(cfg, "static_min_holo_res_valid_n", 16)))
    min_pairs = int(max(0, getattr(cfg, "static_min_valid_pair_n", 128)))
    valid_pairs = valid_lig * valid_res
    eligible = endpoint.ligand_complex_valid[:B] & endpoint.same_frame_contract_valid[:B]
    eligible = eligible & (valid_lig > 0) & (valid_res > 0)
    if require_complete_lig:
        eligible = eligible & lig_complete
    eligible = eligible & (res_frac >= min_frac) & (valid_res >= float(min_res)) & (valid_pairs >= float(min_pairs))
    full_frac = float(max(min_frac + 1e-6, getattr(cfg, "static_coverage_full_frac", 0.90)))
    floor = float(min(1.0, max(0.0, getattr(cfg, "static_coverage_weight_floor", 0.25))))
    scaled = ((res_frac - min_frac) / max(full_frac - min_frac, 1e-6)).clamp(0.0, 1.0)
    weights = torch.where(eligible, floor + (1.0 - floor) * scaled, torch.zeros_like(scaled))
    stats = {
        "static_complex_total_n": float(B),
        "static_complex_eligible_n": float(eligible.sum().item()),
        "static_complex_dropped_n": float((~eligible).sum().item()),
        "static_complete_ligand_endpoint_n": float(lig_complete.sum().item()),
        "static_same_frame_contract_valid_n": float(endpoint.same_frame_contract_valid[:B].sum().item()),
        "static_holo_res_valid_frac_sum": float(res_frac.sum().item()),
        "static_holo_res_valid_frac_den_n": float(B),
        "static_holo_res_valid_n_sum": float(valid_res.sum().item()),
        "static_valid_pair_n_sum": float(valid_pairs.sum().item()),
        "static_coverage_weight_sum": float(weights[eligible].sum().item()),
        "static_coverage_weight_active_n": float(eligible.sum().item()),
        "static_holo_res_valid_frac_mean_by_complex": float(res_frac.mean().item()) if B else 0.0,
        "static_holo_res_valid_n_mean_by_complex": float(valid_res.mean().item()) if B else 0.0,
        "static_valid_pair_n_mean_by_complex": float(valid_pairs.mean().item()) if B else 0.0,
        "static_coverage_weight_mean": float(weights[eligible].mean().item()) if bool(eligible.any()) else 0.0,
        "static_min_holo_res_valid_frac": min_frac,
        "static_min_holo_res_valid_n": float(min_res),
        "static_min_valid_pair_n": float(min_pairs),
    }
    return eligible, weights, stats


def _soft_distance_target(
    distance: torch.Tensor, centers: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    distance = distance.to(device=centers.device, dtype=torch.float32).view(-1)
    centers = centers.to(device=distance.device, dtype=torch.float32).view(-1)
    hard = (distance[:, None] - centers[None, :]).abs().argmin(dim=-1)
    target = distance.new_zeros((distance.numel(), centers.numel()))
    hi = torch.searchsorted(centers, distance)
    below = hi <= 0
    above = hi >= int(centers.numel())
    middle = ~(below | above)
    target[below, 0] = 1.0
    target[above, -1] = 1.0
    if bool(middle.any()):
        hi_m = hi[middle]
        lo_m = hi_m - 1
        d = distance[middle]
        lo_c = centers[lo_m]
        hi_c = centers[hi_m]
        w_hi = ((d - lo_c) / (hi_c - lo_c).clamp_min(1e-6)).clamp(0.0, 1.0)
        rows = torch.nonzero(middle, as_tuple=False).view(-1)
        target[rows, lo_m] = 1.0 - w_hi
        target[rows, hi_m] = w_hi
    return target, hard


def _balanced_distance_ce(
    *,
    logits: torch.Tensor,
    distance: torch.Tensor,
    pair_batch: torch.Tensor,
    centers: torch.Tensor,
    cfg: Any,
    complex_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Return local mean plus its differentiable coverage-weighted components.

    The numerator/denominator are intentionally exposed instead of only the
    rank-local mean.  The trainer can then apply the same global denominator
    rule as the selector loss when DDP ranks have unequal endpoint coverage.
    """

    if logits.numel() == 0:
        z = logits.sum() * 0.0
        return z, z, z.detach().new_zeros(()), {
            "loss_sum": 0.0,
            "loss_weight_sum": 0.0,
            "pair_n": 0.0,
            "ce_sum": 0.0,
            "abs_error_sum": 0.0,
            "near_ce_sum": 0.0,
            "near_pair_n": 0.0,
            "mid_ce_sum": 0.0,
            "mid_pair_n": 0.0,
            "far_ce_sum": 0.0,
            "far_pair_n": 0.0,
            "target_bin_sum": 0.0,
            "pred_expected_sum": 0.0,
            "unbalanced_ce": 0.0,
            "near_ce": 0.0,
            "mid_ce": 0.0,
            "far_ce": 0.0,
            "target_bin_mean": 0.0,
            "pred_expected_distance": 0.0,
            "expected_distance_mae": 0.0,
        }
    logits_f = logits.to(torch.float32)
    distance = distance.to(device=logits.device, dtype=torch.float32).view(-1)
    pair_batch = pair_batch.to(device=logits.device, dtype=torch.long).view(-1)
    centers = centers.to(device=logits.device, dtype=torch.float32).view(-1)
    target, hard = _soft_distance_target(distance, centers)
    pair_ce = -(target * F.log_softmax(logits_f, dim=-1)).sum(dim=-1)
    near_max = float(getattr(cfg, "static_global_distance_near_max", 10.0))
    mid_max = float(getattr(cfg, "static_global_distance_mid_max", 20.0))
    region_weights = (
        float(getattr(cfg, "static_global_distance_near_weight", 1.0)),
        float(getattr(cfg, "static_global_distance_mid_weight", 0.5)),
        float(getattr(cfg, "static_global_distance_far_weight", 0.25)),
    )
    bin_min = float(getattr(cfg, "static_global_distance_bin_weight_min", 0.5))
    bin_max = float(getattr(cfg, "static_global_distance_bin_weight_max", 5.0))
    eps = float(getattr(cfg, "static_global_distance_bin_weight_eps", 1e-3))
    losses: list[torch.Tensor] = []
    weights: list[torch.Tensor] = []
    region_sums = [0.0, 0.0, 0.0]
    region_counts = [0, 0, 0]
    for b in torch.unique(pair_batch, sorted=True).tolist():
        mask = pair_batch == int(b)
        ce_b, hard_b, dist_b = pair_ce[mask], hard[mask], distance[mask]
        counts = torch.bincount(hard_b, minlength=int(centers.numel())).to(torch.float32)
        freq = counts / counts.sum().clamp_min(1.0)
        bin_weight = torch.zeros_like(freq)
        present = counts > 0
        bin_weight[present] = (freq[present] + eps).rsqrt()
        normalizer = (bin_weight * counts).sum() / counts.sum().clamp_min(1.0)
        bin_weight = (bin_weight / normalizer.clamp_min(1e-6)).clamp(bin_min, bin_max)
        weighted_ce = ce_b * bin_weight[hard_b]
        masks = (dist_b <= near_max, (dist_b > near_max) & (dist_b <= mid_max), dist_b > mid_max)
        terms: list[torch.Tensor] = []
        term_weights: list[float] = []
        for index, (region_mask, region_weight) in enumerate(zip(masks, region_weights)):
            if bool(region_mask.any()) and region_weight > 0.0:
                terms.append(weighted_ce[region_mask].mean())
                term_weights.append(region_weight)
                region_sums[index] += float(ce_b[region_mask].detach().sum().item())
                region_counts[index] += int(region_mask.sum().item())
        if terms:
            losses.append(sum(w * term for w, term in zip(term_weights, terms)) / max(sum(term_weights), 1e-8))
            weights.append(complex_weights[int(b)].to(device=logits.device, dtype=torch.float32))
    if losses:
        loss_stack = torch.stack(losses)
        weight_stack = torch.stack(weights)
        numerator = (loss_stack * weight_stack).sum()
        denominator = weight_stack.sum()
        loss = numerator / denominator.clamp_min(1e-8)
    else:
        numerator = logits_f.sum() * 0.0
        denominator = numerator.detach().new_zeros(())
        loss = numerator
    expected = (torch.softmax(logits_f, dim=-1) * centers[None, :]).sum(dim=-1)
    abs_error = (expected - distance).abs()
    return loss, numerator, denominator, {
        "loss_sum": float(numerator.detach().item()),
        "loss_weight_sum": float(denominator.detach().item()),
        "pair_n": float(distance.numel()),
        "ce_sum": float(pair_ce.detach().sum().item()),
        "abs_error_sum": float(abs_error.detach().sum().item()),
        "near_ce_sum": region_sums[0],
        "near_pair_n": float(region_counts[0]),
        "mid_ce_sum": region_sums[1],
        "mid_pair_n": float(region_counts[1]),
        "far_ce_sum": region_sums[2],
        "far_pair_n": float(region_counts[2]),
        "target_bin_sum": float(hard.to(torch.float32).detach().sum().item()),
        "pred_expected_sum": float(expected.detach().sum().item()),
        "unbalanced_ce": float(pair_ce.detach().mean().item()),
        "near_ce": region_sums[0] / max(region_counts[0], 1),
        "mid_ce": region_sums[1] / max(region_counts[1], 1),
        "far_ce": region_sums[2] / max(region_counts[2], 1),
        "target_bin_mean": float(hard.to(torch.float32).detach().mean().item()),
        "pred_expected_distance": float(expected.detach().mean().item()),
        "expected_distance_mae": float(abs_error.detach().mean().item()),
    }


def _distance_branch(
    *,
    static: StaticApoLigandPriorOutput,
    logits: torch.Tensor | None,
    lig_index: torch.Tensor | None,
    res_index: torch.Tensor | None,
    pair_batch: torch.Tensor | None,
    endpoint: Any,
    res_pos: torch.Tensor,
    complex_eligible: torch.Tensor,
    complex_weights: torch.Tensor,
    centers: torch.Tensor,
    cfg: Any,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Dict[str, float],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    device = static.s_lig.device
    if not all(torch.is_tensor(value) for value in (logits, lig_index, res_index, pair_batch)) or logits.numel() == 0:
        z = _zero(static)
        empty = torch.zeros((0,), device=device, dtype=torch.long)
        empty_logits = static.s_lig.new_zeros(
            (0, int(static.global_distance_bin_centers.numel()))
        )
        empty_stats = {
            "loss_sum": 0.0,
            "loss_weight_sum": 0.0,
            "pair_n": 0.0,
            "ce_sum": 0.0,
            "abs_error_sum": 0.0,
            "near_ce_sum": 0.0,
            "near_pair_n": 0.0,
            "mid_ce_sum": 0.0,
            "mid_pair_n": 0.0,
            "far_ce_sum": 0.0,
            "far_pair_n": 0.0,
            "target_bin_sum": 0.0,
            "pred_expected_sum": 0.0,
            "unbalanced_ce": 0.0,
            "near_ce": 0.0,
            "mid_ce": 0.0,
            "far_ce": 0.0,
            "target_bin_mean": 0.0,
            "pred_expected_distance": 0.0,
            "expected_distance_mae": 0.0,
        }
        return z, z, z.detach().new_zeros(()), empty_stats, empty, empty, empty, endpoint.ligand_pos.new_zeros((0,)), empty_logits
    li = lig_index.to(device=device, dtype=torch.long).view(-1)
    ri = res_index.to(device=device, dtype=torch.long).view(-1)
    pb = pair_batch.to(device=device, dtype=torch.long).view(-1)
    if not (int(logits.shape[0]) == int(li.numel()) == int(ri.numel()) == int(pb.numel())):
        raise ValueError("Static distance branch logits/index shape mismatch.")
    B = int(complex_eligible.numel())
    valid = (
        (li >= 0) & (li < int(endpoint.ligand_pos.shape[0]))
        & (ri >= 0) & (ri < int(res_pos.shape[0]))
        & (pb >= 0) & (pb < B)
    )
    if bool(valid.any()):
        valid = valid & endpoint.ligand_valid[li.clamp(0, max(int(endpoint.ligand_valid.numel()) - 1, 0))]
        valid = valid & endpoint.residue_valid[ri.clamp(0, max(int(endpoint.residue_valid.numel()) - 1, 0))]
        valid = valid & complex_eligible[pb.clamp(0, max(B - 1, 0))]
    li, ri, pb = li[valid], ri[valid], pb[valid]
    logits_valid = logits[valid]
    distance = (endpoint.ligand_pos[li] - res_pos[ri]).norm(dim=-1)
    loss, numerator, denominator, stats = _balanced_distance_ce(
        logits=logits_valid,
        distance=distance,
        pair_batch=pb,
        centers=centers,
        cfg=cfg,
        complex_weights=complex_weights,
    )
    return loss, numerator, denominator, stats, li, ri, pb, distance, logits_valid


def _distance_metric_stats(
    prefix: str,
    *,
    local_loss: torch.Tensor,
    branch_stats: Dict[str, float],
) -> Dict[str, float]:
    """Map one distance branch to stable legacy plus raw DDP metric keys."""

    result = {
        f"{prefix}_loss_raw": float(local_loss.detach().item()),
        f"{prefix}_loss_sum": float(branch_stats["loss_sum"]),
        f"{prefix}_loss_weight_sum": float(branch_stats["loss_weight_sum"]),
        f"{prefix}_pair_n": float(branch_stats["pair_n"]),
        f"{prefix}_ce_sum": float(branch_stats["ce_sum"]),
        f"{prefix}_abs_error_sum": float(branch_stats["abs_error_sum"]),
        f"{prefix}_target_bin_sum": float(branch_stats["target_bin_sum"]),
        f"{prefix}_pred_expected_sum": float(branch_stats["pred_expected_sum"]),
        f"{prefix}_ce_unbalanced": float(branch_stats["unbalanced_ce"]),
        f"{prefix}_pred_expected": float(branch_stats["pred_expected_distance"]),
        f"{prefix}_expected_mae": float(branch_stats["expected_distance_mae"]),
    }
    for region in ("near", "mid", "far"):
        result[f"{prefix}_ce_{region}_sum"] = float(
            branch_stats[f"{region}_ce_sum"]
        )
        result[f"{prefix}_pair_{region}_n"] = float(
            branch_stats[f"{region}_pair_n"]
        )
        result[f"{prefix}_ce_{region}"] = float(branch_stats[f"{region}_ce"])
    return result


def _weighted_complex_mean_components(
    values: list[torch.Tensor], weights: list[torch.Tensor], zero: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return local mean plus differentiable numerator/denominator."""

    if not values:
        return zero, zero, zero.detach().new_zeros(())
    value_stack = torch.stack(values)
    weight_stack = torch.stack(weights).to(device=value_stack.device, dtype=torch.float32)
    numerator = (value_stack * weight_stack).sum()
    denominator = weight_stack.sum()
    return numerator / denominator.clamp_min(1e-8), numerator, denominator


def _static_pocket_losses(
    *,
    static: StaticApoLigandPriorOutput,
    endpoint: Any,
    labels: StaticHeavyPocketLabels,
    complex_weights: torch.Tensor,
    cfg: Any,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Dict[str, float],
]:
    zero = _zero(static)
    route = static.route_logits_res.to(torch.float32)
    pocket = static.local_pocket_logits_res.to(torch.float32)
    broad = static.broad_res_mask.to(device=route.device, dtype=torch.bool)
    res_batch = endpoint.res_batch.to(device=route.device, dtype=torch.long)
    if route.shape != pocket.shape or route.shape != broad.shape or int(route.numel()) != int(res_batch.numel()):
        raise ValueError("Anchor-free Static residue score contract mismatch.")
    hard_pos_k = int(max(1, getattr(cfg, "static_pocket_hard_positive_k", 8)))
    hard_neg_k = int(max(1, getattr(cfg, "static_pocket_hard_negative_k", 16)))
    retrieval_margin = float(getattr(cfg, "static_pocket_retrieval_margin", 0.5))
    local_margin = float(getattr(cfg, "static_pocket_local_margin", 0.5))
    retrieval_losses: list[torch.Tensor] = []
    local_losses: list[torch.Tensor] = []
    calibration_losses: list[torch.Tensor] = []
    retrieval_weights: list[torch.Tensor] = []
    local_weights: list[torch.Tensor] = []
    calibration_weights: list[torch.Tensor] = []
    stats = {
        "static_pocket_retrieval_active_n": 0.0,
        "static_pocket_local_rank_active_n": 0.0,
        "static_pocket_calibration_active_n": 0.0,
        "static_pocket_retrieval_hard_positive_n": 0.0,
        "static_pocket_retrieval_hard_negative_n": 0.0,
        "static_pocket_local_hard_positive_n": 0.0,
        "static_pocket_local_hard_negative_n": 0.0,
    }
    B = int(labels.evaluable_complex.numel())
    for b in range(B):
        if not bool(labels.evaluable_complex[b].item()):
            continue
        ids = torch.nonzero((res_batch == b) & labels.mapped_mask, as_tuple=False).view(-1)
        positive_ids = ids[labels.positive_mask[ids]]
        far_ids = ids[labels.far_mask[ids]]
        if positive_ids.numel() > 0 and far_ids.numel() > 0:
            pos_k = min(hard_pos_k, int(positive_ids.numel()))
            neg_k = min(hard_neg_k, int(far_ids.numel()))
            hard_pos = torch.topk(route[positive_ids], k=pos_k, largest=False).values
            hard_neg = torch.topk(route[far_ids], k=neg_k, largest=True).values
            retrieval_losses.append(
                F.softplus(retrieval_margin - hard_pos[:, None] + hard_neg[None, :]).mean()
            )
            retrieval_weights.append(complex_weights[b])
            stats["static_pocket_retrieval_active_n"] += 1.0
            stats["static_pocket_retrieval_hard_positive_n"] += float(pos_k)
            stats["static_pocket_retrieval_hard_negative_n"] += float(neg_k)

        local_positive_ids = positive_ids[broad[positive_ids]]
        local_far_ids = far_ids[broad[far_ids]]
        if local_positive_ids.numel() > 0 and local_far_ids.numel() > 0:
            pos_k = min(hard_pos_k, int(local_positive_ids.numel()))
            neg_k = min(hard_neg_k, int(local_far_ids.numel()))
            hard_pos = torch.topk(pocket[local_positive_ids], k=pos_k, largest=False).values
            hard_neg = torch.topk(pocket[local_far_ids], k=neg_k, largest=True).values
            local_losses.append(
                F.softplus(local_margin - hard_pos[:, None] + hard_neg[None, :]).mean()
            )
            local_weights.append(complex_weights[b])
            positive_bce = F.softplus(-pocket[local_positive_ids]).mean()
            negative_bce = F.softplus(pocket[local_far_ids]).mean()
            calibration_losses.append(0.5 * (positive_bce + negative_bce))
            calibration_weights.append(complex_weights[b])
            stats["static_pocket_local_rank_active_n"] += 1.0
            stats["static_pocket_calibration_active_n"] += 1.0
            stats["static_pocket_local_hard_positive_n"] += float(pos_k)
            stats["static_pocket_local_hard_negative_n"] += float(neg_k)

    retrieval, retrieval_numerator, retrieval_denominator = (
        _weighted_complex_mean_components(retrieval_losses, retrieval_weights, zero)
    )
    local, local_numerator, local_denominator = _weighted_complex_mean_components(
        local_losses, local_weights, zero
    )
    calibration, calibration_numerator, calibration_denominator = (
        _weighted_complex_mean_components(calibration_losses, calibration_weights, zero)
    )
    stats.update(
        {
            "static_pocket_retrieval_loss_sum": float(
                retrieval_numerator.detach().item()
            ),
            "static_pocket_retrieval_loss_weight_sum": float(
                retrieval_denominator.detach().item()
            ),
            "static_pocket_local_rank_loss_sum": float(
                local_numerator.detach().item()
            ),
            "static_pocket_local_rank_loss_weight_sum": float(
                local_denominator.detach().item()
            ),
            "static_pocket_calibration_loss_sum": float(
                calibration_numerator.detach().item()
            ),
            "static_pocket_calibration_loss_weight_sum": float(
                calibration_denominator.detach().item()
            ),
        }
    )
    return (
        retrieval,
        retrieval_numerator,
        retrieval_denominator,
        local,
        local_numerator,
        local_denominator,
        calibration,
        calibration_numerator,
        calibration_denominator,
        stats,
    )


def _static_pf_atom_selector_rank_loss(
    *,
    static: StaticApoLigandPriorOutput,
    labels: StaticHeavyPocketLabels,
    pf_logits: torch.Tensor,
    pf_li: torch.Tensor,
    pf_ri: torch.Tensor,
    pf_pb: torch.Tensor,
    pf_distance: torch.Tensor,
    complex_weights: torch.Tensor,
    cfg: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Align the PF atom-wise Top-k branch with reliable C-alpha near pairs.

    The forward Sparse selector remains label-free. Holo C-alpha/heavy-atom
    targets enter only here, after forward, and never alter the selected edges
    of the current step.
    """

    zero = _zero(static)
    stats = {key: 0.0 for key in STATIC_PF_SELECTOR_RANK_RAW_KEYS}
    if pf_logits.numel() == 0:
        denominator = zero.detach().new_zeros(())
        return zero, zero, denominator, stats
    global_stats = (
        static.global_distogram_stats
        if isinstance(static.global_distogram_stats, dict)
        else {}
    )
    kernel = global_stats.get("route_kernel")
    if not torch.is_tensor(kernel):
        raise ValueError(
            "PF selector rank requires the exact route_kernel used by Static forward."
        )
    forward_sigma = float(global_stats.get("route_sigma", float("nan")))
    configured_sigma = float(getattr(cfg, "static_global_route_sigma", 8.0))
    if not torch.isfinite(torch.tensor(forward_sigma)) or abs(
        forward_sigma - configured_sigma
    ) > 1e-12:
        raise ValueError(
            "PF selector rank route-sigma mismatch: "
            f"forward={forward_sigma} config={configured_sigma}."
        )
    proximity = pair_proximity_from_distogram(pf_logits, kernel=kernel)
    selector_score = selector_score_for_topk(
        proximity,
        dtype=torch.float32,
    )
    # Match the actual forward Top-k ordering under AMP without quantizing the
    # differentiable score used by RankNet. The forward selector casts the
    # logit score to the current Pairformer/logit dtype before torch.topk().
    global_distance_logits = getattr(static, "global_distance_logits", None)
    forward_selector_dtype = (
        global_distance_logits.dtype
        if torch.is_tensor(global_distance_logits)
        else pf_logits.dtype
    )
    selector_score_for_mining = selector_score_for_topk(
        proximity,
        dtype=forward_selector_dtype,
    ).to(dtype=torch.float32)
    pf_li = pf_li.to(device=selector_score.device, dtype=torch.long).view(-1)
    pf_ri = pf_ri.to(device=selector_score.device, dtype=torch.long).view(-1)
    pf_pb = pf_pb.to(device=selector_score.device, dtype=torch.long).view(-1)
    pf_distance = pf_distance.to(
        device=selector_score.device,
        dtype=torch.float32,
    ).view(-1)
    if not (
        selector_score.numel()
        == pf_li.numel()
        == pf_ri.numel()
        == pf_pb.numel()
        == pf_distance.numel()
    ):
        raise ValueError("PF selector rank tensors are not pair-aligned.")
    hard_positive_k = int(max(1, getattr(cfg, "static_pf_selector_rank_hard_positive_k", 4)))
    hard_negative_k = int(max(1, getattr(cfg, "static_pf_selector_rank_hard_negative_k", 8)))
    positive_cutoff = float(getattr(cfg, "static_pf_selector_rank_positive_cutoff", 6.0))
    far_cutoff = float(getattr(cfg, "static_pf_selector_rank_far_cutoff", 10.0))
    if not (0.0 < positive_cutoff < far_cutoff):
        raise ValueError(
            "PF selector rank requires 0 < positive_cutoff < far_cutoff."
        )

    weighted_complex_losses: list[torch.Tensor] = []
    valid_complex_weights: list[torch.Tensor] = []
    B = int(labels.evaluable_complex.numel())
    for b in range(B):
        if not bool(labels.evaluable_complex[b].item()):
            continue
        pair_ids_b = torch.nonzero(pf_pb == b, as_tuple=False).view(-1)
        atom_losses: list[torch.Tensor] = []
        if pair_ids_b.numel() == 0:
            continue
        for ligand_index in torch.unique(pf_li[pair_ids_b], sorted=True).tolist():
            ids = pair_ids_b[pf_li[pair_ids_b] == int(ligand_index)]
            finite = (
                torch.isfinite(selector_score[ids])
                & torch.isfinite(selector_score_for_mining[ids])
                & torch.isfinite(pf_distance[ids])
            )
            stats["static_pf_selector_rank_nonfinite_pair_n"] += float(
                (~finite).sum().item()
            )
            ids = ids[finite]
            if ids.numel() == 0:
                continue
            residue_ids = pf_ri[ids]
            positive_ids = ids[pf_distance[ids] < positive_cutoff]
            reliable_negative = (
                (pf_distance[ids] >= far_cutoff)
                & labels.mapped_mask[residue_ids]
                & labels.far_mask[residue_ids]
            )
            negative_ids = ids[reliable_negative]
            if positive_ids.numel() == 0 or negative_ids.numel() == 0:
                continue

            stats["static_pf_selector_rank_available_positive_pair_n"] += float(
                positive_ids.numel()
            )
            stats["static_pf_selector_rank_available_negative_pair_n"] += float(
                negative_ids.numel()
            )
            pos_k = min(hard_positive_k, int(positive_ids.numel()))
            neg_k = min(hard_negative_k, int(negative_ids.numel()))
            positive_order = torch.topk(
                selector_score_for_mining[positive_ids].detach(),
                k=pos_k,
                largest=False,
            ).indices
            negative_order = torch.topk(
                selector_score_for_mining[negative_ids].detach(),
                k=neg_k,
                largest=True,
            ).indices
            positive_score = selector_score[positive_ids[positive_order]]
            negative_score = selector_score[negative_ids[negative_order]]
            comparisons = negative_score[:, None] - positive_score[None, :]
            atom_losses.append(F.softplus(comparisons).mean())

            stats["static_pf_selector_rank_valid_atom_n"] += 1.0
            stats["static_pf_selector_rank_positive_pair_n"] += float(pos_k)
            stats["static_pf_selector_rank_negative_pair_n"] += float(neg_k)
            stats["static_pf_selector_rank_comparison_n"] += float(comparisons.numel())
            stats["static_pf_selector_rank_violation_n"] += float(
                (comparisons >= 0.0).sum().item()
            )
            stats["static_pf_selector_rank_hard_positive_score_sum"] += float(
                positive_score.detach().sum().item()
            )
            stats["static_pf_selector_rank_hard_positive_score_n"] += float(pos_k)
            stats["static_pf_selector_rank_hard_negative_score_sum"] += float(
                negative_score.detach().sum().item()
            )
            stats["static_pf_selector_rank_hard_negative_score_n"] += float(neg_k)
            stats["static_pf_selector_rank_gap_sum"] += float(
                (positive_score.min() - negative_score.max()).detach().item()
            )
            stats["static_pf_selector_rank_gap_n"] += 1.0
            stats["static_pf_selector_rank_weakest_positive_score_sum"] += float(
                positive_score.min().detach().item()
            )
            stats["static_pf_selector_rank_weakest_positive_score_n"] += 1.0
            stats["static_pf_selector_rank_strongest_negative_score_sum"] += float(
                negative_score.max().detach().item()
            )
            stats["static_pf_selector_rank_strongest_negative_score_n"] += 1.0

        if atom_losses:
            complex_loss = torch.stack(atom_losses).mean()
            weight = complex_weights[b].to(device=complex_loss.device, dtype=torch.float32)
            weighted_complex_losses.append(complex_loss * weight)
            valid_complex_weights.append(weight)
            stats["static_pf_selector_rank_valid_complex_n"] += 1.0

    if weighted_complex_losses:
        numerator = torch.stack(weighted_complex_losses).sum()
        denominator = torch.stack(valid_complex_weights).sum()
        local_loss = numerator / denominator.clamp_min(1e-8)
        stats["static_pf_selector_rank_loss_sum"] = float(numerator.detach().item())
        stats["static_pf_selector_rank_weight_sum"] = float(denominator.detach().item())
    else:
        numerator = zero
        denominator = zero.detach().new_zeros(())
        local_loss = zero
    return local_loss, numerator, denominator, stats


def _empty_result(static: StaticApoLigandPriorOutput | None, batch: Any, mode: str) -> Dict[str, Any]:
    if static is None:
        z = torch.zeros((), device=getattr(batch, "lig_atom_feat").device)
    else:
        z = _zero(static)
    return {
        "loss_distance": z,
        "loss_global_distance": z,
        "loss_global_distance_numerator": z,
        "loss_global_distance_denominator": z.detach().new_zeros(()),
        "loss_pairformer_distance": z,
        "loss_pairformer_distance_numerator": z,
        "loss_pairformer_distance_denominator": z.detach().new_zeros(()),
        "loss_sparse_distance": z,
        "loss_sparse_distance_numerator": z,
        "loss_sparse_distance_denominator": z.detach().new_zeros(()),
        "distance_pairformer_refine_weight": 0.0,
        "distance_sparse_refine_weight": 0.0,
        "loss_pocket_retrieval": z,
        "loss_pocket_retrieval_numerator": z,
        "loss_pocket_retrieval_denominator": z.detach().new_zeros(()),
        "loss_pocket_local_rank": z,
        "loss_pocket_local_rank_numerator": z,
        "loss_pocket_local_rank_denominator": z.detach().new_zeros(()),
        "loss_pocket_calibration": z,
        "loss_pocket_calibration_numerator": z,
        "loss_pocket_calibration_denominator": z.detach().new_zeros(()),
        "loss_pf_selector_rank": z,
        "loss_pf_selector_rank_numerator": z,
        "loss_pf_selector_rank_denominator": z.detach().new_zeros(()),
        "loss_workspace8": z,
        "loss_workspace8_pair_pos_numerator": z,
        "loss_workspace8_pair_pos_denominator": z.detach().new_zeros(()),
        "loss_workspace8_pair_neg_numerator": z,
        "loss_workspace8_pair_neg_denominator": z.detach().new_zeros(()),
        "loss_workspace8_res_pos_numerator": z,
        "loss_workspace8_res_pos_denominator": z.detach().new_zeros(()),
        "loss_workspace8_res_neg_numerator": z,
        "loss_workspace8_res_neg_denominator": z.detach().new_zeros(()),
        "loss_workspace8_rank_pair_numerator": z,
        "loss_workspace8_rank_pair_denominator": z.detach().new_zeros(()),
        "loss_workspace8_rank_res_numerator": z,
        "loss_workspace8_rank_res_denominator": z.detach().new_zeros(()),
        "stats": {"static_labels_available": 0.0, "static_mapping_mode": mode},
    }


def compute_static_trunk_losses(
    *,
    static: StaticApoLigandPriorOutput | None,
    batch: Any,
    cfg: Any,
    optimizer_step: int = 0,
    static_arch_update_step: int | None = None,
) -> Dict[str, Any]:
    """Compute unchanged distance losses plus explicit pocket-residue losses."""

    if static is None:
        return _empty_result(static, batch, "missing_static")
    endpoint = build_static_endpoint_labels(batch, device=static.s_lig.device)
    if endpoint is None or not endpoint.valid:
        return _empty_result(static, batch, endpoint.mapping_mode if endpoint is not None else "missing")
    B = int(endpoint.ligand_complex_valid.numel())
    n_atom_batch = getattr(batch, "n_atom", None)
    if torch.is_tensor(n_atom_batch) and int(n_atom_batch.numel()) != B:
        return _empty_result(static, batch, "batch_complex_count_mismatch")
    device = static.s_lig.device
    res_pos = endpoint.residue_pos.to(device=device, dtype=torch.float32)
    complex_eligible, complex_weights, coverage_stats = _static_complex_coverage(endpoint, cfg, B)
    centers = static.global_distance_bin_centers
    if not torch.is_tensor(centers):
        raise ValueError("Anchor-free Static distance loss requires global distance bin centers.")

    (
        loss_global,
        loss_global_numerator,
        loss_global_denominator,
        global_stats,
        global_li,
        global_ri,
        global_pb,
        global_distance,
        global_logits_valid,
    ) = _distance_branch(
        static=static,
        logits=static.global_distance_logits,
        lig_index=static.global_edge_lig_index,
        res_index=static.global_edge_res_index,
        pair_batch=static.global_edge_batch,
        endpoint=endpoint,
        res_pos=res_pos,
        complex_eligible=complex_eligible,
        complex_weights=complex_weights,
        centers=centers,
        cfg=cfg,
    )
    (
        loss_pf,
        loss_pf_numerator,
        loss_pf_denominator,
        pf_stats,
        pf_li,
        pf_ri,
        pf_pb,
        pf_distance,
        pf_logits_valid,
    ) = _distance_branch(
        static=static,
        logits=static.pairformer_distance_logits,
        lig_index=static.pairformer_edge_lig_index,
        res_index=static.pairformer_edge_res_index,
        pair_batch=static.pairformer_edge_batch,
        endpoint=endpoint,
        res_pos=res_pos,
        complex_eligible=complex_eligible,
        complex_weights=complex_weights,
        centers=centers,
        cfg=cfg,
    )
    (
        loss_sparse,
        loss_sparse_numerator,
        loss_sparse_denominator,
        sparse_stats,
        sparse_li,
        sparse_ri,
        sparse_pb,
        sparse_distance,
        sparse_logits_valid,
    ) = _distance_branch(
        static=static,
        logits=static.selected_global_distance_logits,
        lig_index=static.edge_lig_index,
        res_index=static.edge_res_index,
        pair_batch=static.edge_batch,
        endpoint=endpoint,
        res_pos=res_pos,
        complex_eligible=complex_eligible,
        complex_weights=complex_weights,
        centers=centers,
        cfg=cfg,
    )

    schedule_step = int(optimizer_step if static_arch_update_step is None else static_arch_update_step)
    pf_weight, pf_target, pf_warmup, pf_ramp = resolve_static_pairformer_refine_weight(cfg, schedule_step)
    sparse_weight, sparse_target, sparse_warmup, sparse_ramp = resolve_static_sparse_refine_weight(cfg, schedule_step)
    loss_distance = loss_global
    if pf_distance.numel() > 0:
        loss_distance = loss_distance + pf_weight * loss_pf
    if sparse_distance.numel() > 0:
        loss_distance = loss_distance + sparse_weight * loss_sparse

    labels = build_static_heavy_pocket_labels(
        batch=batch,
        endpoint=endpoint,
        complex_eligible=complex_eligible,
        positive_cutoff=float(getattr(cfg, "static_pocket_positive_cutoff", 6.0)),
        core_cutoff=float(getattr(cfg, "static_pocket_core_cutoff", 4.5)),
        far_cutoff=float(getattr(cfg, "static_pocket_far_cutoff", 10.0)),
    )
    workspace8_enabled = bool(getattr(cfg, "static_workspace8_enabled", False))
    if workspace8_enabled:
        workspace8_targets = build_static_workspace8_targets(
            static=static,
            batch=batch,
            endpoint=endpoint,
            heavy_labels=labels,
            complex_eligible=complex_eligible,
            cutoff=float(getattr(cfg, "static_workspace8_cutoff", 8.0)),
        )
        workspace8_out = compute_static_workspace8_loss(
            static=static,
            targets=workspace8_targets,
            endpoint=endpoint,
            complex_eligible=complex_eligible,
            max_edges=int(getattr(cfg, "static_trunk_max_refined_edges", 768)),
            rank_enabled=float(
                getattr(cfg, "w_static_workspace8_rank", 0.0)
            ) > 0.0,
            rank_margin=float(
                getattr(cfg, "static_workspace8_rank_margin", 1.0)
            ),
            rank_far_cutoff=float(
                getattr(cfg, "static_workspace8_rank_far_cutoff", 10.0)
            ),
            rank_hard_positive_k=int(
                getattr(cfg, "static_workspace8_rank_hard_positive_k", 32)
            ),
            rank_hard_negative_k=int(
                getattr(cfg, "static_workspace8_rank_hard_negative_k", 32)
            ),
        )
    else:
        workspace8_zero = _zero(static)
        workspace8_out = {
            "loss": workspace8_zero,
            "pair_pos_numerator": workspace8_zero,
            "pair_pos_denominator": workspace8_zero.detach().new_zeros(()),
            "pair_neg_numerator": workspace8_zero,
            "pair_neg_denominator": workspace8_zero.detach().new_zeros(()),
            "res_pos_numerator": workspace8_zero,
            "res_pos_denominator": workspace8_zero.detach().new_zeros(()),
            "res_neg_numerator": workspace8_zero,
            "res_neg_denominator": workspace8_zero.detach().new_zeros(()),
            "rank_pair_numerator": workspace8_zero,
            "rank_pair_denominator": workspace8_zero.detach().new_zeros(()),
            "rank_res_numerator": workspace8_zero,
            "rank_res_denominator": workspace8_zero.detach().new_zeros(()),
            "stats": {key: 0.0 for key in STATIC_WORKSPACE8_RAW_KEYS},
        }
    (
        loss_retrieval,
        loss_retrieval_numerator,
        loss_retrieval_denominator,
        loss_local,
        loss_local_numerator,
        loss_local_denominator,
        loss_calibration,
        loss_calibration_numerator,
        loss_calibration_denominator,
        pocket_loss_stats,
    ) = _static_pocket_losses(
        static=static,
        endpoint=endpoint,
        labels=labels,
        complex_weights=complex_weights,
        cfg=cfg,
    )
    pocket_stats = compute_static_pocket_recovery_diagnostics(
        static=static,
        batch=batch,
        endpoint=endpoint,
        complex_eligible=complex_eligible,
        cfg=cfg,
        labels=labels,
    )
    sparse_pocket_stats = _static_sparse_pocket_stats(
        static=static,
        endpoint=endpoint,
        labels=labels,
    )
    selector_weight = float(getattr(cfg, "w_static_pf_selector_rank", 0.0))
    workspace_stage = str(
        getattr(cfg, "static_workspace8_stage", "DISABLED")
    ).upper()
    selector_gradient_active = bool(
        selector_weight > 0.0
        and (
            not workspace8_enabled
            or workspace_stage == "A2"
        )
    )
    selector_diag_active = bool(
        getattr(cfg, "static_pf_selector_diagnostics", False)
    ) or selector_gradient_active
    if selector_diag_active:
        selector_context = (
            torch.enable_grad() if selector_gradient_active else torch.no_grad()
        )
        with selector_context:
            selector_loss, selector_numerator, selector_denominator, selector_stats = (
                _static_pf_atom_selector_rank_loss(
                    static=static,
                    labels=labels,
                    pf_logits=pf_logits_valid,
                    pf_li=pf_li,
                    pf_ri=pf_ri,
                    pf_pb=pf_pb,
                    pf_distance=pf_distance,
                    complex_weights=complex_weights,
                    cfg=cfg,
                )
            )
    else:
        selector_loss = _zero(static)
        selector_numerator = selector_loss
        selector_denominator = selector_loss.detach().new_zeros(())
        selector_stats = {
            key: 0.0 for key in STATIC_PF_SELECTOR_RANK_RAW_KEYS
        }
    if selector_diag_active:
        sparse_interface_stats = _static_sparse_interface_stats(
            static=static,
            endpoint=endpoint,
            labels=labels,
            complex_eligible=complex_eligible,
            global_ri=global_ri,
            global_pb=global_pb,
            global_distance=global_distance,
            pf_li=pf_li,
            pf_ri=pf_ri,
            pf_pb=pf_pb,
            pf_distance=pf_distance,
            sparse_li=sparse_li,
            sparse_ri=sparse_ri,
            sparse_pb=sparse_pb,
            sparse_distance=sparse_distance,
        )
    else:
        sparse_interface_stats = {
            key: 0.0 for key in STATIC_SPARSE_INTERFACE_RAW_KEYS
        }

    pf_key = pf_li.to(torch.int64) * max(int(res_pos.shape[0]), 1) + pf_ri.to(torch.int64)
    sparse_key = sparse_li.to(torch.int64) * max(int(res_pos.shape[0]), 1) + sparse_ri.to(torch.int64)
    if pf_key.numel() and sparse_key.numel():
        sparse_sorted = torch.sort(sparse_key).values
        pos = torch.searchsorted(sparse_sorted, pf_key)
        retained = (pos < sparse_sorted.numel()) & (sparse_sorted[pos.clamp_max(int(sparse_sorted.numel()) - 1)] == pf_key)
    else:
        retained = torch.zeros_like(pf_key, dtype=torch.bool)
    support_stats = {
        "static_pf_respoint_near_4p5_n": float((pf_distance < 4.5).sum().item()),
        "static_sparse_retained_pf_respoint_near_4p5_n": float(((pf_distance < 4.5) & retained).sum().item()),
        "static_pf_respoint_near_6A_n": float((pf_distance < 6.0).sum().item()),
        "static_sparse_retained_pf_respoint_near_6A_n": float(((pf_distance < 6.0) & retained).sum().item()),
    }
    forward_stats = static.pairformer_stats if isinstance(static.pairformer_stats, dict) else {}
    sparse_cap_stats = {
        "static_sparse_pre_cap_unique_pair_sum": float(forward_stats.get("sparse_pre_cap_unique_pair_sum", 0.0)),
        "static_sparse_post_cap_pair_sum": float(forward_stats.get("sparse_post_cap_pair_sum", 0.0)),
        "static_sparse_feasible_pair_sum": float(forward_stats.get("sparse_feasible_pair_sum", 0.0)),
        "static_sparse_cap_evaluable_n": float(forward_stats.get("sparse_cap_evaluable_n", 0.0)),
        "static_sparse_cap_applied_n": float(forward_stats.get("sparse_cap_applied_n", 0.0)),
        "static_workspace8_pre_cap_candidate_sum": float(forward_stats.get("workspace8_pre_cap_candidate_sum", 0.0)),
        "static_workspace8_residue_anchor_sum": float(forward_stats.get("workspace8_residue_anchor_sum", 0.0)),
        "static_workspace8_ligand_anchor_sum": float(forward_stats.get("workspace8_ligand_anchor_sum", 0.0)),
        "static_workspace8_unique_anchor_sum": float(forward_stats.get("workspace8_unique_anchor_sum", 0.0)),
        "static_workspace8_core_sum": float(forward_stats.get("workspace8_core_sum", 0.0)),
        "static_workspace8_boundary_sum": float(forward_stats.get("workspace8_boundary_sum", 0.0)),
        "static_workspace8_selected_residue_sum_phase2": float(forward_stats.get("workspace8_selected_residue_sum_phase2", 0.0)),
        "static_workspace8_ligand_atom_covered_sum": float(forward_stats.get("workspace8_ligand_atom_covered_sum", 0.0)),
        "static_workspace8_ligand_atom_evaluable_sum": float(forward_stats.get("workspace8_ligand_atom_evaluable_sum", 0.0)),
        "static_workspace8_anchor_cap_infeasible_n": float(forward_stats.get("workspace8_anchor_cap_infeasible_n", 0.0)),
    }

    recycle_stats: Dict[str, float] = {}
    debug_logits = static.recycle_stats.get("debug_global_distance_logits_by_pass", ()) if isinstance(static.recycle_stats, dict) else ()
    global_logits = static.global_distance_logits
    if isinstance(debug_logits, (tuple, list)) and torch.is_tensor(global_logits):
        valid_lookup = global_li.to(torch.int64) * max(int(res_pos.shape[0]), 1) + global_ri.to(torch.int64)
        all_key = static.global_edge_lig_index.to(torch.int64) * max(int(res_pos.shape[0]), 1) + static.global_edge_res_index.to(torch.int64)
        order = torch.argsort(all_key, stable=True)
        sorted_key = all_key[order]
        positions = torch.searchsorted(sorted_key, valid_lookup) if valid_lookup.numel() else valid_lookup
        for pass_index, pass_logits in enumerate(debug_logits):
            if not torch.is_tensor(pass_logits) or pass_logits.shape != global_logits.shape or positions.numel() == 0:
                continue
            _, _, _, pass_stats = _balanced_distance_ce(
                logits=pass_logits.to(device=device)[order[positions]],
                distance=global_distance,
                pair_batch=global_pb,
                centers=centers,
                cfg=cfg,
                complex_weights=complex_weights,
            )
            recycle_stats[f"static_recycle_pass{pass_index}_distance_ce"] = float(pass_stats["unbalanced_ce"])
            recycle_stats[f"static_recycle_pass{pass_index}_distance_mae"] = float(pass_stats["expected_distance_mae"])

    stats: Dict[str, Any] = {
        "static_labels_available": float(bool(complex_eligible.any())),
        "static_mapping_mode": endpoint.mapping_mode,
        "static_arch_update_step": float(schedule_step),
        "static_anchor_free_contract": 1.0,
        **coverage_stats,
        **pocket_loss_stats,
        **selector_stats,
        **workspace8_out["stats"],
        **pocket_stats,
        **support_stats,
        **sparse_cap_stats,
        **sparse_pocket_stats,
        **sparse_interface_stats,
        **recycle_stats,
        **_distance_metric_stats(
            "static_global_distance",
            local_loss=loss_global,
            branch_stats=global_stats,
        ),
        **_distance_metric_stats(
            "static_pairformer_distance",
            local_loss=loss_pf,
            branch_stats=pf_stats,
        ),
        **_distance_metric_stats(
            "static_sparse_distance",
            local_loss=loss_sparse,
            branch_stats=sparse_stats,
        ),
        "static_pairformer_refine_weight": float(pf_weight),
        "static_pairformer_distance_refine_weight": float(pf_weight),
        "static_pairformer_refine_weight_target": float(pf_target),
        "static_pairformer_refine_warmup_updates": float(pf_warmup),
        "static_pairformer_refine_ramp_updates": float(pf_ramp),
        "static_sparse_refine_weight": float(sparse_weight),
        "static_sparse_distance_refine_weight": float(sparse_weight),
        "static_sparse_refine_weight_target": float(sparse_target),
        "static_sparse_refine_warmup_updates": float(sparse_warmup),
        "static_sparse_refine_ramp_updates": float(sparse_ramp),
        "static_pocket_loss_warmup_scale": resolve_static_pocket_loss_scale(cfg, schedule_step),
        "static_pf_selector_rank_ramp_scale": resolve_static_pf_selector_rank_scale(
            cfg, schedule_step
        ),
        "static_pf_selector_rank_start_update": float(
            getattr(cfg, "static_pf_selector_rank_start_update", 0)
        ),
        "static_final_broad_pair_n": float(static.final_broad_distance_logits.shape[0]) if torch.is_tensor(static.final_broad_distance_logits) else 0.0,
        "static_pocket_pool_topm": float(static.global_distogram_stats.get("pocket_pool_topm", 0.0)) if isinstance(static.global_distogram_stats, dict) else 0.0,
    }
    derive_static_retrieval_rates(stats)
    return {
        "loss_distance": loss_distance,
        "loss_global_distance": loss_global,
        "loss_global_distance_numerator": loss_global_numerator,
        "loss_global_distance_denominator": loss_global_denominator,
        "loss_pairformer_distance": loss_pf,
        "loss_pairformer_distance_numerator": loss_pf_numerator,
        "loss_pairformer_distance_denominator": loss_pf_denominator,
        "loss_sparse_distance": loss_sparse,
        "loss_sparse_distance_numerator": loss_sparse_numerator,
        "loss_sparse_distance_denominator": loss_sparse_denominator,
        "distance_pairformer_refine_weight": float(pf_weight),
        "distance_sparse_refine_weight": float(sparse_weight),
        "loss_pocket_retrieval": loss_retrieval,
        "loss_pocket_retrieval_numerator": loss_retrieval_numerator,
        "loss_pocket_retrieval_denominator": loss_retrieval_denominator,
        "loss_pocket_local_rank": loss_local,
        "loss_pocket_local_rank_numerator": loss_local_numerator,
        "loss_pocket_local_rank_denominator": loss_local_denominator,
        "loss_pocket_calibration": loss_calibration,
        "loss_pocket_calibration_numerator": loss_calibration_numerator,
        "loss_pocket_calibration_denominator": loss_calibration_denominator,
        "loss_pf_selector_rank": selector_loss,
        "loss_pf_selector_rank_numerator": selector_numerator,
        "loss_pf_selector_rank_denominator": selector_denominator,
        "loss_workspace8": workspace8_out["loss"],
        "loss_workspace8_pair_pos_numerator": workspace8_out["pair_pos_numerator"],
        "loss_workspace8_pair_pos_denominator": workspace8_out["pair_pos_denominator"],
        "loss_workspace8_pair_neg_numerator": workspace8_out["pair_neg_numerator"],
        "loss_workspace8_pair_neg_denominator": workspace8_out["pair_neg_denominator"],
        "loss_workspace8_res_pos_numerator": workspace8_out["res_pos_numerator"],
        "loss_workspace8_res_pos_denominator": workspace8_out["res_pos_denominator"],
        "loss_workspace8_res_neg_numerator": workspace8_out["res_neg_numerator"],
        "loss_workspace8_res_neg_denominator": workspace8_out["res_neg_denominator"],
        "loss_workspace8_rank_pair_numerator": workspace8_out["rank_pair_numerator"],
        "loss_workspace8_rank_pair_denominator": workspace8_out["rank_pair_denominator"],
        "loss_workspace8_rank_res_numerator": workspace8_out["rank_res_numerator"],
        "loss_workspace8_rank_res_denominator": workspace8_out["rank_res_denominator"],
        "stats": stats,
    }
