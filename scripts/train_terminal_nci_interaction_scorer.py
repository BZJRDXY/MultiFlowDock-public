#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multiflowdock.data import CacheGraphDataset, MultiCacheGraphDataset, collate_packed, list_complex_ids
from multiflowdock.models.static_apo_ligand_prior_trunk import StaticApoLigandPriorTrunk
from multiflowdock.models.terminal_nci_interaction_scorer import (
    TerminalEquivariantNCIConfig,
    TerminalEquivariantNCIInteractionScorer,
    count_trainable_parameters,
    terminal_nci_interaction_loss,
)

from scripts.train_terminal_affinity_scorer import (  # reuse stable terminal-scorer plumbing
    DEFAULT_OPTIONAL_SIDECARS,
    DEFAULT_SIDECARS,
    _candidate_lig_pos,
    _candidate_prot_atom_inputs,
    _candidate_res_pos,
    _cache_roots,
    _distributed_mean_stats,
    _distributed_sum,
    _expand_config_argv,
    _latest_static_checkpoint,
    _load_simple_yaml,
    _optional_batch_tensor,
    _static_kwargs,
    build_static_trunk,
    is_main,
    load_static_weights,
    setup_ddp,
)


NCI_MONITOR_KEYS = (
    "loss_total",
    "loss_exist",
    "loss_type",
    "loss_geom",
    "loss_rank",
    "loss_pos_score",
    "loss_exist_pos",
    "loss_exist_neg",
    "loss_type_pos",
    "loss_type_neg",
    "loss_lig_site",
    "loss_res_site",
    "loss_is_finite",
    "logits_exist_finite",
    "logits_type_finite",
    "geom_pred_finite",
    "lig_site_logits_finite",
    "res_site_logits_finite",
    "raw_exist_finite",
    "raw_type_finite",
    "raw_geom_pred_finite",
    "raw_lig_site_finite",
    "raw_res_site_finite",
    "edge_final_finite",
    "raw_edge_final_finite",
    "raw_exist_absmax",
    "raw_type_absmax",
    "raw_geom_pred_absmax",
    "edge_final_absmax",
    "raw_edge_final_absmax",
    "edge_final_head_absmax",
    "label_pair_n_raw",
    "label_pair_n",
    "label_pair_filtered_invalid_holo_res_n",
    "label_pair_filtered_oob_lig_n",
    "label_pair_filtered_oob_res_n",
    "label_pair_filtered_cross_batch_n",
    "label_pair_filtered_unrepresentable_n",
    "positive_holo_res_valid_frac",
    "terminal_label_representable_frac",
    "label_type_pos_n",
    "candidate_edge_n",
    "raw_core_edge_n",
    "raw_shell_edge_n",
    "raw_static_edge_n",
    "raw_hardneg_edge_n",
    "raw_far_edge_n",
    "raw_atom_shell_edge_n",
    "raw_donor_acceptor_edge_n",
    "raw_charge_edge_n",
    "raw_aromatic_edge_n",
    "raw_special_edge_n",
    "dedup_core_edge_n",
    "dedup_shell_edge_n",
    "dedup_static_edge_n",
    "dedup_hardneg_edge_n",
    "dedup_far_edge_n",
    "prequota_edge_n",
    "final_edge_n",
    "candidate_positive_edge_n",
    "positive_pair_candidate_recall",
    "positive_pair_missing_n",
    "positive_res_candidate_recall",
    "positive_res_missing_n",
    "positive_type_candidate_recall",
    "positive_type_missing_n",
    "positive_type_class_recall_mean",
    "positive_type_class_recall_min",
    "positive_type_class_label_n",
    "positive_edge_frac",
    "type_negative_weight_effective_mean",
    "type_negative_edge_n",
    "type_positive_edge_n",
    "positive_candidate_core_n",
    "positive_candidate_shell_n",
    "positive_candidate_static_n",
    "positive_candidate_hardneg_n",
    "positive_candidate_far_n",
    "positive_candidate_core_frac",
    "positive_candidate_shell_frac",
    "positive_candidate_static_frac",
    "positive_candidate_hardneg_frac",
    "positive_candidate_far_frac",
    "nci_loss_coverage_weight",
    "nci_low_candidate_coverage",
    "geom_valid_n",
    "n_edges",
    "core_edge_frac",
    "shell_edge_frac",
    "static_edge_frac",
    "static_global_view_used",
    "hardneg_edge_frac",
    "far_edge_frac",
    "atom_context_valid_frac",
    "local_vector_norm",
    "res_edge_dist_mean",
    "res_edge_contact_frac_4p5",
    "atom_contact_frac_4p5",
    "protein_atom_feat_used",
    "protein_atom_feat_valid_frac",
    "protein_atom_feat_source_cold_frac",
    "sidechain_flag_used",
    "backbone_flag_used",
    "ligand_chem_used",
    "raw_lig_res_min_dist",
    "raw_lig_res_contact4p5_pair_count",
    "raw_lig_prot_atom_min_dist",
    "raw_lig_prot_atom_contact4p5_pair_count",
    "terminal_holo_ligand_available",
    "terminal_holo_residue_available",
    "terminal_holo_residue_valid_frac",
    "terminal_positive_holo_res_label_n",
    "terminal_positive_holo_res_valid_n",
    "terminal_positive_holo_res_invalid_n",
    "terminal_positive_holo_res_valid_frac",
    "terminal_cold_protein_atom_available",
    "terminal_bad_geometry_skip_n",
    "candidate_mode_full_lig_res",
    "candidate_mode_full_ligres_compact",
    "full_edge_n",
    "full_universe_edge_n",
    "selector_edge_n",
    "compact_edge_n",
    "edge_compression_ratio",
    "positive_preserved_edge_n",
    "selector_pair_recall_before_positive_union",
    "selector_type_recall_before_positive_union",
    "selector_missing_n_before_positive_union",
    "train_positive_pair_recall",
    "train_positive_type_recall",
    "train_positive_missing_n",
    "compact_positive_overflow",
    "full_pos_edge_n",
    "full_unlabeled_edge_n",
    "full_pos_edge_frac",
    "full_role_core_frac",
    "full_role_near_frac",
    "full_role_pocket_frac",
    "full_role_static_frac",
    "full_role_hardneg_frac",
    "full_role_far_frac",
    "full_edge_dist_mean",
    "full_role_distance_source_atom_min_frac",
    "static_matched_frac",
    "static_prior_high_frac",
    "static_hardneg_edge_n",
    "dense_exist_neg_sampled_n",
    "dense_type_neg_sampled_n",
    "dense_ohem_neg_n",
    "dense_core_neg_n",
    "dense_near_neg_n",
    "dense_pocket_neg_n",
    "dense_static_neg_n",
    "dense_far_neg_n",
    "dense_exist_train_edge_n",
    "dense_type_train_edge_n",
    "top20_pair_precision_batch",
    "top50_pair_recall_batch",
    "mean_positive_rank_batch",
    "dense_mean_pos_score",
    "dense_mean_hard_neg_score",
    "dense_rank_gap",
    "dense_logit_rank_gap",
    "rank_pos_n",
    "rank_neg_n",
    "rank_pair_n",
    "exist_logit_pos_mean",
    "exist_logit_pos_std",
    "exist_logit_neg_mean",
    "exist_logit_neg_std",
    "type_true_logit_pos_mean",
    "type_true_logit_pos_std",
    "type_false_logit_pos_mean",
    "type_false_logit_pos_std",
    "type_neg_max_logit_mean",
    "type_neg_max_logit_std",
    "score_pos_mean",
    "score_pos_std",
    "score_neg_mean",
    "score_neg_std",
    "rank_score_pos_mean",
    "rank_score_pos_std",
    "rank_score_neg_mean",
    "rank_score_neg_std",
    "grad_norm_exist_head",
    "grad_norm_type_head",
    "grad_norm_pair_blocks",
    "grad_norm_geom_head",
    "epoch_end_grad_flush_steps",
) + tuple(f"positive_type_candidate_recall_c{i:02d}" for i in range(14))


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train standalone terminal / near-bound equivariant NCI interaction scorer.")
    p.add_argument("--config", action="append", default=[])
    p.add_argument("--cache_roots", nargs="*", default=None)
    p.add_argument("--cache_root", default="")
    p.add_argument("--outdir", required=True)
    p.add_argument("--static_ckpt", required=True, help="Checkpoint containing static_trunk.* tensors.")
    p.add_argument("--static_ckpt_refresh_dir", default="")
    p.add_argument("--static_ckpt_refresh_every_epochs", type=int, default=0)
    p.add_argument("--resume", default="", help="Resume a terminal NCI scorer checkpoint.")
    p.add_argument("--reset_scoring_heads_on_resume", type=int, default=0, choices=[0, 1], help="When resuming, reinitialize exist/type/geom/site heads and skip optimizer state loading.")
    p.add_argument("--nci_zero_logit_failfast_enable", type=int, default=1, choices=[0, 1], help="Abort if positive/negative scores stay at the 0-logit 0.25 baseline after warmup steps.")
    p.add_argument("--nci_zero_logit_failfast_steps", type=int, default=100)
    p.add_argument("--use_only_interaction_labeled_samples", type=int, default=1, choices=[0, 1])
    p.add_argument("--filter_empty_interaction_sidecars", type=int, default=1, choices=[0, 1], help="When filtering interaction-labeled samples, keep only sidecars with at least one positive pair type.")
    p.add_argument("--overfit", type=int, default=0)
    p.add_argument("--sidecar_names", nargs="*", default=DEFAULT_SIDECARS)
    p.add_argument("--optional_sidecar_names", nargs="*", default=DEFAULT_OPTIONAL_SIDECARS)
    p.add_argument("--strict_sidecars", type=int, default=0, choices=[0, 1])
    p.add_argument("--device", default="cuda")
    p.add_argument("--ddp", action="store_true")
    p.add_argument("--ddp_find_unused_parameters", type=int, default=1, choices=[0, 1])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--steps_per_epoch", type=int, default=0)
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--amp_dtype", default="bf16", choices=["bf16", "fp16"])
    p.add_argument("--log_every_steps", type=int, default=20)
    p.add_argument("--save_every_steps", type=int, default=1000)
    p.add_argument("--save_latest_every_steps", type=int, default=100)
    p.add_argument("--require_terminal_holo_ligand", type=int, default=1, choices=[0, 1])
    p.add_argument("--require_terminal_holo_residue", type=int, default=1, choices=[0, 1])
    p.add_argument("--require_terminal_holo_protein_atoms", type=int, default=1, choices=[0, 1])
    p.add_argument("--min_terminal_holo_res_valid_frac", type=float, default=0.50)
    p.add_argument("--skip_bad_terminal_geometry", type=int, default=1, choices=[0, 1], help="Skip terminal NCI samples that fail required holo/cold geometry checks instead of aborting a long single-GPU run.")
    p.add_argument("--require_terminal_positive_holo_res_valid", type=int, default=1, choices=[0, 1], help="For PLIP/NCI terminal labels, require positive residue labels to have valid holo residue coordinates.")
    p.add_argument("--mask_invalid_terminal_positive_pairs", type=int, default=1, choices=[0, 1], help="Mask loss labels whose positive residue lacks valid holo coordinates instead of silently training them against apo fallback geometry.")

    p.add_argument("--static_trunk_use_esm", type=int, default=1, choices=[0, 1])
    p.add_argument("--static_trunk_hidden", type=int, default=256)
    p.add_argument("--static_trunk_pair_hidden", type=int, default=160)
    p.add_argument("--static_trunk_context_hidden", type=int, default=224)
    p.add_argument("--static_trunk_protein_layers", type=int, default=8)
    p.add_argument("--static_trunk_ligand_layers", type=int, default=6)
    p.add_argument("--static_trunk_cross_layers", type=int, default=8)
    p.add_argument("--static_trunk_recycle_steps", type=int, default=3)
    p.add_argument(
        "--static_trunk_global_recycle_steps",
        type=int,
        default=0,
        choices=[0, 1, 3],
        help="0=derive from the Static checkpoint architecture; explicit values must match it.",
    )
    p.add_argument("--static_trunk_recycle_detach", type=int, default=1, choices=[0, 1])
    p.add_argument("--static_trunk_max_refined_edges", type=int, default=768)
    p.add_argument("--static_global_distance_bin_centers", type=str, default="2,3,4,5,6,7,8,9,10,11,12,14,16,18,20,22,24,26,28,30,32,36,40,48")
    p.add_argument("--static_global_distogram_rank", type=int, default=24)
    p.add_argument("--static_global_distogram_chunk_size", type=int, default=128)
    p.add_argument("--static_global_route_topm", type=int, default=4)
    p.add_argument("--static_global_route_sigma", type=float, default=8.0)
    p.add_argument("--static_global_route_residue_quota", type=float, default=0.30)
    p.add_argument("--static_trunk_checkpoint_cross_blocks", type=int, default=0, choices=[0, 1])
    p.add_argument("--static_trunk_checkpoint_protein_tail", type=int, default=0, choices=[0, 1])

    p.add_argument("--nci_single_dim", type=int, default=320)
    p.add_argument("--nci_pair_dim", type=int, default=384)
    p.add_argument("--nci_ffn_dim", type=int, default=768)
    p.add_argument("--nci_layers", type=int, default=5)
    p.add_argument("--nci_dropout", type=float, default=0.05)
    p.add_argument("--nci_geom_rbf_n", type=int, default=32)
    p.add_argument("--nci_geom_dmax", type=float, default=20.0)
    p.add_argument("--nci_max_pair_edges", type=int, default=4096)
    p.add_argument("--nci_pair_radius", type=float, default=10.0)
    p.add_argument("--nci_contact_radius", type=float, default=4.5)
    p.add_argument("--nci_atom_site_radius", type=float, default=8.0)
    p.add_argument("--nci_static_top_edges", type=int, default=1024)
    p.add_argument("--nci_far_context_edges", type=int, default=192)
    p.add_argument("--nci_pocket_top_res", type=int, default=128)
    p.add_argument("--nci_atom_shell_radius", type=float, default=12.0)
    p.add_argument("--nci_chem_source_enable", type=int, default=1, choices=[0, 1])
    p.add_argument("--nci_donor_acceptor_radius", type=float, default=8.0)
    p.add_argument("--nci_charge_source_radius", type=float, default=10.0)
    p.add_argument("--nci_aromatic_source_radius", type=float, default=10.0)
    p.add_argument("--nci_special_source_radius", type=float, default=12.0)
    p.add_argument("--nci_max_donor_acceptor_edges", type=int, default=1024)
    p.add_argument("--nci_max_charge_edges", type=int, default=512)
    p.add_argument("--nci_max_aromatic_edges", type=int, default=512)
    p.add_argument("--nci_max_special_edges", type=int, default=256)
    p.add_argument("--nci_role_quota_enable", type=int, default=1, choices=[0, 1])
    p.add_argument("--nci_role_quota_core_frac", type=float, default=0.45)
    p.add_argument("--nci_role_quota_shell_frac", type=float, default=0.30)
    p.add_argument("--nci_role_quota_static_frac", type=float, default=0.10)
    p.add_argument("--nci_role_quota_hardneg_frac", type=float, default=0.10)
    p.add_argument("--nci_role_quota_far_frac", type=float, default=0.05)
    p.add_argument("--nci_atom_site_topk", type=int, default=12)
    p.add_argument("--nci_atom_site_rbf_n", type=int, default=24)
    p.add_argument("--nci_atom_site_hidden", type=int, default=160)
    p.add_argument("--nci_atom_site_scalar_dim", type=int, default=192)
    p.add_argument("--nci_atom_site_vector_channels", type=int, default=48)
    p.add_argument("--nci_atom_site_prot_feat_dim", type=int, default=32)
    p.add_argument("--nci_type_count", type=int, default=14)
    p.add_argument("--use_ligand_chem", type=int, default=1, choices=[0, 1])
    p.add_argument("--use_protein_atom_site", type=int, default=1, choices=[0, 1])
    p.add_argument("--use_protein_atom_feat", type=int, default=1, choices=[0, 1])
    p.add_argument("--trust_cold_prot_atom_feature_order", type=int, default=0, choices=[0, 1])

    # Dense full ligand atom × residue mode. Sparse mode remains available for
    # debugging and low-cost comparison. In full_lig_res mode, role/quota fields
    # no longer crop candidates; roles only drive PU/OHEM loss sampling.
    p.add_argument("--nci_candidate_mode", default="sparse", choices=["sparse", "full_lig_res", "full_ligres_compact"])
    p.add_argument("--nci_max_full_lig_res_edges", type=int, default=0)
    p.add_argument("--nci_full_train_compact_enable", type=int, default=1, choices=[0, 1])
    p.add_argument("--nci_max_full_train_edges", type=int, default=8192)
    p.add_argument("--nci_max_full_infer_edges", type=int, default=8192)
    p.add_argument("--nci_preserve_all_positive_train", type=int, default=1, choices=[0, 1])
    p.add_argument("--nci_selector_w_geometry", type=float, default=0.50)
    p.add_argument("--nci_selector_w_static", type=float, default=0.35)
    p.add_argument("--nci_selector_w_role", type=float, default=0.15)
    p.add_argument("--nci_selector_core_topk", type=int, default=1024)
    p.add_argument("--nci_selector_near_topk", type=int, default=2048)
    p.add_argument("--nci_selector_pocket_topk", type=int, default=2048)
    p.add_argument("--nci_selector_static_topk", type=int, default=2048)
    p.add_argument("--nci_selector_hardneg_topk", type=int, default=1024)
    p.add_argument("--nci_selector_far_topk", type=int, default=256)
    p.add_argument("--nci_full_core_radius", type=float, default=4.5)
    p.add_argument("--nci_full_near_radius", type=float, default=8.0)
    p.add_argument("--nci_full_pocket_radius", type=float, default=20.0)
    p.add_argument("--nci_full_static_prior_min_score", type=float, default=0.70)
    p.add_argument("--nci_dense_loss_enable", type=int, default=1, choices=[0, 1])
    p.add_argument("--nci_exist_core_neg_per_pos", type=int, default=4)
    p.add_argument("--nci_exist_near_neg_per_pos", type=int, default=8)
    p.add_argument("--nci_exist_pocket_neg_per_pos", type=int, default=8)
    p.add_argument("--nci_exist_static_neg_per_pos", type=int, default=4)
    p.add_argument("--nci_exist_ohem_neg_per_pos", type=int, default=16)
    p.add_argument("--nci_exist_far_neg_per_pos", type=int, default=2)
    p.add_argument("--nci_max_exist_neg_edges", type=int, default=2048)
    p.add_argument("--nci_type_hard_neg_per_pos", type=int, default=16)
    p.add_argument("--nci_max_type_neg_edges", type=int, default=1024)
    p.add_argument("--nci_type_neg_weight_dense", type=float, default=0.03)
    p.add_argument("--nci_exist_gamma_pos", type=float, default=1.0)
    p.add_argument("--nci_exist_gamma_neg", type=float, default=4.0)
    p.add_argument("--nci_type_gamma_pos", type=float, default=0.0)
    p.add_argument("--nci_type_gamma_neg", type=float, default=4.0)
    p.add_argument("--nci_type_asl_clip", type=float, default=0.05)
    p.add_argument("--nci_class_balance_enable", type=int, default=0, choices=[0, 1])
    p.add_argument("--nci_class_weight_clip", type=float, default=5.0)
    p.add_argument("--nci_ohem_warmup_steps", type=int, default=1000)
    p.add_argument("--nci_ohem_model_weight_warmup", type=float, default=0.25)
    p.add_argument("--nci_ohem_static_weight_warmup", type=float, default=0.50)
    p.add_argument("--nci_ohem_geom_weight_warmup", type=float, default=0.25)
    p.add_argument("--nci_ohem_model_weight", type=float, default=0.70)
    p.add_argument("--nci_ohem_static_weight", type=float, default=0.20)
    p.add_argument("--nci_ohem_geom_weight", type=float, default=0.10)
    p.add_argument("--nci_dense_rank_hard_neg_per_pos", type=int, default=16)
    p.add_argument("--nci_dense_rank_margin", type=float, default=0.15)
    p.add_argument("--nci_dense_exist_neg_loss_weight", type=float, default=0.25)
    p.add_argument("--nci_dense_type_neg_loss_weight", type=float, default=0.10)
    p.add_argument("--nci_dense_rank_score_mode", default="logit_sum", choices=["logit_sum", "prob_product"])
    p.add_argument("--nci_dense_rank_allpos_enable", type=int, default=1, choices=[0, 1])
    p.add_argument("--nci_pos_score_pull_enable", type=int, default=1, choices=[0, 1])

    p.add_argument("--w_nci_exist", type=float, default=1.0)
    p.add_argument("--w_nci_type", type=float, default=1.0)
    p.add_argument("--w_nci_geom", type=float, default=0.15)
    p.add_argument("--w_nci_rank", type=float, default=0.20)
    p.add_argument("--w_nci_pos_score", type=float, default=0.0)
    p.add_argument("--w_nci_lig_site", type=float, default=0.15)
    p.add_argument("--w_nci_res_site", type=float, default=0.15)
    p.add_argument("--nci_geom_huber_beta", type=float, default=1.0)
    p.add_argument("--nci_neg_far_weight", type=float, default=0.05)
    p.add_argument("--nci_neg_shell_weight", type=float, default=0.35)
    p.add_argument("--nci_neg_static_weight", type=float, default=0.50)
    p.add_argument("--nci_neg_core_weight", type=float, default=0.75)
    p.add_argument("--nci_type_negative_weight", type=float, default=0.10)
    p.add_argument("--nci_type_hardneg_negative_weight", type=float, default=0.10)
    p.add_argument("--nci_rank_margin", type=float, default=0.35)
    p.add_argument("--nci_min_pair_candidate_recall_for_loss", type=float, default=0.0)
    p.add_argument("--nci_min_type_candidate_recall_for_loss", type=float, default=0.0)
    p.add_argument("--nci_low_coverage_loss_scale", type=float, default=1.0)
    return p


def _has_positive_interaction_sidecar(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        side = torch.load(path, map_location="cpu")
    except Exception:
        return False
    mask = side.get("pair_type_mask", None) if isinstance(side, dict) else None
    return torch.is_tensor(mask) and int(mask.numel()) > 0 and bool(mask.to(torch.float32).sum().item() > 0)


def _interaction_ids_by_root(cache_roots: Iterable[str], *, require_positive: bool = False) -> Dict[str, list[str]]:
    out: Dict[str, list[str]] = {}
    for root in cache_roots:
        ids: list[str] = []
        r = Path(root)
        for cid in list_complex_ids(r):
            sidecar = r / cid / "interaction_sidecar.pt"
            if not sidecar.exists():
                continue
            if require_positive and not _has_positive_interaction_sidecar(sidecar):
                continue
            else:
                ids.append(cid)
        out[str(r)] = ids
    return out


def _make_dataset(args: argparse.Namespace, cache_roots: list[str]):
    ids_by_root = _interaction_ids_by_root(cache_roots, require_positive=bool(args.filter_empty_interaction_sidecars)) if bool(args.use_only_interaction_labeled_samples) else None
    if len(cache_roots) == 1:
        ds = CacheGraphDataset(
            cache_roots[0],
            sidecar_names=args.sidecar_names,
            optional_sidecar_names=args.optional_sidecar_names,
            strict_sidecars=bool(args.strict_sidecars),
            ids=(ids_by_root or {}).get(str(Path(cache_roots[0])), None),
        )
    else:
        ds = MultiCacheGraphDataset(
            cache_roots,
            sidecar_names=args.sidecar_names,
            optional_sidecar_names=args.optional_sidecar_names,
            strict_sidecars=bool(args.strict_sidecars),
            ids_by_root=ids_by_root,
        )
    if int(args.overfit) > 0:
        ds = ds.subset_first(int(args.overfit))
    return ds, ids_by_root


def _interaction_label_stats(ids_by_root: Optional[Dict[str, list[str]]]) -> Dict[str, float]:
    if not ids_by_root:
        return {"interaction_id_count": float("nan")}
    return {
        "interaction_id_count": float(sum(len(v) for v in ids_by_root.values())),
        **{f"interaction_ids_root_{i}": float(len(v)) for i, v in enumerate(ids_by_root.values())},
    }


def save_ckpt(path: Path, scorer: torch.nn.Module, opt: torch.optim.Optimizer, args: argparse.Namespace, epoch: int, step: int) -> None:
    model = scorer.module if hasattr(scorer, "module") else scorer
    payload = {
        "schema": "coflowdock_terminal_equivariant_nci_scorer_v1",
        "epoch": int(epoch),
        "global_step": int(step),
        "scorer": model.state_dict(),
        "opt": opt.state_dict(),
        "args": vars(args),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _tensor_available(x: Any, *, ndim_last3: bool = True) -> bool:
    if not torch.is_tensor(x) or x.numel() == 0:
        return False
    if ndim_last3 and (x.ndim < 2 or int(x.shape[-1]) != 3):
        return False
    return bool(torch.isfinite(x.detach().to(torch.float32)).all().item())


def _terminal_geometry_source_stats(batch: Any) -> Dict[str, float]:
    lig_keys = (
        "coflow_v05_target_lig_holo_pos_apo",
        "coflow_ligand_holo_pos_apo",
        "lig_atom_pos_crystal",
    )
    lig_ok = any(_tensor_available(getattr(batch, k, None)) for k in lig_keys)

    res = getattr(batch, "coflow_holo_res_pos", None)
    prot_res = getattr(batch, "prot_res_pos", None)
    res_ok = _tensor_available(res) and torch.is_tensor(prot_res) and int(res.shape[0]) == int(prot_res.shape[0])
    valid_frac = 1.0 if res_ok else 0.0
    valid = getattr(batch, "coflow_holo_res_valid", None)
    if res_ok and torch.is_tensor(valid) and int(valid.numel()) == int(res.shape[0]):
        valid_frac = float(valid.detach().to(torch.float32).mean().item())
        res_ok = bool(valid_frac > 0.0)

    cold_pos = getattr(batch, "coflow_cold_protein_atom_pos_holo_aligned", None)
    cold_res = getattr(batch, "coflow_cold_protein_atom_res_index", None)
    cold_valid = getattr(batch, "coflow_cold_protein_atom_valid", None)
    cold_ok = _tensor_available(cold_pos) and torch.is_tensor(cold_res) and int(cold_res.numel()) == int(cold_pos.shape[0])
    if cold_ok and torch.is_tensor(cold_valid) and int(cold_valid.numel()) == int(cold_pos.shape[0]):
        cold_ok = bool(cold_valid.detach().bool().any().item())

    return {
        "terminal_holo_ligand_available": float(bool(lig_ok)),
        "terminal_holo_residue_available": float(bool(res_ok)),
        "terminal_holo_residue_valid_frac": float(valid_frac),
        "terminal_cold_protein_atom_available": float(bool(cold_ok)),
    }


def _enforce_terminal_geometry_sources(args: argparse.Namespace, stats: Dict[str, float]) -> None:
    missing = []
    if bool(args.require_terminal_holo_ligand) and float(stats.get("terminal_holo_ligand_available", 0.0)) < 0.5:
        missing.append("terminal holo ligand coordinates")
    if bool(args.require_terminal_holo_residue):
        if float(stats.get("terminal_holo_residue_available", 0.0)) < 0.5:
            missing.append("coflow_holo_res_pos")
        elif float(stats.get("terminal_holo_residue_valid_frac", 0.0)) < float(args.min_terminal_holo_res_valid_frac):
            missing.append(f"coflow_holo_res_valid<{float(args.min_terminal_holo_res_valid_frac):.2f}")
    if bool(args.require_terminal_holo_protein_atoms) and float(stats.get("terminal_cold_protein_atom_available", 0.0)) < 0.5:
        missing.append("coflow_cold_protein_atom_pos_holo_aligned")
    if missing:
        raise RuntimeError(
            "Terminal NCI requires terminal/holo geometry because interaction labels are loss-only terminal labels; "
            f"missing or invalid: {', '.join(missing)}. Disable require_terminal_holo_* only for explicit audits."
        )


def _terminal_geometry_missing(args: argparse.Namespace, stats: Dict[str, float]) -> list[str]:
    missing: list[str] = []
    if bool(args.require_terminal_holo_ligand) and float(stats.get("terminal_holo_ligand_available", 0.0)) < 0.5:
        missing.append("terminal holo ligand coordinates")
    if bool(args.require_terminal_holo_residue):
        if float(stats.get("terminal_holo_residue_available", 0.0)) < 0.5:
            missing.append("coflow_holo_res_pos")
        elif float(stats.get("terminal_holo_residue_valid_frac", 0.0)) < float(args.min_terminal_holo_res_valid_frac):
            missing.append(f"coflow_holo_res_valid<{float(args.min_terminal_holo_res_valid_frac):.2f}")
    if bool(args.require_terminal_holo_protein_atoms) and float(stats.get("terminal_cold_protein_atom_available", 0.0)) < 0.5:
        missing.append("coflow_cold_protein_atom_pos_holo_aligned")
    return missing


def _terminal_positive_holo_res_mask(batch: Any) -> tuple[Optional[torch.Tensor], Dict[str, float]]:
    ri = getattr(batch, "inter_pair_res_index", None)
    type_mask = getattr(batch, "inter_pair_type_mask", None)
    holo_valid = getattr(batch, "coflow_holo_res_valid", None)
    if not (torch.is_tensor(ri) and torch.is_tensor(type_mask) and torch.is_tensor(holo_valid)):
        return None, {
            "terminal_positive_holo_res_label_n": 0.0,
            "terminal_positive_holo_res_valid_n": 0.0,
            "terminal_positive_holo_res_invalid_n": 0.0,
            "terminal_positive_holo_res_valid_frac": 0.0,
        }
    ri_cpu = ri.detach().to(device="cpu", dtype=torch.long).view(-1)
    type_mask_cpu = type_mask.detach().to(device="cpu", dtype=torch.float32)
    holo_valid_cpu = holo_valid.detach().to(device="cpu").bool().view(-1)
    if type_mask_cpu.ndim != 2 or int(type_mask_cpu.shape[0]) != int(ri_cpu.numel()):
        return None, {
            "terminal_positive_holo_res_label_n": float(ri_cpu.numel()),
            "terminal_positive_holo_res_valid_n": 0.0,
            "terminal_positive_holo_res_invalid_n": float(ri_cpu.numel()),
            "terminal_positive_holo_res_valid_frac": 0.0,
        }
    active = type_mask_cpu.sum(dim=-1) > 0
    in_bounds = (ri_cpu >= 0) & (ri_cpu < int(holo_valid_cpu.numel()))
    if int(holo_valid_cpu.numel()) > 0:
        res_valid = in_bounds & holo_valid_cpu[ri_cpu.clamp(0, int(holo_valid_cpu.numel()) - 1)]
    else:
        res_valid = torch.zeros_like(active, dtype=torch.bool)
    valid_pair = (~active) | res_valid
    label_n = int(active.sum().item())
    valid_n = int((active & valid_pair).sum().item())
    invalid_n = max(label_n - valid_n, 0)
    stats = {
        "terminal_positive_holo_res_label_n": float(label_n),
        "terminal_positive_holo_res_valid_n": float(valid_n),
        "terminal_positive_holo_res_invalid_n": float(invalid_n),
        "terminal_positive_holo_res_valid_frac": float(valid_n / max(label_n, 1)),
    }
    return valid_pair, stats


def _reset_terminal_nci_scoring_heads(model: torch.nn.Module) -> list[str]:
    reset_names: list[str] = []
    for name in (
        "edge_final_norm",
        "lig_site_norm",
        "res_site_norm",
        "exist_head",
        "type_head",
        "geom_head",
        "ligand_site_type_head",
        "residue_site_type_head",
    ):
        module = getattr(model, name, None)
        if module is None:
            continue
        for child in module.modules():
            reset = getattr(child, "reset_parameters", None)
            if callable(reset):
                reset()
        reset_names.append(name)
    return reset_names


def load_scorer_resume(
    scorer: torch.nn.Module,
    opt: Optional[torch.optim.Optimizer],
    path: str,
    device: torch.device,
    *,
    reset_scoring_heads: bool = False,
) -> tuple[int, int]:
    if not str(path).strip():
        return 0, 0
    ckpt = torch.load(path, map_location=device)
    state = ckpt.get("scorer", ckpt.get("model", None)) if isinstance(ckpt, dict) else None
    if not isinstance(state, dict):
        raise RuntimeError(f"Checkpoint does not contain scorer/model state: {path}")
    target = scorer.module if hasattr(scorer, "module") else scorer
    current = target.state_dict()
    filtered = {k: v for k, v in state.items() if k in current and tuple(current[k].shape) == tuple(v.shape)}
    skipped = sorted([k for k in state.keys() if k not in filtered])
    missing, unexpected = target.load_state_dict(filtered, strict=False)
    if skipped or missing or unexpected:
        print(f"[NCI_RESUME][shape_safe] loaded={len(filtered)} skipped={len(skipped)} missing={len(missing)} unexpected={len(unexpected)}")
    if bool(reset_scoring_heads):
        reset_names = _reset_terminal_nci_scoring_heads(target)
        print(f"[NCI_RESUME][reset_scoring_heads] reset={reset_names}; optimizer_state=skipped")
    elif opt is not None and isinstance(ckpt, dict) and isinstance(ckpt.get("opt"), dict):
        try:
            opt.load_state_dict(ckpt["opt"])
        except Exception as exc:
            print(f"[NCI_RESUME][optimizer_skip] {type(exc).__name__}: {exc}")
    return int(ckpt.get("epoch", -1)) + 1, int(ckpt.get("global_step", 0))


def _grad_norm_for_name(module: torch.nn.Module, patterns: tuple[str, ...]) -> float:
    base = module.module if hasattr(module, "module") else module
    sq = 0.0
    for name, param in base.named_parameters():
        if param.grad is None:
            continue
        if any(pat in name for pat in patterns):
            g = param.grad.detach().to(torch.float32)
            sq += float(torch.sum(g * g).cpu().item())
    return float(math.sqrt(max(sq, 0.0)))


def _assert_finite_grads(module: torch.nn.Module, *, topk: int = 20) -> None:
    """Abort before optimizer.step if any gradient is NaN/Inf."""
    base = module.module if hasattr(module, "module") else module
    bad: list[tuple[str, int, int, int, float, tuple[int, ...]]] = []
    for name, param in base.named_parameters():
        if param.grad is None:
            continue
        grad = param.grad
        finite = torch.isfinite(grad)
        if bool(finite.all()):
            continue
        bad_n = int((~finite).sum().detach().cpu().item())
        nan_n = int(torch.isnan(grad).sum().detach().cpu().item())
        inf_n = int(torch.isinf(grad).sum().detach().cpu().item())
        finite_absmax = (
            float(grad[finite].detach().to(torch.float32).abs().max().cpu().item())
            if bool(finite.any())
            else float("nan")
        )
        bad.append((name, bad_n, nan_n, inf_n, finite_absmax, tuple(int(x) for x in grad.shape)))
    if bad:
        msg = "\n".join(
            f"{name}: bad={bad_n}, nan={nan_n}, inf={inf_n}, "
            f"finite_absmax={amax}, shape={shape}"
            for name, bad_n, nan_n, inf_n, amax, shape in bad[: int(topk)]
        )
        raise RuntimeError(f"[NCI_NONFINITE_GRAD]\n{msg}")


def _assert_finite_params(module: torch.nn.Module, *, topk: int = 20) -> None:
    """Abort immediately if optimizer.step writes NaN/Inf parameters."""
    base = module.module if hasattr(module, "module") else module
    bad: list[tuple[str, int, int, int, float, tuple[int, ...]]] = []
    for name, param in base.named_parameters():
        data = param.data
        finite = torch.isfinite(data)
        if bool(finite.all()):
            continue
        bad_n = int((~finite).sum().detach().cpu().item())
        nan_n = int(torch.isnan(data).sum().detach().cpu().item())
        inf_n = int(torch.isinf(data).sum().detach().cpu().item())
        finite_absmax = (
            float(data[finite].detach().to(torch.float32).abs().max().cpu().item())
            if bool(finite.any())
            else float("nan")
        )
        bad.append((name, bad_n, nan_n, inf_n, finite_absmax, tuple(int(x) for x in data.shape)))
    if bad:
        msg = "\n".join(
            f"{name}: bad={bad_n}, nan={nan_n}, inf={inf_n}, "
            f"finite_absmax={amax}, shape={shape}"
            for name, bad_n, nan_n, inf_n, amax, shape in bad[: int(topk)]
        )
        raise RuntimeError(f"[NCI_NONFINITE_PARAM_AFTER_STEP]\n{msg}")


def train(args: argparse.Namespace) -> None:
    rank, world, local, device = setup_ddp(args)
    random.seed(int(args.seed) + rank)
    torch.manual_seed(int(args.seed) + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed) + rank)
    outdir = Path(args.outdir)
    if is_main(rank):
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "run_config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")
    if world > 1:
        dist.barrier()

    cache_roots = _cache_roots(args)
    ds, ids_by_root = _make_dataset(args, cache_roots)
    label_stats = _interaction_label_stats(ids_by_root)
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=int(args.seed), drop_last=False) if world > 1 else None
    dl = DataLoader(ds, batch_size=int(args.batch_size), shuffle=(sampler is None), sampler=sampler, num_workers=int(args.num_workers), pin_memory=True, collate_fn=collate_packed, drop_last=False)
    steps_per_epoch = int(args.steps_per_epoch) if int(args.steps_per_epoch) > 0 else len(dl)

    static_trunk = build_static_trunk(args, checkpoint_path=str(args.static_ckpt)).to(device)
    static_trunk.eval()
    warm = next(iter(dl))
    with torch.no_grad():
        _ = static_trunk(**_static_kwargs(static_trunk, warm, device, use_esm=bool(args.static_trunk_use_esm)))
    active_static_ckpt = str(args.static_ckpt)
    load_report = load_static_weights(static_trunk, active_static_ckpt)
    static_trunk.eval()
    for p in static_trunk.parameters():
        p.requires_grad_(False)

    scorer_cfg = TerminalEquivariantNCIConfig(
        static_hidden=int(args.static_trunk_hidden),
        static_pair_hidden=int(args.static_trunk_pair_hidden),
        single_dim=int(args.nci_single_dim),
        pair_dim=int(args.nci_pair_dim),
        ffn_dim=int(args.nci_ffn_dim),
        n_layers=int(args.nci_layers),
        dropout=float(args.nci_dropout),
        geom_rbf_n=int(args.nci_geom_rbf_n),
        geom_dmax=float(args.nci_geom_dmax),
        max_pair_edges=int(args.nci_max_pair_edges),
        pair_radius=float(args.nci_pair_radius),
        contact_radius=float(args.nci_contact_radius),
        atom_site_radius=float(args.nci_atom_site_radius),
        static_top_edges=int(args.nci_static_top_edges),
        far_context_edges=int(args.nci_far_context_edges),
        pocket_top_res=int(args.nci_pocket_top_res),
        atom_shell_radius=float(args.nci_atom_shell_radius),
        chem_source_enable=bool(args.nci_chem_source_enable),
        donor_acceptor_radius=float(args.nci_donor_acceptor_radius),
        charge_source_radius=float(args.nci_charge_source_radius),
        aromatic_source_radius=float(args.nci_aromatic_source_radius),
        special_source_radius=float(args.nci_special_source_radius),
        max_donor_acceptor_edges=int(args.nci_max_donor_acceptor_edges),
        max_charge_edges=int(args.nci_max_charge_edges),
        max_aromatic_edges=int(args.nci_max_aromatic_edges),
        max_special_edges=int(args.nci_max_special_edges),
        role_quota_enable=bool(args.nci_role_quota_enable),
        role_quota_core_frac=float(args.nci_role_quota_core_frac),
        role_quota_shell_frac=float(args.nci_role_quota_shell_frac),
        role_quota_static_frac=float(args.nci_role_quota_static_frac),
        role_quota_hardneg_frac=float(args.nci_role_quota_hardneg_frac),
        role_quota_far_frac=float(args.nci_role_quota_far_frac),
        atom_site_topk=int(args.nci_atom_site_topk),
        atom_site_rbf_n=int(args.nci_atom_site_rbf_n),
        atom_site_hidden=int(args.nci_atom_site_hidden),
        atom_site_scalar_dim=int(args.nci_atom_site_scalar_dim),
        atom_site_vector_channels=int(args.nci_atom_site_vector_channels),
        atom_site_prot_feat_dim=int(args.nci_atom_site_prot_feat_dim),
        nci_type_count=int(args.nci_type_count),
        use_ligand_chem=bool(args.use_ligand_chem),
        use_protein_atom_site=bool(args.use_protein_atom_site),
        use_protein_atom_feat=bool(args.use_protein_atom_feat),
        candidate_mode=str(args.nci_candidate_mode),
        max_full_lig_res_edges=int(args.nci_max_full_lig_res_edges),
        full_train_compact_enable=bool(args.nci_full_train_compact_enable),
        max_full_train_edges=int(args.nci_max_full_train_edges),
        max_full_infer_edges=int(args.nci_max_full_infer_edges),
        preserve_all_positive_train=bool(args.nci_preserve_all_positive_train),
        selector_w_geometry=float(args.nci_selector_w_geometry),
        selector_w_static=float(args.nci_selector_w_static),
        selector_w_role=float(args.nci_selector_w_role),
        selector_core_topk=int(args.nci_selector_core_topk),
        selector_near_topk=int(args.nci_selector_near_topk),
        selector_pocket_topk=int(args.nci_selector_pocket_topk),
        selector_static_topk=int(args.nci_selector_static_topk),
        selector_hardneg_topk=int(args.nci_selector_hardneg_topk),
        selector_far_topk=int(args.nci_selector_far_topk),
        full_core_radius=float(args.nci_full_core_radius),
        full_near_radius=float(args.nci_full_near_radius),
        full_pocket_radius=float(args.nci_full_pocket_radius),
        full_static_prior_min_score=float(args.nci_full_static_prior_min_score),
        dense_loss_enable=bool(args.nci_dense_loss_enable),
        exist_core_neg_per_pos=int(args.nci_exist_core_neg_per_pos),
        exist_near_neg_per_pos=int(args.nci_exist_near_neg_per_pos),
        exist_pocket_neg_per_pos=int(args.nci_exist_pocket_neg_per_pos),
        exist_static_neg_per_pos=int(args.nci_exist_static_neg_per_pos),
        exist_ohem_neg_per_pos=int(args.nci_exist_ohem_neg_per_pos),
        exist_far_neg_per_pos=int(args.nci_exist_far_neg_per_pos),
        max_exist_neg_edges=int(args.nci_max_exist_neg_edges),
        type_hard_neg_per_pos=int(args.nci_type_hard_neg_per_pos),
        max_type_neg_edges=int(args.nci_max_type_neg_edges),
        type_neg_weight_dense=float(args.nci_type_neg_weight_dense),
        exist_gamma_pos=float(args.nci_exist_gamma_pos),
        exist_gamma_neg=float(args.nci_exist_gamma_neg),
        type_gamma_pos=float(args.nci_type_gamma_pos),
        type_gamma_neg=float(args.nci_type_gamma_neg),
        type_asl_clip=float(args.nci_type_asl_clip),
        class_balance_enable=bool(args.nci_class_balance_enable),
        class_weight_clip=float(args.nci_class_weight_clip),
        ohem_warmup_steps=int(args.nci_ohem_warmup_steps),
        ohem_model_weight_warmup=float(args.nci_ohem_model_weight_warmup),
        ohem_static_weight_warmup=float(args.nci_ohem_static_weight_warmup),
        ohem_geom_weight_warmup=float(args.nci_ohem_geom_weight_warmup),
        ohem_model_weight=float(args.nci_ohem_model_weight),
        ohem_static_weight=float(args.nci_ohem_static_weight),
        ohem_geom_weight=float(args.nci_ohem_geom_weight),
        dense_rank_hard_neg_per_pos=int(args.nci_dense_rank_hard_neg_per_pos),
        dense_rank_margin=float(args.nci_dense_rank_margin),
        dense_exist_neg_loss_weight=float(args.nci_dense_exist_neg_loss_weight),
        dense_type_neg_loss_weight=float(args.nci_dense_type_neg_loss_weight),
        dense_rank_score_mode=str(args.nci_dense_rank_score_mode),
        dense_rank_allpos_enable=bool(args.nci_dense_rank_allpos_enable),
        pos_score_pull_enable=bool(args.nci_pos_score_pull_enable),
    )
    scorer = TerminalEquivariantNCIInteractionScorer(scorer_cfg).to(device)
    opt = torch.optim.AdamW(scorer.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    start_epoch, global_step = load_scorer_resume(
        scorer,
        opt,
        args.resume,
        device,
        reset_scoring_heads=bool(args.reset_scoring_heads_on_resume),
    )
    zero_logit_failfast_start_step = int(global_step)
    if world > 1:
        scorer = DDP(scorer, device_ids=[local] if torch.cuda.is_available() else None, find_unused_parameters=bool(args.ddp_find_unused_parameters))
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and args.amp_dtype == "fp16" and torch.cuda.is_available()))
    autocast_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16

    if is_main(rank):
        n_train = count_trainable_parameters(scorer.module if hasattr(scorer, "module") else scorer)
        print(f"[TERMINAL_NCI] scorer_trainable_params={n_train:,} ({n_train/1e6:.3f}M)", flush=True)
        print(f"[TERMINAL_NCI] static_load_report={load_report}", flush=True)
        print(f"[TERMINAL_NCI] n_samples={len(ds)} steps_per_epoch={steps_per_epoch} world={world}", flush=True)
        print(f"[TERMINAL_NCI] label_stats={label_stats}", flush=True)
        with (outdir / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "event": "run_start",
                "params": n_train,
                "static_load_report": load_report,
                "static_ckpt": active_static_ckpt,
                "static_ckpt_refresh_dir": str(args.static_ckpt_refresh_dir),
                "static_ckpt_refresh_every_epochs": int(args.static_ckpt_refresh_every_epochs),
                "n_samples": len(ds),
                "ids_by_root_counts": {k: len(v) for k, v in (ids_by_root or {}).items()},
                "label_stats": label_stats,
                "scorer_config": asdict(scorer_cfg),
                "trust_cold_prot_atom_feature_order": int(args.trust_cold_prot_atom_feature_order),
            }, ensure_ascii=False) + "\n")

    opt.zero_grad(set_to_none=True)
    for epoch in range(start_epoch, int(args.epochs)):
        refresh_every = int(getattr(args, "static_ckpt_refresh_every_epochs", 0))
        refresh_dir = str(getattr(args, "static_ckpt_refresh_dir", "")).strip()
        if refresh_every > 0 and refresh_dir and int(epoch) > int(start_epoch) and ((int(epoch) - int(start_epoch)) % refresh_every == 0):
            if world > 1:
                dist.barrier()
            latest = _latest_static_checkpoint(refresh_dir)
            if latest and latest != active_static_ckpt:
                refresh_report = load_static_weights(static_trunk, latest)
                static_trunk.eval()
                for p in static_trunk.parameters():
                    p.requires_grad_(False)
                active_static_ckpt = latest
                if is_main(rank):
                    print(f"[TERMINAL_NCI][static_refresh] epoch={epoch} ckpt={latest} report={refresh_report}", flush=True)
                    with (outdir / "metrics.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"event": "static_refresh", "epoch": int(epoch), "global_step": int(global_step), "static_ckpt": latest, "static_load_report": refresh_report}, ensure_ascii=False) + "\n")
            if world > 1:
                dist.barrier()
        if sampler is not None:
            sampler.set_epoch(epoch)
        scorer.train()
        sums: Dict[str, float] = {}
        sum_counts: Dict[str, float] = {}
        t0 = time.time()
        n_label_seen = 0.0
        accum_pending = 0
        for step_i, batch in enumerate(dl):
            if step_i >= steps_per_epoch:
                break
            geometry_source_stats = _terminal_geometry_source_stats(batch)
            missing_geometry = _terminal_geometry_missing(args, geometry_source_stats)
            if missing_geometry:
                if bool(args.skip_bad_terminal_geometry) and int(world) == 1:
                    skip_stats = dict(geometry_source_stats)
                    skip_stats["terminal_bad_geometry_skip_n"] = 1.0
                    for k, v in skip_stats.items():
                        if isinstance(v, (int, float)) and math.isfinite(float(v)):
                            sums[k] = sums.get(k, 0.0) + float(v)
                            sum_counts[k] = sum_counts.get(k, 0.0) + 1.0
                    if is_main(rank):
                        row = {
                            "event": "bad_geometry_skip",
                            "epoch": int(epoch),
                            "epoch_step": int(step_i + 1),
                            "global_step": int(global_step),
                            "reason": ",".join(missing_geometry),
                        }
                        row.update(skip_stats)
                        with (outdir / "metrics.jsonl").open("a", encoding="utf-8") as f:
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        print(
                            "[TERMINAL_NCI][skip] "
                            f"epoch={epoch} step={step_i + 1} reason={','.join(missing_geometry)} "
                            f"holo_res_valid={float(geometry_source_stats.get('terminal_holo_residue_valid_frac', 0.0)):.3f}",
                            flush=True,
                        )
                    continue
                _enforce_terminal_geometry_sources(args, geometry_source_stats)
            pair_valid_mask, positive_res_stats = _terminal_positive_holo_res_mask(batch)
            invalid_positive_n = float(positive_res_stats.get("terminal_positive_holo_res_invalid_n", 0.0))
            if bool(args.require_terminal_positive_holo_res_valid) and invalid_positive_n > 0.0 and not bool(args.mask_invalid_terminal_positive_pairs):
                raise RuntimeError(
                    "Terminal NCI positive PLIP labels include residues without valid holo residue coordinates. "
                    "Enable --mask_invalid_terminal_positive_pairs 1 or repair/drop those samples before training."
                )
            if bool(args.mask_invalid_terminal_positive_pairs) and torch.is_tensor(pair_valid_mask):
                setattr(batch, "terminal_nci_pair_valid_mask", pair_valid_mask)
            else:
                setattr(batch, "terminal_nci_pair_valid_mask", None)
            with torch.no_grad():
                static_prior = static_trunk(**_static_kwargs(static_trunk, batch, device, use_esm=bool(args.static_trunk_use_esm)))
            lig_pos = _candidate_lig_pos(batch, device)
            res_pos = _candidate_res_pos(batch, device)
            prot_atom_kwargs = _candidate_prot_atom_inputs(batch, device, trust_cold_feature_order=bool(args.trust_cold_prot_atom_feature_order))
            prot_atom_input_stats = prot_atom_kwargs.pop("_aux_stats", {})
            atom_batch = batch.atom_batch.to(device=device, dtype=torch.long, non_blocking=True)
            res_batch = batch.res_batch.to(device=device, dtype=torch.long, non_blocking=True)
            amp_enabled = bool(args.amp and torch.cuda.is_available())
            with torch.amp.autocast(device_type=device.type, dtype=autocast_dtype, enabled=amp_enabled):
                out = scorer(
                    static_prior=static_prior,
                    candidate_lig_pos=lig_pos,
                    candidate_res_pos=res_pos,
                    atom_batch=atom_batch,
                    res_batch=res_batch,
                    **prot_atom_kwargs,
                    lig_partial_charge=_optional_batch_tensor(batch, "sidecar_lig_partial_charge", device, dtype=torch.float32),
                    lig_is_hbond_donor=_optional_batch_tensor(batch, "sidecar_lig_is_hbond_donor", device),
                    lig_is_hbond_acceptor=_optional_batch_tensor(batch, "sidecar_lig_is_hbond_acceptor", device),
                    lig_is_aromatic=_optional_batch_tensor(batch, "sidecar_lig_is_aromatic", device),
                    lig_is_hydrophobe=_optional_batch_tensor(batch, "sidecar_lig_is_hydrophobe", device),
                    label_lig_atom_index=_optional_batch_tensor(batch, "inter_pair_lig_atom_index", device, dtype=torch.long),
                    label_res_index=_optional_batch_tensor(batch, "inter_pair_res_index", device, dtype=torch.long),
                    label_type_mask=_optional_batch_tensor(batch, "inter_pair_type_mask", device, dtype=torch.float32),
                    label_pair_valid_mask=_optional_batch_tensor(batch, "terminal_nci_pair_valid_mask", device),
                    return_aux=True,
                )
                loss, stats = terminal_nci_interaction_loss(
                    out,
                    batch,
                    w_exist=float(args.w_nci_exist),
                    w_type=float(args.w_nci_type),
                    w_geom=float(args.w_nci_geom),
                    w_rank=float(args.w_nci_rank),
                    w_lig_site=float(args.w_nci_lig_site),
                    w_res_site=float(args.w_nci_res_site),
                    geom_huber_beta=float(args.nci_geom_huber_beta),
                    neg_far_weight=float(args.nci_neg_far_weight),
                    neg_shell_weight=float(args.nci_neg_shell_weight),
                    neg_static_weight=float(args.nci_neg_static_weight),
                    neg_core_weight=float(args.nci_neg_core_weight),
                    type_negative_weight=float(args.nci_type_negative_weight),
                    type_hardneg_negative_weight=float(args.nci_type_hardneg_negative_weight),
                    rank_margin=float(args.nci_rank_margin),
                    min_pair_candidate_recall_for_loss=float(args.nci_min_pair_candidate_recall_for_loss),
                    min_type_candidate_recall_for_loss=float(args.nci_min_type_candidate_recall_for_loss),
                    low_coverage_loss_scale=float(args.nci_low_coverage_loss_scale),
                    candidate_mode=str(args.nci_candidate_mode),
                    dense_loss_enable=bool(args.nci_dense_loss_enable),
                    exist_core_neg_per_pos=int(args.nci_exist_core_neg_per_pos),
                    exist_near_neg_per_pos=int(args.nci_exist_near_neg_per_pos),
                    exist_pocket_neg_per_pos=int(args.nci_exist_pocket_neg_per_pos),
                    exist_static_neg_per_pos=int(args.nci_exist_static_neg_per_pos),
                    exist_ohem_neg_per_pos=int(args.nci_exist_ohem_neg_per_pos),
                    exist_far_neg_per_pos=int(args.nci_exist_far_neg_per_pos),
                    max_exist_neg_edges=int(args.nci_max_exist_neg_edges),
                    type_hard_neg_per_pos=int(args.nci_type_hard_neg_per_pos),
                    max_type_neg_edges=int(args.nci_max_type_neg_edges),
                    type_neg_weight_dense=float(args.nci_type_neg_weight_dense),
                    exist_gamma_pos=float(args.nci_exist_gamma_pos),
                    exist_gamma_neg=float(args.nci_exist_gamma_neg),
                    type_gamma_pos=float(args.nci_type_gamma_pos),
                    type_gamma_neg=float(args.nci_type_gamma_neg),
                    type_asl_clip=float(args.nci_type_asl_clip),
                    class_balance_enable=bool(args.nci_class_balance_enable),
                    class_weight_clip=float(args.nci_class_weight_clip),
                    ohem_warmup_steps=int(args.nci_ohem_warmup_steps),
                    ohem_model_weight_warmup=float(args.nci_ohem_model_weight_warmup),
                    ohem_static_weight_warmup=float(args.nci_ohem_static_weight_warmup),
                    ohem_geom_weight_warmup=float(args.nci_ohem_geom_weight_warmup),
                    ohem_model_weight=float(args.nci_ohem_model_weight),
                    ohem_static_weight=float(args.nci_ohem_static_weight),
                    ohem_geom_weight=float(args.nci_ohem_geom_weight),
                    dense_rank_hard_neg_per_pos=int(args.nci_dense_rank_hard_neg_per_pos),
                    dense_rank_margin=float(args.nci_dense_rank_margin),
                    dense_exist_neg_loss_weight=float(args.nci_dense_exist_neg_loss_weight),
                    dense_type_neg_loss_weight=float(args.nci_dense_type_neg_loss_weight),
                    dense_rank_score_mode=str(args.nci_dense_rank_score_mode),
                    dense_rank_allpos_enable=bool(args.nci_dense_rank_allpos_enable),
                    w_pos_score=float(args.w_nci_pos_score),
                    pos_score_pull_enable=bool(args.nci_pos_score_pull_enable),
                    global_step=int(global_step),
                )
                aux = out.get("aux", {}) if isinstance(out, dict) else {}
                if isinstance(aux, dict):
                    for aux_key in NCI_MONITOR_KEYS:
                        aux_val = aux.get(aux_key, None)
                        if torch.is_tensor(aux_val) and int(aux_val.numel()) > 0:
                            stats[aux_key] = float(aux_val.detach().to(torch.float32).mean().cpu().item())
                if isinstance(prot_atom_input_stats, dict):
                    for k, v in prot_atom_input_stats.items():
                        if isinstance(v, (int, float)) and math.isfinite(float(v)):
                            stats[k] = float(v)
                stats.update(geometry_source_stats)
                stats.update(positive_res_stats)
                stats["loss_total"] = float(loss.detach().to(torch.float32).cpu().item())
                if not math.isfinite(float(stats["loss_total"])):
                    bad = {
                        k: stats.get(k)
                        for k in (
                            "loss_total",
                            "loss_exist",
                            "loss_type",
                            "loss_geom",
                            "loss_rank",
                            "loss_lig_site",
                            "loss_res_site",
                            "loss_is_finite",
                            "logits_exist_finite",
                            "logits_type_finite",
                            "geom_pred_finite",
                            "lig_site_logits_finite",
                            "res_site_logits_finite",
                            "raw_exist_finite",
                            "raw_type_finite",
                            "raw_geom_pred_finite",
                            "raw_lig_site_finite",
                            "raw_res_site_finite",
                            "edge_final_finite",
                            "raw_edge_final_finite",
                            "raw_exist_absmax",
                            "raw_type_absmax",
                            "raw_geom_pred_absmax",
                            "edge_final_absmax",
                            "raw_edge_final_absmax",
                            "edge_final_head_absmax",
                            "label_pair_n",
                            "candidate_edge_n",
                            "candidate_positive_edge_n",
                            "positive_pair_candidate_recall",
                        )
                    }
                    raise RuntimeError(f"Terminal NCI produced non-finite loss; debug stats: {bad}")
                loss = loss / max(1, int(args.grad_accum_steps))
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            # Lightweight gradient diagnostics.  Always populate them so every
            # logged row can distinguish detached/dead heads from low loss.
            stats["grad_norm_exist_head"] = _grad_norm_for_name(scorer, ("exist_head",))
            stats["grad_norm_type_head"] = _grad_norm_for_name(scorer, ("type_head",))
            stats["grad_norm_pair_blocks"] = _grad_norm_for_name(scorer, ("blocks", "pair_update", "pair_gate"))
            stats["grad_norm_geom_head"] = _grad_norm_for_name(scorer, ("geom_head",))
            if bool(args.nci_zero_logit_failfast_enable) and int(global_step) >= int(zero_logit_failfast_start_step) + int(args.nci_zero_logit_failfast_steps):
                score_pos = float(stats.get("score_pos_mean", 0.0))
                score_neg = float(stats.get("score_neg_mean", 0.0))
                rank_gap = float(stats.get("dense_logit_rank_gap", 0.0))
                exist_pos_std = float(stats.get("exist_logit_pos_std", 0.0))
                exist_neg_std = float(stats.get("exist_logit_neg_std", 0.0))
                label_pair_n = float(stats.get("label_pair_n", 0.0))
                grad_exist = float(stats.get("grad_norm_exist_head", 0.0))
                grad_type = float(stats.get("grad_norm_type_head", 0.0))
                stuck = (
                    label_pair_n > 0.0
                    and abs(score_pos - 0.25) < 1.0e-7
                    and abs(score_neg - 0.25) < 1.0e-7
                    and abs(rank_gap) < 1.0e-8
                    and exist_pos_std < 1.0e-8
                    and exist_neg_std < 1.0e-8
                )
                if stuck:
                    raise RuntimeError(
                        "[NCI_ZERO_LOGIT_STALL] scoring logits stayed at the 0-logit baseline "
                        f"after {int(args.nci_zero_logit_failfast_steps)} steps "
                        f"(score_pos={score_pos:.8f}, score_neg={score_neg:.8f}, "
                        f"rank_gap={rank_gap:.8g}, exist_pos_std={exist_pos_std:.8g}, "
                        f"exist_neg_std={exist_neg_std:.8g}, grad_exist={grad_exist:.8g}, "
                        f"grad_type={grad_type:.8g}). Check raw logits, grad flow, optimizer updates, "
                        "and head initialization."
                    )
            accum_pending += 1
            if (step_i + 1) % max(1, int(args.grad_accum_steps)) == 0:
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                _assert_finite_grads(scorer)
                torch.nn.utils.clip_grad_norm_(
                    scorer.parameters(),
                    float(args.grad_clip),
                    error_if_nonfinite=True,
                )
                if scaler.is_enabled():
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                _assert_finite_params(scorer)
                opt.zero_grad(set_to_none=True)
                accum_pending = 0
            global_step += 1
            n_label_seen += float(stats.get("label_pair_n", 0.0))
            for k, v in stats.items():
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    sums[k] = sums.get(k, 0.0) + float(v)
                    sum_counts[k] = sum_counts.get(k, 0.0) + 1.0
            should_log_step = int(args.log_every_steps) > 0 and global_step % int(args.log_every_steps) == 0
            if should_log_step:
                step_stats = _distributed_mean_stats(stats, NCI_MONITOR_KEYS, device, world)
                if is_main(rank):
                    row = {"event": "step", "epoch": int(epoch), "epoch_step": int(step_i + 1), "global_step": int(global_step), "world": int(world)}
                    row.update(step_stats)
                    with (outdir / "metrics.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    print(
                        f"[TERMINAL_NCI][step] epoch={epoch} step={global_step} "
                        f"loss={float(step_stats.get('loss_total', 0.0)):.4f} "
                        f"exist={float(step_stats.get('loss_exist', 0.0)):.4f} "
                        f"type={float(step_stats.get('loss_type', 0.0)):.4f} "
                        f"cov_pair={float(step_stats.get('positive_pair_candidate_recall', 0.0)):.3f} "
                        f"cov_res={float(step_stats.get('positive_res_candidate_recall', 0.0)):.3f} "
                        f"cov_type={float(step_stats.get('positive_type_candidate_recall', 0.0)):.3f} "
                        f"edges={float(step_stats.get('candidate_edge_n', 0.0)):.0f} "
                        f"gap={float(step_stats.get('dense_rank_gap', 0.0)):.4f} "
                        f"lgap={float(step_stats.get('dense_logit_rank_gap', 0.0)):.4f} "
                        f"pos={float(step_stats.get('score_pos_mean', 0.0)):.3f} "
                        f"neg={float(step_stats.get('score_neg_mean', 0.0)):.3f} "
                        f"atom_ctx={float(step_stats.get('atom_context_valid_frac', 0.0)):.3f} "
                        f"prot_feat={float(step_stats.get('protein_atom_feat_used', 0.0)):.1f}",
                        flush=True,
                    )
            if is_main(rank) and int(args.save_every_steps) > 0 and global_step % int(args.save_every_steps) == 0:
                save_ckpt(outdir / f"ckpt_step{global_step}.pt", scorer, opt, args, epoch, global_step)
            if is_main(rank) and int(args.save_latest_every_steps) > 0 and global_step % int(args.save_latest_every_steps) == 0:
                save_ckpt(outdir / "ckpt_latest.pt", scorer, opt, args, epoch, global_step)
        if accum_pending > 0:
            if scaler.is_enabled():
                scaler.unscale_(opt)
            _assert_finite_grads(scorer)
            torch.nn.utils.clip_grad_norm_(
                scorer.parameters(),
                float(args.grad_clip),
                error_if_nonfinite=True,
            )
            if scaler.is_enabled():
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            _assert_finite_params(scorer)
            opt.zero_grad(set_to_none=True)
            sums["epoch_end_grad_flush_steps"] = sums.get("epoch_end_grad_flush_steps", 0.0) + float(accum_pending)
            sum_counts["epoch_end_grad_flush_steps"] = sum_counts.get("epoch_end_grad_flush_steps", 0.0) + 1.0
        epoch_stats = _distributed_mean_stats(sums, NCI_MONITOR_KEYS, device, world, counts=sum_counts)
        epoch_label_sum = _distributed_sum(float(n_label_seen), device, world)
        if is_main(rank):
            row = dict(epoch_stats)
            row.update({"event": "epoch", "epoch": int(epoch), "global_step": int(global_step), "label_pair_sum": float(epoch_label_sum), "seconds": time.time() - t0, "world": int(world)})
            print(f"[TERMINAL_NCI][epoch] {json.dumps(row, ensure_ascii=False)}", flush=True)
            with (outdir / "metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            save_ckpt(outdir / f"ckpt_epoch{epoch}.pt", scorer, opt, args, epoch, global_step)
            save_ckpt(outdir / "ckpt_latest.pt", scorer, opt, args, epoch, global_step)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def main() -> None:
    argv = _expand_config_argv(sys.argv[1:])
    args = build_argparser().parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()
