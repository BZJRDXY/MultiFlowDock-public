#!/usr/bin/env python3
from __future__ import annotations

"""Synthetic CPU contracts for Anchor-free Static Trunk V6 training."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from multiflowdock.models.static_apo_ligand_prior_trunk import StaticApoLigandPriorTrunk
from multiflowdock.models.static_trunk_scoring import (
    gaussian_distance_proximity_kernel,
    pair_proximity_from_distogram,
    selector_score_for_topk,
)
from multiflowdock.models.static_trunk_types import StaticApoLigandPriorOutput
import multiflowdock.train.static_trunk_losses as static_losses
from static_trunk_v5_audit_utils import pooled_static_summary
from multiflowdock.train.trainer_se3torsion_fm import (
    TrainConfig,
    _checkpoint_cfg_payload,
)


def check_sparse_overlay_and_gradient() -> None:
    base = torch.arange(12, dtype=torch.float32).reshape(4, 3).requires_grad_()
    selected = torch.tensor([[100.0, 101.0, 102.0]], requires_grad=True)
    merged = StaticApoLigandPriorTrunk._merge_selected_pair_values(
        base,
        torch.tensor([0, 0, 1, 1]),
        torch.tensor([0, 1, 0, 1]),
        selected,
        torch.tensor([1]),
        torch.tensor([0]),
        2,
    )
    assert torch.equal(merged[2], selected[0])
    merged.sum().backward()
    assert selected.grad is not None and torch.all(selected.grad == 1)
    assert base.grad is not None and torch.all(base.grad[2] == 0)
    assert torch.all(base.grad[[0, 1, 3]] == 1)


def check_residue_pool_and_global_fallback() -> None:
    trunk = object.__new__(StaticApoLigandPriorTrunk)
    torch.nn.Module.__init__(trunk)
    trunk.pocket_pooling = "topk_mean"
    trunk.pocket_pool_topm = 2
    proximity = torch.tensor([0.9, 0.7, 0.2], requires_grad=True)
    route = torch.tensor([-1.0, 0.5, 2.0], requires_grad=True)
    local_logits, final_logits, broad = trunk._pool_pair_proximity_to_residues(
        proximity, torch.tensor([0, 0, 1]), route
    )
    assert torch.equal(broad, torch.tensor([True, True, False]))
    assert torch.allclose(torch.sigmoid(local_logits[0]), torch.tensor(0.8), atol=1e-6)
    assert torch.allclose(local_logits[2], torch.tensor(0.0))
    assert torch.allclose(final_logits[2], route[2])
    final_logits.sum().backward()
    assert proximity.grad is not None and float(proximity.grad.abs().sum()) > 0.0
    assert route.grad is not None and float(route.grad[2]) == 1.0
    assert float(route.grad[:2].abs().sum()) == 0.0


def check_selector_score_is_forward_score() -> None:
    centers = torch.tensor([2.0, 6.0, 10.0, 14.0])
    logits = torch.tensor(
        [[1.0, -0.5, 0.25, -1.0], [-0.2, 0.5, 1.5, -0.7]],
        requires_grad=True,
    )
    trunk = object.__new__(StaticApoLigandPriorTrunk)
    torch.nn.Module.__init__(trunk)
    trunk.register_buffer(
        "global_route_kernel",
        gaussian_distance_proximity_kernel(centers, sigma=8.0),
    )
    forward_score = trunk._pair_proximity(logits)
    training_score = pair_proximity_from_distogram(
        logits,
        kernel=gaussian_distance_proximity_kernel(centers, sigma=8.0),
    )
    assert torch.equal(forward_score, training_score)
    assert torch.equal(
        selector_score_for_topk(forward_score, dtype=torch.bfloat16),
        selector_score_for_topk(training_score, dtype=torch.bfloat16),
    )


def check_sparse_selection_provenance_contract() -> None:
    """Provenance must describe, never alter, final Sparse edge selection."""

    trunk = object.__new__(StaticApoLigandPriorTrunk)
    torch.nn.Module.__init__(trunk)
    trunk.max_refined_edges = 5
    trunk.global_route_residue_quota = 0.40
    pair_score = torch.tensor(
        [
            [0.90, 0.80, 0.10, 0.20],
            [0.70, 0.60, 0.95, 0.30],
        ]
    )
    route = torch.tensor([0.10, 0.20, 0.95, 0.30])
    lig_ids = torch.tensor([3, 7])
    res_ids = torch.tensor([2, 5, 11, 13])
    plain_lig, plain_res = trunk._select_static_edges(
        pair_score, route, lig_ids, res_ids, return_diagnostics=False
    )
    lig, res, atomwise, route_quota, diag = trunk._select_static_edges(
        pair_score, route, lig_ids, res_ids, return_diagnostics=True
    )
    assert torch.equal(lig, plain_lig)
    assert torch.equal(res, plain_res)
    assert atomwise.dtype == torch.bool and route_quota.dtype == torch.bool
    assert atomwise.numel() == route_quota.numel() == lig.numel()
    assert bool((atomwise | route_quota).all())
    categories = (
        (atomwise & ~route_quota).to(torch.int64)
        + (route_quota & ~atomwise).to(torch.int64)
        + (atomwise & route_quota).to(torch.int64)
    )
    assert bool((categories == 1).all())
    assert int(diag["post_cap_pair_n"]) == int(lig.numel())


def check_epoch_pooled_raw_reduction_contract() -> None:
    """Pooled epoch rates must not average unequal per-step ratios."""

    summary = pooled_static_summary(
        [
            {
                "static_sparse_union_res_hit_n": 10.0,
                "static_sparse_union_res_gt_n": 10.0,
                "static_sparse_true_far_pair_n": 1.0,
                "static_sparse_true_far_pair_den_n": 10.0,
            },
            {
                "static_sparse_union_res_hit_n": 800.0,
                "static_sparse_union_res_gt_n": 1000.0,
                "static_sparse_true_far_pair_n": 250.0,
                "static_sparse_true_far_pair_den_n": 1000.0,
            },
        ]
    )
    # (10 + 800) / (10 + 1000), not mean(1.0, 0.8).
    assert abs(summary["static_sparse_union_res_recall_micro"] - (810.0 / 1010.0)) < 1e-12
    assert abs(summary["static_sparse_true_far_pair_frac_micro"] - (251.0 / 1010.0)) < 1e-12


def check_selector_reliable_negative_contract() -> None:
    static, _ = _synthetic_output()
    labels = static_losses.StaticHeavyPocketLabels(
        residue_dmin=torch.tensor([2.0, 3.0, 12.0, 12.0]),
        mapped_mask=torch.tensor([True, True, False, True]),
        positive_mask=torch.tensor([True, True, False, False]),
        core_mask=torch.tensor([True, True, False, False]),
        shell_mask=torch.zeros(4, dtype=torch.bool),
        far_mask=torch.tensor([False, False, False, True]),
        evaluable_complex=torch.tensor([True]),
        stats={},
    )
    # Residue 1 is C-alpha-far but heavy-atom-near and therefore must not be
    # mined as a negative. Residue 2 is C-alpha-far but heavy-unmapped and has
    # the highest score; it must also be ignored. Residue 3 is far by both
    # definitions and is the only valid negative.
    logits = torch.tensor(
        [
            [3.0, 0.0, -1.0, -2.0],
            [0.0, 0.0, 0.0, 0.0],
            [8.0, -2.0, -3.0, -4.0],
            [-1.0, 0.0, 1.0, 2.0],
        ],
        requires_grad=True,
    )
    cfg = SimpleNamespace(
        static_global_route_sigma=8.0,
        static_pf_selector_rank_positive_cutoff=6.0,
        static_pf_selector_rank_far_cutoff=10.0,
        static_pf_selector_rank_hard_positive_k=4,
        static_pf_selector_rank_hard_negative_k=8,
    )
    loss, numerator, denominator, stats = static_losses._static_pf_atom_selector_rank_loss(
        static=static,
        labels=labels,
        pf_logits=logits,
        pf_li=torch.tensor([0, 0, 0, 0]),
        pf_ri=torch.tensor([0, 1, 2, 3]),
        pf_pb=torch.zeros(4, dtype=torch.long),
        pf_distance=torch.tensor([2.0, 12.0, 12.0, 12.0]),
        complex_weights=torch.ones(1),
        cfg=cfg,
    )
    assert torch.isfinite(loss) and float(denominator) == 1.0
    assert float(numerator.detach()) > 0.0
    assert stats["static_pf_selector_rank_positive_pair_n"] == 1.0
    assert stats["static_pf_selector_rank_negative_pair_n"] == 1.0
    loss.backward()
    assert logits.grad is not None and float(logits.grad.abs().sum()) > 0.0
    assert float(logits.grad[2].abs().sum()) == 0.0


def check_config_overlay_loader_contract() -> None:
    entry = PROJECT_ROOT / "scripts/train_se3torsion_fm.py"
    spec = importlib.util.spec_from_file_location("mfd_train_entry_contract", entry)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load train_se3torsion_fm.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    # The production entry intentionally imports TrainConfig lazily in main().
    # Bind the same class explicitly for this parser-only contract test.
    module.TrainConfig = TrainConfig

    parser = module.build_argparser()
    base = PROJECT_ROOT / "configs/train_coflowdock_static_trunk_anchorfree_pocket_v6.yaml"
    selector = PROJECT_ROOT / "configs/train_coflowdock_static_trunk_v6b_pf_selector_rank_v1.yaml"
    selector_v2 = (
        PROJECT_ROOT
        / "configs/train_coflowdock_static_trunk_v6b_pf_selector_rank_v2_globalddp.yaml"
    )
    argv, _, _ = module._expand_config_argv(
        parser,
        [
            "--config", str(base),
            "--config", str(selector),
            "--cache_root", "unused",
            "--outdir", "unused",
        ],
    )
    cfg = TrainConfig(**module._build_cfg_kwargs(parser.parse_args(argv)))
    assert cfg.static_training_objective_id == "v6b_distance_heavyaux_pf_atom_selector_rank_v1"
    assert cfg.static_pf_selector_diagnostics is True
    assert cfg.w_static_pf_selector_rank == 0.01
    assert cfg.static_pf_selector_rank_positive_cutoff == 6.0
    assert cfg.static_pf_selector_rank_far_cutoff == 10.0
    assert cfg.static_pf_selector_rank_hard_positive_k == 4
    assert cfg.static_pf_selector_rank_hard_negative_k == 8
    assert cfg.static_pf_selector_rank_ramp_updates == 1000
    assert cfg.static_pf_selector_rank_start_update == -1
    assert cfg.resume_require_optimizer_state is True
    assert cfg.save_every_steps == 0
    assert cfg.save_every_optimizer_steps == 2000
    checkpoint_cfg = _checkpoint_cfg_payload(cfg)
    assert checkpoint_cfg["static_trunk_only"] is True

    v2_argv, _, _ = module._expand_config_argv(
        parser,
        [
            "--config", str(base),
            "--config", str(selector),
            "--config", str(selector_v2),
            "--cache_root", "unused",
            "--outdir", "unused",
        ],
    )
    v2_cfg = TrainConfig(**module._build_cfg_kwargs(parser.parse_args(v2_argv)))
    assert (
        v2_cfg.static_training_objective_id
        == "v6b_distance_heavyaux_pf_atom_selector_rank_v2_global_ddp"
    )
    # The V2 overlay fixes DDP normalization only.  It must not silently
    # change any target, selector, cap, or scalar objective setting.
    for name in (
        "w_static_distance",
        "w_static_pocket_retrieval",
        "w_static_pocket_local_rank",
        "w_static_pocket_calibration",
        "w_static_pf_selector_rank",
        "static_pf_selector_rank_positive_cutoff",
        "static_pf_selector_rank_far_cutoff",
        "static_pf_selector_rank_hard_positive_k",
        "static_pf_selector_rank_hard_negative_k",
        "static_pf_selector_rank_ramp_updates",
        "static_trunk_max_refined_edges",
        "static_global_route_residue_quota",
    ):
        assert getattr(v2_cfg, name) == getattr(cfg, name), name

    control = PROJECT_ROOT / "configs/train_coflowdock_static_trunk_v6b_pf_selector_rank_ablation_a.yaml"
    control_argv, _, _ = module._expand_config_argv(
        parser,
        [
            "--config", str(base),
            "--config", str(selector),
            "--config", str(control),
            "--cache_root", "unused",
            "--outdir", "unused",
        ],
    )
    control_cfg = TrainConfig(
        **module._build_cfg_kwargs(parser.parse_args(control_argv))
    )
    assert control_cfg.static_pf_selector_diagnostics is True
    assert control_cfg.w_static_pf_selector_rank == 0.0


def _synthetic_output() -> tuple[StaticApoLigandPriorOutput, dict[str, torch.Tensor]]:
    centers = torch.tensor([2.0, 6.0, 10.0, 14.0])
    pair_lig = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    pair_res = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    pair_batch = torch.zeros(8, dtype=torch.long)
    global_logits = torch.randn(8, 4, requires_grad=True)
    pairformer_logits = torch.randn(8, 4, requires_grad=True)
    sparse_logits = torch.randn(2, 4, requires_grad=True)
    route = torch.tensor([0.2, -0.2, 0.3, 0.8], requires_grad=True)
    pocket = torch.tensor([0.1, -0.1, 0.4, 0.9], requires_grad=True)
    zero_pair = torch.zeros(2, 4)
    output = StaticApoLigandPriorOutput(
        s_lig=torch.zeros(2, 4, requires_grad=True),
        s_res=torch.zeros(4, 4),
        z_lr=torch.zeros(2, 4),
        edge_lig_index=torch.tensor([0, 1]),
        edge_res_index=torch.tensor([0, 3]),
        edge_batch=torch.zeros(2, dtype=torch.long),
        route_logits_res=route,
        local_pocket_logits_res=pocket,
        final_pocket_logits_res=pocket,
        pocket_logits_res=pocket,
        broad_res_mask=torch.ones(4, dtype=torch.bool),
        contact_logits=torch.zeros(2),
        distance_logits=zero_pair,
        nci_logits=zero_pair,
        uncertainty_logits=torch.zeros(2),
        torsion_context=torch.zeros(0, 4),
        chi_context=torch.zeros(4, 4),
        res_context=torch.zeros(4, 4),
        torsion_relevance_logits=torch.zeros(0),
        chi_relevance_logits=torch.zeros(4),
        resframe_relevance_logits=torch.zeros(4),
        broad_lig_query=torch.zeros(2, 4),
        broad_res_key=torch.zeros(4, 4),
        global_distance_logits=global_logits,
        global_edge_lig_index=pair_lig,
        global_edge_res_index=pair_res,
        global_edge_batch=pair_batch,
        global_distance_bin_centers=centers,
        selected_global_distance_logits=sparse_logits,
        pairformer_distance_logits=pairformer_logits,
        pairformer_edge_lig_index=pair_lig,
        pairformer_edge_res_index=pair_res,
        pairformer_edge_batch=pair_batch,
        final_broad_distance_logits=pairformer_logits,
        final_broad_edge_lig_index=pair_lig,
        final_broad_edge_res_index=pair_res,
        final_broad_edge_batch=pair_batch,
        selected_pair_atomwise_mask=torch.tensor([True, True]),
        selected_pair_route_quota_mask=torch.tensor([False, True]),
        pairformer_stats={},
        global_distogram_stats={
            "pocket_pool_topm": 4,
            "route_sigma": 8.0,
            "route_kernel": gaussian_distance_proximity_kernel(centers, sigma=8.0),
        },
        recycle_stats={},
    )
    return output, {
        "global": global_logits,
        "pairformer": pairformer_logits,
        "sparse": sparse_logits,
        "route": route,
        "pocket": pocket,
    }


def check_anchorfree_losses_and_gradients() -> None:
    endpoint = SimpleNamespace(
        valid=True,
        mapping_mode="synthetic",
        ligand_pos=torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        residue_pos=torch.tensor(
            [[2.0, 0.0, 0.0], [5.0, 0.0, 0.0], [8.0, 0.0, 0.0], [12.0, 0.0, 0.0]]
        ),
        atom_batch=torch.zeros(2, dtype=torch.long),
        res_batch=torch.zeros(4, dtype=torch.long),
        ligand_valid=torch.ones(2, dtype=torch.bool),
        residue_valid=torch.ones(4, dtype=torch.bool),
        ligand_complex_valid=torch.ones(1, dtype=torch.bool),
        same_frame_contract_valid=torch.ones(1, dtype=torch.bool),
    )
    ligand_feat = torch.zeros(2, 21)
    ligand_feat[:, 20] = 1.0
    protein_feat = torch.zeros(4, 12)
    protein_feat[:, 11] = 1.0
    batch = SimpleNamespace(
        n_atom=torch.tensor([2]),
        lig_atom_feat=ligand_feat,
        # Residue 2 has a C-alpha outside 6 A but a side-chain/heavy atom near
        # the ligand, exercising the heavy-only protection contract.
        coflow_cold_protein_atom_pos_holo_aligned=torch.tensor(
            [[2.0, 0.0, 0.0], [5.0, 0.0, 0.0], [1.5, 0.0, 0.0], [12.0, 0.0, 0.0]]
        ),
        coflow_cold_protein_atom_valid=torch.ones(4, dtype=torch.bool),
        coflow_cold_protein_atom_res_index=torch.arange(4),
        coflow_cold_protein_atom_batch=torch.zeros(4, dtype=torch.long),
        coflow_cold_protein_atom_feat=protein_feat,
        coflow_cold_protein_atom_feat_valid=torch.ones(4, dtype=torch.bool),
    )
    cfg = SimpleNamespace(
        static_require_complete_ligand_endpoint=True,
        static_min_holo_res_valid_frac=0.0,
        static_min_holo_res_valid_n=1,
        static_min_valid_pair_n=1,
        static_coverage_full_frac=1.0,
        static_coverage_weight_floor=1.0,
        static_distance_pairformer_refine_weight=0.25,
        static_distance_pairformer_refine_warmup_updates=0,
        static_distance_pairformer_refine_ramp_updates=0,
        static_distance_sparse_refine_weight=0.25,
        static_distance_sparse_refine_warmup_updates=0,
        static_distance_sparse_refine_ramp_updates=0,
        static_pocket_loss_warmup_updates=0,
        static_pocket_positive_cutoff=6.0,
        static_pocket_core_cutoff=4.5,
        static_pocket_far_cutoff=10.0,
        static_pocket_hard_positive_k=2,
        static_pocket_hard_negative_k=2,
        static_pocket_retrieval_margin=0.5,
        static_pocket_local_margin=0.5,
        static_global_route_sigma=8.0,
        static_pf_selector_rank_positive_cutoff=6.0,
        static_pf_selector_rank_far_cutoff=10.0,
        static_pf_selector_rank_hard_positive_k=2,
        static_pf_selector_rank_hard_negative_k=2,
        static_pf_selector_rank_ramp_updates=0,
        w_static_pf_selector_rank=1.0,
    )
    static, leaves = _synthetic_output()
    original = static_losses.build_static_endpoint_labels
    static_losses.build_static_endpoint_labels = lambda *_args, **_kwargs: endpoint
    try:
        result = static_losses.compute_static_trunk_losses(
            static=static, batch=batch, cfg=cfg, optimizer_step=10, static_arch_update_step=10
        )
    finally:
        static_losses.build_static_endpoint_labels = original
    for key in (
        "loss_distance", "loss_pocket_retrieval",
        "loss_pocket_local_rank", "loss_pocket_calibration",
        "loss_pf_selector_rank",
    ):
        assert torch.isfinite(result[key]) and float(result[key].detach()) > 0.0, key
    total = sum(result[key] for key in (
        "loss_distance", "loss_pocket_retrieval",
        "loss_pocket_local_rank", "loss_pocket_calibration",
        "loss_pf_selector_rank",
    ))
    total.backward()
    for key in ("global", "pairformer", "sparse", "route", "pocket"):
        grad = leaves[key].grad
        assert grad is not None and torch.isfinite(grad).all(), key
        assert float(grad.abs().sum()) > 0.0, key
    assert result["stats"]["static_anchor_free_contract"] == 1.0
    assert "static_pocket_top24_recall_macro" in result["stats"]
    assert result["stats"]["static_pf_selector_rank_valid_atom_n"] == 2.0
    assert result["stats"]["static_pf_selector_rank_negative_pair_n"] > 0.0
    assert "static_sparse_ca_near_6A_res_recall_macro" in result["stats"]
    assert "static_sparse_heavy_only_res_recall_macro" in result["stats"]
    assert "static_sparse_union_res_precision_macro" in result["stats"]
    assert "static_sparse_union_res_precision_evaluable_macro" in result["stats"]
    assert "static_sparse_union_res_precision_all_selected_macro" in result["stats"]
    assert result["stats"]["static_sparse_source_provenance_available_n"] == 1.0
    assert (
        result["stats"]["static_sparse_atomwise_only_pair_n"]
        + result["stats"]["static_sparse_route_quota_only_pair_n"]
        + result["stats"]["static_sparse_both_pair_n"]
        == result["stats"]["static_sparse_pair_n"]
    )
    assert (
        result["stats"]["static_sparse_atomwise_only_unique_res_n"]
        + result["stats"]["static_sparse_route_quota_only_unique_res_n"]
        + result["stats"]["static_sparse_both_unique_res_n"]
        == result["stats"]["static_sparse_unique_res_sum"]
    )
    assert "static_sparse_atomwise_only_union_recovery_contribution_micro" in result["stats"]
    assert "static_sparse_both_true_far_pair_frac_micro" in result["stats"]
    assert result["stats"]["static_sparse_unknown_res_frac_macro"] == 0.0
    sparse_stats = result["stats"]
    assert sparse_stats["static_sparse_pocket_eval_n"] == 1.0
    assert sparse_stats["static_sparse_pair_mean"] == 2.0
    assert sparse_stats["static_sparse_unique_res_mean"] == 2.0
    assert sparse_stats["static_sparse_unique_mapped_res_mean"] == 2.0
    assert sparse_stats["static_sparse_unique_pocket_res_mean"] == 1.0
    assert sparse_stats["static_sparse_res_mapping_coverage"] == 1.0
    assert sparse_stats["static_sparse_pocket_res_precision"] == 0.5
    assert abs(sparse_stats["static_sparse_pocket_res_recall"] - (1.0 / 3.0)) < 1e-6
    assert sparse_stats["static_sparse_pair_mapping_coverage"] == 1.0
    assert sparse_stats["static_sparse_pair_pocket_res_frac"] == 0.5

    # Diagnostics-only is the paired A control: metrics are computed under
    # no_grad, while the selector objective contributes no trainable graph.
    cfg.w_static_pf_selector_rank = 0.0
    cfg.static_pf_selector_diagnostics = True
    static_diag, _ = _synthetic_output()
    original = static_losses.build_static_endpoint_labels
    static_losses.build_static_endpoint_labels = lambda *_args, **_kwargs: endpoint
    try:
        diag_result = static_losses.compute_static_trunk_losses(
            static=static_diag,
            batch=batch,
            cfg=cfg,
            optimizer_step=10,
            static_arch_update_step=10,
        )
    finally:
        static_losses.build_static_endpoint_labels = original
    assert diag_result["stats"]["static_pf_selector_rank_valid_atom_n"] == 2.0
    assert not diag_result["loss_pf_selector_rank"].requires_grad


def check_checkpoint_static_seed_provenance_contract() -> None:
    """A lightweight checkpoint must retain the Static input contract."""

    cfg = TrainConfig(
        cache_root="unused",
        static_ligand_seed_source="rdkit_min_energy_sidecar",
        static_ligand_seed_sidecar_name="ligand_rdkit_min_energy_sidecar.pt",
        static_require_min_energy_seed=True,
        static_min_energy_seed_full_preflight=True,
    )
    payload = _checkpoint_cfg_payload(cfg)
    assert payload["static_ligand_seed_source"] == "rdkit_min_energy_sidecar"
    assert payload["static_ligand_seed_sidecar_name"] == "ligand_rdkit_min_energy_sidecar.pt"
    assert payload["static_require_min_energy_seed"] is True
    assert payload["static_min_energy_seed_full_preflight"] is True


def main() -> int:
    check_sparse_overlay_and_gradient()
    check_residue_pool_and_global_fallback()
    check_selector_score_is_forward_score()
    check_sparse_selection_provenance_contract()
    check_epoch_pooled_raw_reduction_contract()
    check_selector_reliable_negative_contract()
    check_config_overlay_loader_contract()
    check_anchorfree_losses_and_gradients()
    check_checkpoint_static_seed_provenance_contract()
    print("[PASS] Anchor-free Static Trunk training contracts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
