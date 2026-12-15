#!/usr/bin/env python3
from __future__ import annotations

"""CPU contract checks for Static-only DDP and V6 fixed diagnostics."""

import json
import tempfile
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from multiflowdock.data.cache_dataset import CacheGraphDataset
from multiflowdock.train.static_trunk_losses import STATIC_RETRIEVAL_RAW_KEYS
from multiflowdock.train.trainer_se3torsion_fm import (
    StaticCostBalancedDistributedSampler,
    StaticReplicatedDistributedSampler,
    TrainConfig,
    _configure_static_trunk_only_mode,
    _ddp_global_weighted_mean_loss,
    _ddp_static_loss_terms,
    _ddp_reduce_static_recycle_counts,
    _make_static_only_fm_batch,
    _step_checkpoint_due,
)


def _assert_close(actual: float, expected: float, tolerance: float = 1e-6) -> None:
    if abs(float(actual) - float(expected)) > tolerance:
        raise AssertionError(f"expected {expected}, got {actual}")


def _check_samplers() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for i, n in enumerate((2, 16, 3, 14, 5, 10)):
            d = root / f"c{i}"
            d.mkdir()
            torch.save(
                {
                    "lig_atom_feat": torch.zeros((n, 4)),
                    "prot_res_feat": torch.zeros((2 * n, 8)),
                },
                d / "graph.pt",
            )
            (d / "qc.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
            (d / "meta.json").write_text("{}", encoding="utf-8")
        ds = CacheGraphDataset(root, require_ok=True)
        s0 = StaticCostBalancedDistributedSampler(ds, num_replicas=2, rank=0, seed=17)
        s1 = StaticCostBalancedDistributedSampler(ds, num_replicas=2, rank=1, seed=17)
        left, right = list(s0), list(s1)
        assert len(left) == len(right) == 3
        assert set(left).isdisjoint(set(right))
        assert list(StaticReplicatedDistributedSampler(ds, seed=17)) == list(
            StaticReplicatedDistributedSampler(ds, seed=17)
        )


def _check_static_only_fast_path() -> None:
    batch = SimpleNamespace(
        lig_atom_pos_seed=torch.randn((7, 3)),
        n_atom=torch.tensor([7]),
        rotatable_bonds=torch.zeros((3, 2), dtype=torch.long),
    )
    fm = _make_static_only_fm_batch(batch, torch.device("cpu"))
    assert tuple(fm.lig_pos_t.shape) == (7, 3)
    assert tuple(fm.v_trans.shape) == (1, 3)
    assert tuple(fm.theta_dot.shape) == (3,)
    assert not bool(fm.theta_dot_valid_mask.any())
    try:
        _make_static_only_fm_batch(
            SimpleNamespace(
                lig_atom_pos_crystal=torch.randn((7, 3)),
                n_atom=torch.tensor([7]),
                rotatable_bonds=torch.zeros((0, 2), dtype=torch.long),
            ),
            torch.device("cpu"),
        )
    except RuntimeError as exc:
        assert "lig_atom_pos_seed" in str(exc)
    else:
        raise AssertionError("Static-only fast path fell back to crystal coordinates")

    cfg = TrainConfig(cache_root="unused")
    cfg.static_trunk_enabled = True
    cfg.static_trunk_trainable = True
    cfg.static_trunk_only = True
    cfg.w_static_distance = 1.0
    cfg.skip_oom = True
    info = _configure_static_trunk_only_mode(cfg)
    assert info["enabled"] and cfg.skip_oom is False
    assert cfg.static_trunk_only_fast_path is True
    assert cfg.static_ddp_sampler_mode == "cost_balanced"

    selector_cfg = TrainConfig(cache_root="unused")
    selector_cfg.static_trunk_enabled = True
    selector_cfg.static_trunk_trainable = True
    selector_cfg.static_trunk_only = True
    selector_cfg.w_static_distance = 1.0
    selector_cfg.w_static_pf_selector_rank = 0.01
    try:
        _configure_static_trunk_only_mode(selector_cfg)
    except ValueError as exc:
        assert "static_training_objective_id" in str(exc)
    else:
        raise AssertionError("Selector objective ran without an explicit objective ID")
    selector_cfg.static_training_objective_id = (
        "v6b_distance_heavyaux_pf_atom_selector_rank_v1"
    )
    assert _configure_static_trunk_only_mode(selector_cfg)["enabled"]
    selector_cfg.static_training_objective_id = (
        "v6b_distance_heavyaux_pf_atom_selector_rank_v2_global_ddp"
    )
    assert _configure_static_trunk_only_mode(selector_cfg)["enabled"]
    selector_cfg.static_training_objective_id = (
        "v6c_workspace8_admission_v1_global_ddp"
    )
    selector_cfg.static_workspace8_enabled = True
    selector_cfg.static_workspace8_stage = "A1"
    selector_cfg.static_architecture_id = (
        "global_distogram_v6c_anchorfree_workspace8_pairformer6_endpoint_contract_v6c"
    )
    selector_cfg.w_static_workspace8 = 0.01
    assert _configure_static_trunk_only_mode(selector_cfg)["enabled"]


def _check_weighted_mean_gradient_contract() -> None:
    numerator = torch.tensor(6.0, requires_grad=True)
    denominator = torch.tensor(3.0)
    loss = _ddp_global_weighted_mean_loss(numerator, denominator)
    _assert_close(float(loss.detach()), 2.0)
    loss.backward()
    _assert_close(float(numerator.grad), 1.0 / 3.0)


def _check_optimizer_step_checkpoint_contract() -> None:
    assert _step_checkpoint_due(
        global_step=3999,
        optimizer_step=2000,
        do_sync=True,
        batch_interval=0,
        optimizer_interval=2000,
    ) == (True, False, True)
    assert _step_checkpoint_due(
        global_step=3998,
        optimizer_step=1999,
        do_sync=False,
        batch_interval=0,
        optimizer_interval=2000,
    ) == (False, False, False)


def _weighted_mean_ddp_worker(rank: int, world_size: int, init_method: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )
    try:
        module = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            module.weight.fill_(1.0)
        ddp = DistributedDataParallel(module)
        value = ddp(torch.ones((1, 1))).sum()
        numerator = value * (6.0 if rank == 0 else 0.0)
        denominator = torch.tensor(2.0 if rank == 0 else 0.0)
        loss = _ddp_global_weighted_mean_loss(numerator, denominator)
        loss.backward()
        # Global objective = (6 * weight) / 2, hence dL/dweight = 3. DDP's
        # default gradient average must not shrink the single-valid-rank case.
        _assert_close(float(ddp.module.weight.grad.item()), 3.0)
    finally:
        dist.destroy_process_group()


def _check_two_rank_zero_denominator_gradient_contract() -> None:
    with tempfile.TemporaryDirectory() as td:
        rendezvous = (Path(td).resolve() / "gloo_init").as_uri()
        mp.spawn(
            _weighted_mean_ddp_worker,
            args=(2, rendezvous),
            nprocs=2,
            join=True,
        )


def _static_terms_ddp_worker(rank: int, world_size: int, init_method: str) -> None:
    """V2 must globally normalize every coverage-weighted Static term."""

    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )
    try:
        module = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            module.weight.fill_(1.0)
        ddp = DistributedDataParallel(module)
        value = ddp(torch.ones((1, 1))).sum()
        if rank == 0:
            global_num, global_den = 6.0, 2.0
            pf_num, pf_den = 8.0, 4.0
            sparse_num, sparse_den = 9.0, 3.0
        else:
            global_num, global_den = 4.0, 3.0
            pf_num, pf_den = 2.0, 1.0
            sparse_num, sparse_den = 0.0, 0.0

        def _term(numerator: float, denominator: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            local_numerator = value * numerator
            local_denominator = torch.tensor(denominator)
            local_loss = local_numerator / local_denominator.clamp_min(1.0)
            return local_loss, local_numerator, local_denominator

        g_loss, g_num, g_den = _term(global_num, global_den)
        p_loss, p_num, p_den = _term(pf_num, pf_den)
        s_loss, s_num, s_den = _term(sparse_num, sparse_den)
        zero_loss, zero_num, zero_den = _term(0.0, 0.0)
        output = {
            "loss_distance": g_loss,
            "loss_global_distance": g_loss,
            "loss_global_distance_numerator": g_num,
            "loss_global_distance_denominator": g_den,
            "loss_pairformer_distance": p_loss,
            "loss_pairformer_distance_numerator": p_num,
            "loss_pairformer_distance_denominator": p_den,
            "loss_sparse_distance": s_loss,
            "loss_sparse_distance_numerator": s_num,
            "loss_sparse_distance_denominator": s_den,
            "distance_pairformer_refine_weight": 0.25,
            "distance_sparse_refine_weight": 0.25,
            "loss_pocket_retrieval": zero_loss,
            "loss_pocket_retrieval_numerator": zero_num,
            "loss_pocket_retrieval_denominator": zero_den,
            "loss_pocket_local_rank": zero_loss,
            "loss_pocket_local_rank_numerator": zero_num,
            "loss_pocket_local_rank_denominator": zero_den,
            "loss_pocket_calibration": zero_loss,
            "loss_pocket_calibration_numerator": zero_num,
            "loss_pocket_calibration_denominator": zero_den,
            "loss_pf_selector_rank": zero_loss,
            "loss_pf_selector_rank_numerator": zero_num,
            "loss_pf_selector_rank_denominator": zero_den,
        }
        cfg = SimpleNamespace(
            static_training_objective_id=(
                "v6b_distance_heavyaux_pf_atom_selector_rank_v2_global_ddp"
            ),
            w_static_pf_selector_rank=0.0,
        )
        terms = _ddp_static_loss_terms(output, cfg=cfg)
        _assert_close(float(terms["global_distance"].detach()), 2.0)
        _assert_close(float(terms["pairformer_distance"].detach()), 2.0)
        _assert_close(float(terms["sparse_distance"].detach()), 3.0)
        _assert_close(float(terms["distance"].detach()), 3.25)
        terms["distance"].backward()
        # The objective is 2 + .25*2 + .25*3; DDP gradient averaging must
        # reproduce the derivative of that global scalar on both ranks.
        _assert_close(float(ddp.module.weight.grad.item()), 3.25)
    finally:
        dist.destroy_process_group()


def _check_two_rank_static_v2_global_reduction_contract() -> None:
    with tempfile.TemporaryDirectory() as td:
        rendezvous = (Path(td).resolve() / "gloo_static_v2_init").as_uri()
        mp.spawn(
            _static_terms_ddp_worker,
            args=(2, rendezvous),
            nprocs=2,
            join=True,
        )


def _check_fixed_v6_diagnostics() -> None:
    trainer_source = (
        PROJECT_ROOT / "multiflowdock/train/trainer_se3torsion_fm.py"
    ).read_text(encoding="utf-8")
    assert "fixed_keys | observed_keys" not in trainer_source
    assert "keys = sorted(fixed_keys)" in trainer_source

    empty: dict[str, float] = {}
    _ddp_reduce_static_recycle_counts(empty, torch.device("cpu"), pass_count=3)
    assert all(key in empty for key in STATIC_RETRIEVAL_RAW_KEYS)
    for key in (
        "static_pocket_batch_complex_n",
        "static_pocket_route_eval_n",
        "static_pocket_final_eval_n",
        "static_pocket_local_exact_eval_n",
        "static_pocket_broad_eval_n",
        "static_pocket_top24_eval_n",
        "static_pocket_top24_strict_eval_n",
        "static_sparse_cap_evaluable_n",
        "static_sparse_pocket_eval_n",
        "static_sparse_unique_res_sum",
        "static_sparse_unique_pocket_res_sum",
        "static_sparse_pair_pocket_res_n",
        "static_pf_selector_rank_loss_sum",
        "static_pf_selector_rank_weight_sum",
        "static_workspace8_valid_complex_n",
        "static_workspace8_pair_positive_n",
        "static_workspace8_res_positive_n",
        "static_workspace8_shadow_emergency_n",
        "static_workspace8_shadow_cap_hit_n",
        "static_global_distance_loss_sum",
        "static_pairformer_distance_loss_sum",
        "static_sparse_distance_loss_sum",
        "static_pocket_retrieval_loss_sum",
        "static_sparse_source_provenance_available_n",
        "static_sparse_atomwise_only_pair_n",
        "static_sparse_route_quota_only_unique_res_n",
        "static_sparse_both_true_far_pair_den_n",
        "static_sparse_ca_near_6A_res_gt_n",
        "static_sparse_heavy_only_res_gt_n",
        "static_sparse_union_res_gt_n",
        "static_sparse_true_far_pair_n",
    ):
        assert empty[key] == 0.0, key
    assert "static_pocket_route_ap" not in empty
    assert "static_pocket_top24_recall_macro" not in empty
    assert "static_pf_to_sparse_respoint_near_retention_6A" not in empty

    populated = {
        "static_pocket_batch_complex_n": 4.0,
        "static_pocket_tensor_contract_n": 4.0,
        "static_pocket_evaluable_n": 4.0,
        "static_pocket_endpoint_res_n": 400.0,
        "static_pocket_mapped_res_n": 360.0,
        "static_pocket_route_eval_n": 4.0,
        "static_pocket_route_ap_sum": 2.0,
        "static_pocket_route_strict_eval_n": 4.0,
        "static_pocket_route_strict_ap_sum": 3.0,
        "static_pocket_final_eval_n": 4.0,
        "static_pocket_final_ap_sum": 2.8,
        "static_pocket_final_strict_eval_n": 4.0,
        "static_pocket_final_strict_ap_sum": 3.2,
        "static_pocket_local_exact_eval_n": 3.0,
        "static_pocket_local_exact_ap_sum": 1.8,
        "static_pocket_local_strict_eval_n": 3.0,
        "static_pocket_local_strict_ap_sum": 2.1,
        "static_pocket_broad_eval_n": 4.0,
        "static_pocket_broad_gt_n": 80.0,
        "static_pocket_broad_hit_n": 76.0,
        "static_pocket_broad_recall_sum": 3.8,
        "static_pocket_broad_res_n": 440.0,
        "static_pocket_top24_eval_n": 4.0,
        "static_pocket_top24_pred_n": 96.0,
        "static_pocket_top24_gt_n": 80.0,
        "static_pocket_top24_hit_n": 60.0,
        "static_pocket_top24_precision_sum": 2.5,
        "static_pocket_top24_recall_sum": 3.0,
        "static_pocket_top24_f1_sum": 8.0 / 3.0,
        "static_pocket_top24_strict_eval_n": 4.0,
        "static_pocket_top24_strict_pred_n": 96.0,
        "static_pocket_top24_strict_gt_n": 80.0,
        "static_pocket_top24_strict_hit_n": 64.0,
        "static_pocket_top24_strict_precision_sum": 8.0 / 3.0,
        "static_pocket_top24_strict_recall_sum": 3.2,
        "static_pocket_top24_strict_f1_sum": 2.9,
        "static_pf_respoint_near_6A_n": 10.0,
        "static_sparse_retained_pf_respoint_near_6A_n": 7.0,
        "static_sparse_pre_cap_unique_pair_sum": 30.0,
        "static_sparse_post_cap_pair_sum": 24.0,
        "static_sparse_feasible_pair_sum": 24.0,
        "static_sparse_cap_evaluable_n": 3.0,
        "static_sparse_cap_applied_n": 2.0,
        "static_sparse_pocket_eval_n": 4.0,
        "static_sparse_unique_res_sum": 120.0,
        "static_sparse_unique_mapped_res_sum": 108.0,
        "static_sparse_unique_pocket_res_sum": 36.0,
        "static_sparse_gt_pocket_res_sum": 80.0,
        "static_sparse_pair_n": 2400.0,
        "static_sparse_pair_mapped_n": 2160.0,
        "static_sparse_pair_pocket_res_n": 540.0,
    }
    _ddp_reduce_static_recycle_counts(populated, torch.device("cpu"), pass_count=3)
    _assert_close(populated["static_pocket_mapping_coverage"], 0.9)
    _assert_close(populated["static_pocket_route_ap_exact"], 0.5)
    _assert_close(populated["static_pocket_route_ap_strict"], 0.75)
    _assert_close(populated["static_pocket_final_ap_exact"], 0.7)
    _assert_close(populated["static_pocket_final_ap_strict"], 0.8)
    _assert_close(populated["static_pocket_local_ap_exact"], 0.6)
    _assert_close(populated["static_pocket_local_ap_strict"], 0.7)
    _assert_close(populated["static_pocket_broad_recall_macro"], 0.95)
    _assert_close(populated["static_pocket_broad_res_mean"], 110.0)
    _assert_close(populated["static_pocket_top24_recall_micro"], 0.75)
    _assert_close(populated["static_pocket_top24_strict_recall_micro"], 0.8)
    _assert_close(populated["static_pf_to_sparse_respoint_near_retention_6A"], 0.7)
    _assert_close(populated["static_sparse_pre_cap_unique_pair_mean"], 10.0)
    _assert_close(populated["static_sparse_budget_utilization"], 1.0)
    _assert_close(populated["static_sparse_pair_mean"], 600.0)
    _assert_close(populated["static_sparse_unique_res_mean"], 30.0)
    _assert_close(populated["static_sparse_unique_mapped_res_mean"], 27.0)
    _assert_close(populated["static_sparse_unique_pocket_res_mean"], 9.0)
    _assert_close(populated["static_sparse_res_mapping_coverage"], 0.9)
    _assert_close(populated["static_sparse_pocket_res_precision"], 1.0 / 3.0)
    _assert_close(populated["static_sparse_pocket_res_recall"], 0.45)
    _assert_close(populated["static_sparse_pair_mapping_coverage"], 0.9)
    _assert_close(populated["static_sparse_pair_pocket_res_frac"], 0.25)


def main() -> None:
    _check_samplers()
    _check_static_only_fast_path()
    _check_weighted_mean_gradient_contract()
    _check_optimizer_step_checkpoint_contract()
    _check_two_rank_zero_denominator_gradient_contract()
    _check_two_rank_static_v2_global_reduction_contract()
    _check_fixed_v6_diagnostics()
    print(
        "[PASS] Static V6 no-leak fast path, DDP sampler, fixed-key residue "
        "diagnostics and fail-fast contract"
    )


if __name__ == "__main__":
    main()
