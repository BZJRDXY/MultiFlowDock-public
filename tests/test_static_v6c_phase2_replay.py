from __future__ import annotations

import torch

from scripts.evaluate_static_v6c_phase2_routing_replay import (
    _aggregate_counts,
    _oracle_selection,
    choose_calibration,
    split_fixed512_rows,
)
from scripts.launch_static_v6c_phase2_sparse import _resolve_run_plan


def test_phase2_launcher_resolves_bounded_smoke_and_formal_epoch_plans():
    from types import SimpleNamespace

    smoke = _resolve_run_plan(
        SimpleNamespace(smoke_optimizer_steps=300, grad_accum_steps=2, formal_epochs=10)
    )
    assert smoke == {
        "run_kind": "bounded_smoke",
        "epochs": 1,
        "steps_per_epoch": 600,
        "fixed_end_epoch": 1,
        "save_every_optimizer_steps": 0,
        "smoke_optimizer_steps": 300,
        "sparse_warmup_updates": 0,
        "sparse_ramp_updates": 300,
    }
    formal = _resolve_run_plan(
        SimpleNamespace(smoke_optimizer_steps=0, grad_accum_steps=1, formal_epochs=10)
    )
    assert formal["run_kind"] == "formal_full_epoch"
    assert formal["epochs"] == 10
    assert formal["steps_per_epoch"] == 0
    assert formal["sparse_warmup_updates"] is None
    assert formal["sparse_ramp_updates"] is None
    try:
        _resolve_run_plan(
            SimpleNamespace(smoke_optimizer_steps=100, grad_accum_steps=1, formal_epochs=10)
        )
    except ValueError as exc:
        assert "200_500" in str(exc)
    else:
        raise AssertionError("out-of-contract smoke length was accepted")


def test_phase2_launcher_records_source_hash_and_counters():
    source = (
        __import__("pathlib").Path(__file__).resolve().parents[1]
        / "scripts"
        / "launch_static_v6c_phase2_sparse.py"
    ).read_text(encoding="utf-8")
    for field in (
        '"source_checkpoint_sha256"',
        '"source_epoch"',
        '"source_global_step"',
        '"source_optimizer_step"',
        '"source_static_arch_update_step"',
    ):
        assert field in source


def test_phase2_launcher_records_effective_sparse_schedule():
    source = (
        __import__("pathlib").Path(__file__).resolve().parents[1]
        / "scripts"
        / "launch_static_v6c_phase2_sparse.py"
    ).read_text(encoding="utf-8")
    assert '"sparse_distance_warmup_updates"' in source
    assert '"sparse_distance_ramp_updates"' in source
    assert '"--static_distance_sparse_refine_warmup_updates"' in source
    assert '"--static_distance_sparse_refine_ramp_updates"' in source


def _geom():
    return {
        "A": 2,
        "R": 3,
        "lig_ids": torch.tensor([10, 11]),
        "res_ids": torch.tensor([20, 21, 22]),
        "analysis_mask": torch.tensor([True, True, True]),
        "d_res": torch.tensor([3.0, 7.0, 12.0]),
        "pair_eval": torch.ones(2, 3, dtype=torch.bool),
        "pair_d": torch.tensor([[3.0, 7.0, 12.0], [4.0, 9.0, 11.0]]),
    }


def test_oracle_ceilings_respect_cap_and_anchor_constraint():
    geom = _geom()
    score = torch.tensor([[0.9, 0.8, 0.7], [0.6, 0.5, 0.4]])
    valid = torch.ones_like(score, dtype=torch.bool)
    broad = torch.tensor([True, True, True])
    pure = _oracle_selection(
        score=score, valid=valid, broad_mask=broad,
        broad_res_ids=geom["res_ids"], geom=geom, cap=2,
        anchor_constrained=False,
    )
    assert pure["lig"].numel() == 2
    constrained = _oracle_selection(
        score=score, valid=valid, broad_mask=broad,
        broad_res_ids=geom["res_ids"], geom=geom, cap=4,
        anchor_constrained=True,
    )
    assert constrained["diag"]["unique_anchor_n"] >= 3
    assert constrained["lig"].numel() <= 4


def test_fixed512_split_is_disjoint_and_deterministic():
    rows = [{"manifest_index": i} for i in range(512)]
    cal, ev = split_fixed512_rows(rows)
    assert len(cal) == len(ev) == 256
    assert max(r["manifest_index"] for r in cal) == 255
    assert min(r["manifest_index"] for r in ev) == 256


def test_calibration_choice_never_requires_evaluation_input():
    summaries = {
        "recall_safety_v1|tau_low=-0.5|cap=768": {
            "protocol": "recall_safety_v1", "complex_n": 256, "cap": 768, "tau_core": 0.0, "tau_low": -0.5,
            "sparse_given_broad_residue_recall": 1.0, "sparse_given_broad_pair_recall": 0.90,
            "pair_ge10_pollution": 0.20, "cap_hit_frac": 0.1, "selected_pair_count": {"mean": 500.0},
        },
        "recall_safety_v1|tau_low=-1|cap=1024": {
            "protocol": "recall_safety_v1", "complex_n": 256, "cap": 1024, "tau_core": 0.0, "tau_low": -1.0,
            "sparse_given_broad_residue_recall": 1.0, "sparse_given_broad_pair_recall": 0.902,
            "pair_ge10_pollution": 0.30, "cap_hit_frac": 0.05, "selected_pair_count": {"mean": 700.0},
        },
    }
    decision = choose_calibration(summaries)
    # 0.902 is within 0.005 of 0.90; smaller cap is preferred after near-best recall filter.
    assert decision["chosen"]["cap"] == 768
    assert decision["selection_scope"].endswith("0_255_only")


def test_summary_recomputes_micro_counts():
    base = {
        "gt_res_n": 10, "broad_gt_res_n": 9, "selected_gt_res_n": 9,
        "gt_pair_n": 20, "broad_gt_pair_n": 18, "selected_gt_pair_n": 15,
        "selected_pair_n": 30, "selected_residue_n": 12,
        "selected_pair_eval_n": 30, "selected_pair_ge8_n": 15, "selected_pair_ge10_n": 6,
        "selected_res_eval_n": 12, "selected_res_ge8_n": 3, "selected_res_ge10_n": 1,
        "ligand_atom_covered_n": 4, "ligand_atom_evaluable_n": 4,
        "shell_res": {n: {"target_n": 1, "hit_n": 1} for n in ("lt4p5", "4p5_6", "6_7", "7_8")},
        "shell_pair": {n: {"target_n": 2, "hit_n": 1} for n in ("lt4p5", "4p5_6", "6_7", "7_8")},
        "anchor": {},
    }
    summary = _aggregate_counts([base, base])
    assert summary["broad_u8_residue_recall_ceiling"] == 0.9
    assert summary["sparse_given_broad_residue_recall"] == 1.0
    assert summary["end_to_end_u8_pair_recall"] == 0.75
    assert summary["pair_ge10_pollution"] == 0.2
