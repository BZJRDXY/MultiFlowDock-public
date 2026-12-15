from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from multiflowdock.train.static_workspace8 import (
    StaticWorkspace8Targets,
    compute_static_workspace8_loss,
)
from scripts.launch_static_v6c_workspace8_fixed64_ab import _select_fixed64


def _workspace_fixture(logits: torch.Tensor) -> tuple[SimpleNamespace, StaticWorkspace8Targets, SimpleNamespace]:
    static = SimpleNamespace(
        s_lig=logits.new_zeros((1, 1)),
        workspace8_pair_logits=logits,
        workspace8_residue_logits=logits.clone(),
        workspace8_pair_shadow_keep=torch.tensor([False, True]),
        workspace8_residue_shadow_keep=torch.tensor([False, True]),
        pairformer_edge_batch=torch.tensor([0, 0]),
        pairformer_edge_lig_index=torch.tensor([0, 0]),
        pairformer_edge_res_index=torch.tensor([0, 1]),
        workspace8_pair_candidate_valid=torch.tensor([True, True]),
        edge_batch=torch.zeros((0,), dtype=torch.long),
        edge_lig_index=torch.zeros((0,), dtype=torch.long),
        edge_res_index=torch.zeros((0,), dtype=torch.long),
        workspace8_stage="A1",
    )
    targets = StaticWorkspace8Targets(
        pair_distance=torch.tensor([5.0, 12.0]),
        pair_target=torch.tensor([True, False]),
        pair_target_valid=torch.tensor([True, True]),
        residue_distance=torch.tensor([5.0, 12.0]),
        residue_target=torch.tensor([True, False]),
        residue_target_valid=torch.tensor([True, True]),
        complex_valid=torch.tensor([True]),
    )
    endpoint = SimpleNamespace(
        res_batch=torch.tensor([0, 0]),
        ligand_complex_valid=torch.tensor([True]),
    )
    return static, targets, endpoint


def test_workspace8_rank_loss_rewards_positive_over_far_ordering():
    bad_logits = torch.tensor([-2.0, 2.0], requires_grad=True)
    static, targets, endpoint = _workspace_fixture(bad_logits)
    bad = compute_static_workspace8_loss(
        static=static,
        targets=targets,
        endpoint=endpoint,
        complex_eligible=torch.tensor([True]),
        max_edges=768,
        rank_enabled=True,
        rank_margin=1.0,
        rank_far_cutoff=10.0,
    )
    good_logits = torch.tensor([2.0, -2.0], requires_grad=True)
    static_good, _, _ = _workspace_fixture(good_logits)
    good = compute_static_workspace8_loss(
        static=static_good,
        targets=targets,
        endpoint=endpoint,
        complex_eligible=torch.tensor([True]),
        max_edges=768,
        rank_enabled=True,
        rank_margin=1.0,
        rank_far_cutoff=10.0,
    )
    bad_rank = 0.5 * (
        bad["rank_pair_numerator"] / bad["rank_pair_denominator"]
        + bad["rank_res_numerator"] / bad["rank_res_denominator"]
    )
    good_rank = 0.5 * (
        good["rank_pair_numerator"] / good["rank_pair_denominator"]
        + good["rank_res_numerator"] / good["rank_res_denominator"]
    )
    assert bad_rank > good_rank
    bad_rank.backward()
    assert bad_logits.grad is not None
    assert bad_logits.grad[0] < 0.0
    assert bad_logits.grad[1] > 0.0


def test_workspace8_rank_disabled_has_zero_comparisons():
    logits = torch.tensor([-2.0, 2.0], requires_grad=True)
    static, targets, endpoint = _workspace_fixture(logits)
    result = compute_static_workspace8_loss(
        static=static,
        targets=targets,
        endpoint=endpoint,
        complex_eligible=torch.tensor([True]),
        max_edges=768,
        rank_enabled=False,
    )
    assert result["rank_pair_denominator"].item() == 0.0
    assert result["rank_res_denominator"].item() == 0.0


def test_fixed64_selection_is_balanced_deterministic_and_disjoint(tmp_path: Path):
    roots = [str(tmp_path / "apo2mol"), str(tmp_path / "apobind")]
    for root in roots:
        Path(root).mkdir()
    replay_rows = []
    manifest_rows = []
    index = 0
    for root in roots:
        for local_index in range(64):
            replay_rows.append(
                {
                    "manifest_index": index,
                    "cache_root": root,
                    "complex_id": f"{Path(root).name}_{local_index:03d}",
                    "status": "OK",
                    "cost_proxy": float(local_index),
                }
            )
            manifest_rows.append(
                {
                    "manifest_index": index,
                    "cache_root": root,
                    "complex_id": f"{Path(root).name}_{local_index:03d}",
                    "cost_proxy": float(local_index),
                    "split": "source",
                }
            )
            index += 1
    replay_dir = tmp_path / "replay"
    replay_dir.mkdir()
    for name, rows in (
        ("routing_replay_per_complex.jsonl", replay_rows),
        ("manifest_snapshot.jsonl", manifest_rows),
    ):
        (replay_dir / name).write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
    first = _select_fixed64(replay_dir=replay_dir, roots=roots, seed=17)
    second = _select_fixed64(replay_dir=replay_dir, roots=roots, seed=17)
    assert first == second
    eval_rows, selected_rows, training_manifest = first
    assert len(eval_rows) == len(selected_rows) == 64
    assert len({row["complex_id"] for row in selected_rows}) == 64
    assert {root: len(ids) for root, ids in training_manifest["ids_by_root"].items()} == {
        roots[0]: 32,
        roots[1]: 32,
    }
    assert all(count == 8 for root in roots for count in training_manifest["summary"]["bucket_counts"][root].values())
