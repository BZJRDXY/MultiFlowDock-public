from __future__ import annotations

import inspect

import pytest
import torch

from multiflowdock.models.static_apo_ligand_prior_trunk import StaticApoLigandPriorTrunk


def _selector(cap: int = 8) -> StaticApoLigandPriorTrunk:
    trunk = object.__new__(StaticApoLigandPriorTrunk)
    torch.nn.Module.__init__(trunk)
    trunk.max_refined_edges = int(cap)
    trunk.workspace8_tau_low_logit = -0.5
    return trunk


def _reference_threshold_v1(logits, valid, lig, res, cap, threshold):
    score = logits.to(torch.float32)
    valid = valid.to(torch.bool) & torch.isfinite(score)
    admitted = valid & (score >= float(threshold))
    if not bool(admitted.any()):
        valid_flat = torch.nonzero(valid.reshape(-1), as_tuple=False).view(-1)
        if valid_flat.numel() == 0:
            raise RuntimeError("no valid")
        best = valid_flat[torch.argmax(score.reshape(-1)[valid_flat])]
        admitted = torch.zeros_like(valid)
        admitted.reshape(-1)[best] = True
    A, R = logits.shape
    flat_ids = torch.nonzero(admitted.reshape(-1), as_tuple=False).view(-1)
    local_lig = torch.div(flat_ids, R, rounding_mode="floor")
    local_res = flat_ids.remainder(R)
    if flat_ids.numel() > cap:
        admitted_res = torch.unique(local_res, sorted=True)
        flat_score = score.reshape(-1)[flat_ids]
        best_by_res = flat_score.new_full((R,), -torch.inf)
        best_by_res.scatter_reduce_(0, local_res, flat_score, reduce="amax", include_self=True)
        sentinel = int(A * R)
        tied_best_id = torch.where(
            flat_score == best_by_res[local_res],
            flat_ids,
            flat_ids.new_full(flat_ids.shape, sentinel),
        )
        best_id_by_res = flat_ids.new_full((R,), sentinel)
        best_id_by_res.scatter_reduce_(0, local_res, tied_best_id, reduce="amin", include_self=True)
        protected_ids = best_id_by_res[admitted_res]
        protected_value = best_by_res[admitted_res]
        if protected_ids.numel() > cap:
            keep_res = torch.argsort(protected_value, descending=True, stable=True)[:cap]
            chosen = protected_ids[keep_res]
        else:
            chosen = protected_ids
            remaining_budget = cap - chosen.numel()
            if remaining_budget > 0:
                protected = torch.zeros((A * R,), dtype=torch.bool)
                protected[chosen] = True
                remaining = flat_ids[~protected[flat_ids]]
                if remaining.numel():
                    order = torch.argsort(score.reshape(-1)[remaining], descending=True, stable=True)[:remaining_budget]
                    chosen = torch.cat([chosen, remaining[order]])
        flat_ids = chosen
        local_lig = torch.div(flat_ids, R, rounding_mode="floor")
        local_res = flat_ids.remainder(R)
    return lig[local_lig], res[local_res]


def test_threshold_v1_matches_historical_reference():
    torch.manual_seed(41)
    trunk = _selector(cap=7)
    lig = torch.arange(4) + 10
    res = torch.arange(5) + 20
    for _ in range(20):
        logits = torch.randn(4, 5)
        valid = torch.rand(4, 5) > 0.15
        if not valid.any():
            valid[0, 0] = True
        expected = _reference_threshold_v1(logits, valid, lig, res, 7, 0.0)
        actual = trunk._select_workspace8_edges(
            logits, valid, lig, res,
            threshold_logit=0.0,
            selector_protocol="threshold_v1",
        )
        assert torch.equal(actual[0], expected[0])
        assert torch.equal(actual[1], expected[1])


def test_recall_safety_preserves_all_valid_residues_and_ligand_atoms_when_feasible():
    trunk = _selector(cap=8)
    lig = torch.tensor([10, 11, 12])
    res = torch.tensor([20, 21, 22, 23])
    valid = torch.ones(3, 4, dtype=torch.bool)
    logits = torch.full((3, 4), -2.0)
    sl, sr, _, prov, diag = trunk._select_workspace8_edges(
        logits, valid, lig, res,
        threshold_logit=0.0,
        selector_protocol="recall_safety_v1",
        tau_low_logit=-1.0,
        return_provenance=True,
        return_diagnostics=True,
    )
    assert set(sr.tolist()) == set(res.tolist())
    assert set(sl.tolist()) == set(lig.tolist())
    assert int(prov["residue_anchor"].sum()) >= len(res)
    assert int(prov["ligand_anchor"].sum()) >= len(lig)
    assert diag["pre_cap_candidate_n"] == diag["unique_anchor_n"]
    assert sl.numel() < trunk.max_refined_edges  # never fill merely because capacity exists


def test_recall_safety_union_dedup_and_provenance_alignment():
    trunk = _selector(cap=10)
    lig = torch.tensor([0, 1])
    res = torch.tensor([0, 1, 2])
    logits = torch.tensor([[1.0, -0.25, -2.0], [0.8, -0.4, -3.0]])
    valid = torch.ones_like(logits, dtype=torch.bool)
    sl, sr, _, prov, diag = trunk._select_workspace8_edges(
        logits, valid, lig, res,
        threshold_logit=0.0,
        selector_protocol="recall_safety_v1",
        tau_low_logit=-0.5,
        return_provenance=True,
        return_diagnostics=True,
    )
    pairs = list(zip(sl.tolist(), sr.tolist()))
    assert len(pairs) == len(set(pairs))
    assert all(mask.numel() == len(pairs) for mask in prov.values())
    assert diag["core_n"] == int(prov["core"].sum())
    assert diag["boundary_n"] == int(prov["boundary"].sum())


def test_invalid_candidate_never_enters_and_ties_are_deterministic():
    trunk = _selector(cap=6)
    lig = torch.tensor([10, 11])
    res = torch.tensor([20, 21, 22])
    logits = torch.zeros(2, 3)
    valid = torch.ones(2, 3, dtype=torch.bool)
    valid[0, 0] = False
    out1 = trunk._select_workspace8_edges(
        logits, valid, lig, res,
        threshold_logit=0.0,
        selector_protocol="recall_safety_v1",
        tau_low_logit=0.0,
        return_provenance=True,
    )
    out2 = trunk._select_workspace8_edges(
        logits, valid, lig, res,
        threshold_logit=0.0,
        selector_protocol="recall_safety_v1",
        tau_low_logit=0.0,
        return_provenance=True,
    )
    assert torch.equal(out1[0], out2[0]) and torch.equal(out1[1], out2[1])
    assert (10, 20) not in set(zip(out1[0].tolist(), out1[1].tolist()))


def test_anchor_cap_infeasible_fails_closed():
    trunk = _selector(cap=2)
    logits = torch.full((3, 4), -2.0)
    valid = torch.ones_like(logits, dtype=torch.bool)
    with pytest.raises(RuntimeError, match="WORKSPACE8_ANCHOR_CAP_INFEASIBLE"):
        trunk._select_workspace8_edges(
            logits, valid, torch.arange(3), torch.arange(4),
            threshold_logit=0.0,
            selector_protocol="recall_safety_v1",
            tau_low_logit=-1.0,
        )


def test_selector_api_has_no_gt_or_holo_inputs():
    params = set(inspect.signature(StaticApoLigandPriorTrunk._select_workspace8_edges).parameters)
    forbidden = {"holo", "target_valid", "gt_u8", "true_pocket", "target_mask", "heavy_distance"}
    assert not (params & forbidden)
