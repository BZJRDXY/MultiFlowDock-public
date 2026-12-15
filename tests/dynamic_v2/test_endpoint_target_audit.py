import numpy as np
import pytest
import runpy
import json
from pathlib import Path
from types import SimpleNamespace

torch = pytest.importorskip("torch")

from multiflowdock.dynamic_v2.endpoint_target_audit import (
    audit_ligand_endpoint_targets,
    replay_ligand_endpoint,
)
from multiflowdock.dynamic_v2.state import apply_packed_ligand_torsions, so3_exp
from multiflowdock.data_v2.collate import _collate_ligand_endpoint_candidates


def test_collate_exposes_optimized_witness_without_changing_measured_target():
    sample = SimpleNamespace(targets={
        "target_lig_atom_pos_reachable_projection": torch.ones((4, 3)),
        "torsion_v2_reachability": {
            "optimized_delta_rad": [0.2],
            "chirality_preserved": True,
            "bond_length_max_abs_error": 0.0,
            "bond_angle_max_abs_error_rad": 0.0,
            "failure_codes": ["HIGH_REACHABLE_RMSD"],
        },
    })
    packed = _collate_ligand_endpoint_candidates([sample], [1], [4])
    assert torch.allclose(
        packed["target_lig_endpoint_optimized_delta_rad"], torch.tensor([0.2]),
    )
    assert packed["target_lig_endpoint_optimized_available"].tolist() == [True]
    assert packed["target_lig_endpoint_optimized_fatal_failure_free"].tolist() == [True]


def test_nonfinite_report_row_preserves_failure_and_subsequent_results():
    entry = runpy.run_path(str(Path(__file__).parents[2] / "scripts/audit_dynamic_v3_endpoint_targets.py"))
    rows, failures = [], []
    assert not entry["_append_result"](rows, failures, {"parity": float("nan")}, {"global_index": 4})
    assert entry["_append_result"](rows, failures, {"parity": 0.0}, {"global_index": 5})
    assert len(rows) == len(failures) == 1
    assert failures[0]["global_index"] == 4
    json.dumps({"rows": rows, "failures": failures}, allow_nan=False)


def test_chosen_summary_excludes_illegal_improvements_and_unresolved_rows():
    entry = runpy.run_path(str(Path(__file__).parents[2] / "scripts/audit_dynamic_v3_endpoint_targets.py"))
    def row(a, b, eligible, candidate):
        return dict(measured_canonical_rmsd_a=a, optimized_canonical_rmsd_a=b,
                    measured_minus_optimized_improvement_a=a-b,
                    optimized_eligible=eligible, decision_support_candidate=candidate)
    result = entry["_chosen_summary"]([
        row(3., 1., False, "measured"), row(3., 1., True, "optimized"),
        row(1., 1.00001, False, "measured"), row(3., 1., False, "inconclusive"),
    ], .05)
    assert result["raw_optimized_materially_better_n"] == 3
    assert result["optimized_materially_better_n"] == 1
    assert result["chosen_materially_better_n"] == 1
    assert result["chosen_canonical_rmsd_a"]["mean"] == pytest.approx(5 / 3)
    assert result["chosen_tail_gt2a_n"] == 1
    assert result["chosen_unresolved_n"] == 1


def _fixture():
    batch = {
        "lig_ptr": torch.tensor([0, 4]),
        "lig_atom_pos_seed": torch.tensor(
            [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0],
             [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]
        ),
        "lig_torsion_rotatable_bonds": torch.tensor([[1, 2]]),
        "lig_torsion_group_ptr": torch.tensor([0, 2]),
        "lig_torsion_group_indices": torch.tensor([2, 3]),
        "lig_torsion_apply_order": torch.tensor([0]),
        "lig_torsion_action_valid": torch.tensor([1], dtype=torch.uint8),
    }
    optimized_delta = torch.tensor([0.25])
    internal = apply_packed_ligand_torsions(
        batch, batch["lig_atom_pos_seed"], optimized_delta,
    )
    rotation = so3_exp(torch.tensor([[0.2, -0.1, 0.3]]))[0]
    target = (
        (internal - internal.mean(0)) @ rotation.T
        + torch.tensor([2.0, 3.0, 4.0])
    )
    targets = {
        "target_lig_atom_pos_holo_apo": target,
        "target_lig_atom_valid": torch.ones(4, dtype=torch.uint8),
        "target_lig_torsion_delta_rad": torch.tensor([0.65]),
        "target_lig_torsion_valid": torch.tensor([1], dtype=torch.uint8),
    }
    optimized_endpoint = replay_ligand_endpoint(
        batch, targets, optimized_delta,
    )["endpoint_atom_pos"]
    reachability = {
        "optimized_delta_rad": optimized_delta.tolist(),
        "chirality_preserved": True,
        "bond_length_max_abs_error": 0.0,
        "bond_angle_max_abs_error_rad": 0.0,
        "failure_codes": [],
    }
    return batch, targets, reachability, optimized_endpoint


def test_optimized_witness_replays_through_dynamic_decoder_and_is_better():
    batch, targets, reachability, stored = _fixture()
    result = audit_ligand_endpoint_targets(
        batch, targets, reachability, stored,
    )
    assert result["optimized_replay_vs_stored_projection_rmsd_a"] < 1e-7
    assert result["optimized_canonical_rmsd_a"] < 1e-6
    assert result["measured_canonical_rmsd_a"] > 0.05
    assert result["optimized_is_no_worse"] is True
    assert result["decision_support_candidate"] == "optimized"
    assert result["torsion_n"] == result["valid_torsion_n"] == 1


@pytest.mark.parametrize("case", ["better", "tie", "worse", "illegal", "bad_parity"])
def test_audit_choice_matches_actual_training_target(case):
    from multiflowdock.dynamic_v2.state import _build_ligand_endpoint_target
    from multiflowdock.dynamic_v2.contracts import BEST_LEGAL_LIGAND_ENDPOINT_TARGET_POLICY

    batch, targets, reachability, stored = _fixture()
    batch["lig_torsion_ptr"] = torch.tensor([0, 1])
    if case == "tie":
        reachability["optimized_delta_rad"] = targets["target_lig_torsion_delta_rad"].tolist()
    elif case == "worse":
        reachability["optimized_delta_rad"] = [1.1]
    elif case == "illegal":
        reachability["chirality_preserved"] = False
    stored = replay_ligand_endpoint(
        batch, targets, torch.tensor(reachability["optimized_delta_rad"]),
    )["endpoint_atom_pos"]
    if case == "bad_parity":
        stored = stored + 10.0
    audited = audit_ligand_endpoint_targets(batch, targets, reachability, stored)
    packed_targets = dict(targets)
    packed_targets.update(_collate_ligand_endpoint_candidates([
        SimpleNamespace(targets={
            "torsion_v2_reachability": reachability,
            "target_lig_atom_pos_reachable_projection": stored,
        })
    ], [1], [4]))
    result = _build_ligand_endpoint_target(
        batch, packed_targets, batch["lig_atom_pos_seed"],
        targets["target_lig_atom_pos_holo_apo"],
        batch["lig_torsion_action_valid"].bool() & targets["target_lig_torsion_valid"].bool(),
        torch.eye(3).unsqueeze(0), policy=BEST_LEGAL_LIGAND_ENDPOINT_TARGET_POLICY,
    )
    expected = case == "better"
    assert bool(result[5].item()) == expected
    assert audited["decision_support_candidate"] == ("optimized" if expected else "measured")


def test_worse_optimized_witness_is_not_selected_even_when_parity_is_clean():
    batch, targets, reachability, _ = _fixture()
    reachability["optimized_delta_rad"] = [1.1]
    stored = replay_ligand_endpoint(
        batch, targets, torch.tensor([1.1]),
    )["endpoint_atom_pos"]
    result = audit_ligand_endpoint_targets(
        batch, targets, reachability, stored,
    )
    assert result["optimized_replay_vs_stored_projection_rmsd_a"] < 1e-7
    assert result["optimized_is_no_worse"] is False
    assert result["decision_support_candidate"] == "measured"


def test_optimized_delta_shape_mismatch_fails_closed():
    batch, targets, reachability, stored = _fixture()
    reachability["optimized_delta_rad"] = []
    with pytest.raises(
        ValueError, match="DYNAMIC_V2_ENDPOINT_AUDIT_OPTIMIZED_DELTA_SHAPE"
    ):
        audit_ligand_endpoint_targets(batch, targets, reachability, stored)


def test_illegal_or_parity_broken_optimized_witness_is_never_selected():
    batch, targets, reachability, stored = _fixture()
    reachability.update(
        chirality_preserved=False,
        failure_codes=["CHIRALITY_CHANGED"],
    )
    illegal = audit_ligand_endpoint_targets(
        batch, targets, reachability, stored,
    )
    assert illegal["optimized_legal"] is False
    assert illegal["optimized_eligible"] is False
    assert illegal["decision_support_candidate"] == "measured"

    reachability.update(chirality_preserved=True, failure_codes=[])
    bad_parity = audit_ligand_endpoint_targets(
        batch, targets, reachability, stored + 10.0,
    )
    assert bad_parity["parity_ok"] is False
    assert bad_parity["optimized_eligible"] is False
    assert bad_parity["decision_support_candidate"] == "measured"


def test_unidentifiable_rotation_makes_candidate_decision_inconclusive():
    batch, targets, reachability, stored = _fixture()
    targets["target_lig_atom_valid"] = torch.tensor(
        [1, 0, 0, 0], dtype=torch.uint8,
    )
    result = audit_ligand_endpoint_targets(
        batch, targets, reachability, stored,
    )
    assert result["rotation_identifiable"] is False
    assert result["optimized_eligible"] is False
    assert result["decision_support_candidate"] == "inconclusive"


def test_numpy_pt_reachability_witness_replays_with_torch_dynamic_decoder():
    pytest.importorskip("scipy")
    Chem = pytest.importorskip("rdkit.Chem")
    AllChem = pytest.importorskip("rdkit.Chem.AllChem")
    from multiflowdock.chemistry.torsion_v2.reachability import measure_reachability
    from multiflowdock.chemistry.torsion_v2.topology import build_torsion_v2_topology
    from multiflowdock.geometry.torsion_v2 import apply_torsion_v2_numpy

    molecule = Chem.AddHs(Chem.MolFromSmiles("CCCCC"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=19) == 0
    molecule = Chem.RemoveHs(molecule)
    canonical, topology = build_torsion_v2_topology(molecule)
    assert len(topology.actions) >= 2
    seed = np.asarray(canonical.GetConformer(0).GetPositions(), dtype=np.float64)
    known_delta = np.linspace(0.25, -0.35, len(topology.actions), dtype=np.float64)
    target_internal, _ = apply_torsion_v2_numpy(
        seed, topology, known_delta, centroid_policy="none", strict=True,
    )
    rotation = so3_exp(torch.tensor([[0.3, -0.2, 0.1]], dtype=torch.float64))[0].numpy()
    target = (target_internal - target_internal.mean(0)) @ rotation.T
    target += np.asarray([3.0, -2.0, 5.0])
    produced = measure_reachability(canonical, topology, seed, target)
    tensor_topology = topology.tensor_payload()
    torsion_n = len(topology.actions)
    batch = {
        "lig_ptr": torch.tensor([0, seed.shape[0]], dtype=torch.long),
        "lig_atom_pos_seed": torch.as_tensor(seed, dtype=torch.float32),
        "lig_torsion_rotatable_bonds": torch.as_tensor(
            tensor_topology["torsion_v2_rotatable_bonds"], dtype=torch.long,
        ),
        "lig_torsion_group_ptr": torch.as_tensor(
            tensor_topology["torsion_v2_group_offsets"], dtype=torch.long,
        ),
        "lig_torsion_group_indices": torch.as_tensor(
            tensor_topology["torsion_v2_group_indices"], dtype=torch.long,
        ),
        "lig_torsion_apply_order": torch.as_tensor(
            tensor_topology["torsion_v2_apply_order"], dtype=torch.long,
        ),
        "lig_torsion_action_valid": torch.as_tensor(
            tensor_topology["torsion_v2_action_valid_mask"], dtype=torch.uint8,
        ),
    }
    target_valid = np.asarray(produced.target_geometry_valid_mask, dtype=bool)
    seed_valid = np.asarray(produced.seed_geometry_valid_mask, dtype=bool)
    action_valid = np.asarray(topology.action_valid_mask, dtype=bool)
    targets = {
        "target_lig_atom_pos_holo_apo": torch.as_tensor(target, dtype=torch.float32),
        "target_lig_atom_valid": torch.ones(seed.shape[0], dtype=torch.uint8),
        "target_lig_torsion_delta_rad": torch.as_tensor(
            produced.target_delta_rad, dtype=torch.float32,
        ),
        "target_lig_torsion_valid": torch.as_tensor(
            action_valid & seed_valid & target_valid, dtype=torch.uint8,
        ),
    }
    assert targets["target_lig_torsion_valid"].shape == (torsion_n,)
    audited = audit_ligand_endpoint_targets(
        batch,
        targets,
        produced.payload(),
        np.asarray(produced.optimized_xyz),
    )
    assert audited["optimized_replay_vs_stored_projection_rmsd_a"] < 2e-5
    assert audited["parity_ok"] is True
    assert audited["optimized_legal"] is True
