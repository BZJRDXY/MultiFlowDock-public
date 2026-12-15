from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from multiflowdock.dynamic_v2.contracts import DynamicV2State


ROOT = Path(__file__).resolve().parents[2]


def _load_entry():
    path = ROOT / "scripts/diagnose_dynamic_v2_protein_endpoint.py"
    spec = importlib.util.spec_from_file_location("dynamic_endpoint_diag", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_diagnostic_separates_direct_holo_from_action_locked_endpoint():
    entry = _load_entry()
    inputs = {
        "prot_peptide_atom_pair_index": torch.tensor([[0], [1]]),
        "prot_atom_res_index": torch.tensor([0, 1]),
        "prot_atom_pos_apo": torch.tensor([[0.0, 0.0, 0.0], [1.33, 0.0, 0.0]]),
        "prot_res_ids": [["A:1::ALA", "A:2::CYS"]],
        "prot_atom_name": ["C", "N"],
        "prot_res_frame_input_valid": torch.ones(2, dtype=torch.uint8),
        "prot_res_frame_action_valid": torch.tensor([0, 1], dtype=torch.uint8),
        "prot_chain_break_after": torch.tensor([0, 1], dtype=torch.uint8),
    }
    targets = {
        "target_prot_atom_pos_holo_aligned": torch.tensor(
            [[40.0, 0.0, 0.0], [41.33, 0.0, 0.0]]
        ),
        "target_prot_atom_valid": torch.ones(2, dtype=torch.uint8),
        "target_res_frame_valid": torch.ones(2, dtype=torch.uint8),
        "target_res_frame_loss_weight": torch.tensor([0.0, 1.0]),
        "target_res_frame_delta_trans": torch.tensor(
            [[40.0, 0.0, 0.0], [40.0, 0.0, 0.0]]
        ),
    }
    endpoint = DynamicV2State(
        t=torch.ones(1),
        lig_translation=torch.zeros(1, 3),
        lig_rotation=torch.eye(3).unsqueeze(0),
        lig_torsion=torch.zeros(0),
        prot_frame_translation=torch.tensor([[0.0, 0.0, 0.0], [40.0, 0.0, 0.0]]),
        prot_frame_rotation=torch.zeros(2, 3),
        prot_chi=torch.zeros(0),
        lig_atom_pos=torch.zeros(0, 3),
        prot_atom_pos=torch.tensor([[0.0, 0.0, 0.0], [41.33, 0.0, 0.0]]),
    )
    rows = entry.diagnose_packed_sample(inputs, targets, endpoint, threshold_a=0.2)
    assert len(rows) == 1
    row = rows[0]
    assert row["apo_length_a"] == pytest.approx(1.33)
    assert row["direct_holo_length_a"] == pytest.approx(1.33, abs=3e-6)
    assert row["dynamic_reachable_endpoint_length_a"] == pytest.approx(41.33, abs=3e-6)
    assert row["classification"] == "ACTION_BOUNDARY_CONFLICT_CANDIDATE"


def test_diagnostic_does_not_accuse_endpoint_when_direct_holo_is_missing():
    entry = _load_entry()
    inputs = {
        "prot_peptide_atom_pair_index": torch.tensor([[0], [1]]),
        "prot_atom_res_index": torch.tensor([0, 1]),
        "prot_atom_pos_apo": torch.tensor([[0.0, 0.0, 0.0], [1.33, 0.0, 0.0]]),
        "prot_res_ids": [["A:1::ALA", "A:2::GLY"]],
        "prot_atom_name": ["C", "N"],
        "prot_res_frame_input_valid": torch.ones(2, dtype=torch.uint8),
        "prot_res_frame_action_valid": torch.ones(2, dtype=torch.uint8),
        "prot_chain_break_after": torch.tensor([0, 1], dtype=torch.uint8),
    }
    targets = {
        "target_prot_atom_pos_holo_aligned": torch.zeros(2, 3),
        "target_prot_atom_valid": torch.tensor([1, 0], dtype=torch.uint8),
        "target_res_frame_valid": torch.tensor([1, 0], dtype=torch.uint8),
        "target_res_frame_loss_weight": torch.tensor([1.0, 0.0]),
        "target_res_frame_delta_trans": torch.zeros(2, 3),
    }
    endpoint = DynamicV2State(
        torch.ones(1), torch.zeros(1, 3), torch.eye(3).unsqueeze(0),
        torch.zeros(0), torch.zeros(2, 3), torch.zeros(2, 3), torch.zeros(0),
        torch.zeros(0, 3), inputs["prot_atom_pos_apo"].clone(),
    )
    row = entry.diagnose_packed_sample(inputs, targets, endpoint, threshold_a=0.2)[0]
    assert row["direct_holo_length_a"] is None
    assert row["classification"] == "DIRECT_HOLO_PAIR_UNAVAILABLE"
