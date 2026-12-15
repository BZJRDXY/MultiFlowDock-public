from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


def _load_builder():
    path = Path(__file__).resolve().parents[2] / "scripts" / "build_coflowdock_pt_v05_sidecars.py"
    spec = importlib.util.spec_from_file_location("mfd_v05_mask_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_explicit_loss_disable_masks_cannot_be_reenabled() -> None:
    builder = _load_builder()
    graph = {
        "prot_res_pos": torch.zeros((1, 3)),
        "prot_res_feat": torch.zeros((1, 2)),
        "n_res": 1,
        "lig_atom_feat": torch.zeros((1, 2)),
        "rotatable_bonds": torch.zeros((0, 2), dtype=torch.long),
    }
    align = {
        "holo_res_pos_aligned": torch.ones((1, 3)),
        "holo_res_valid": torch.ones((1,), dtype=torch.uint8),
        "res_frame_valid": torch.ones((1,), dtype=torch.uint8),
        "chi_valid": torch.ones((1, 4), dtype=torch.uint8),
        "chi_delta_deg": torch.ones((1, 4)),
    }
    flex = {
        "prot_chi_init_deg": torch.zeros((1,)),
        "prot_chi_res_index": torch.zeros((1,), dtype=torch.long),
        "prot_chi_valid": torch.ones((1,), dtype=torch.uint8),
    }
    out = builder._build_endpoint_sidecar(
        graph,
        align,
        {},
        flex,
        {
            "use_protein_frame_loss": torch.zeros((1,), dtype=torch.uint8),
            "use_chi_loss": torch.zeros((1,), dtype=torch.uint8),
        },
    )
    assert out["target_res_frame_valid_mask"].tolist() == [0]
    assert out["chi_valid_by_flex_chi"].tolist() == [0]
    assert out["res_loss_weight"].tolist() == [0.0]
    assert out["chi_loss_weight_by_flex_chi"].tolist() == [0.0]
