"""PT V2 targets reach legacy loss code without pretending to be V1."""
import pytest
import torch

from multiflowdock.data.static_endpoint_contract import (
    select_static_ligand_endpoint, select_static_residue_endpoint,
)
from multiflowdock.data_v2.contracts import PT_V2_CONTRACT


def _view():
    return dict(
        sidecar_pt_v2_endpoint_contract=PT_V2_CONTRACT,
        alignment_visibility="TARGET_ONLY_ALIGNMENT_GAUGE",
        ligand_identity_uid="lig", target_ligand_identity_uid="lig",
        ligand_atom_order_uid="order", target_ligand_atom_order_uid="order",
        target_lig_atom_pos_holo_apo=torch.zeros(2, 3),
        target_lig_atom_valid=torch.ones(2, dtype=torch.uint8),
        target_res_frame_t=torch.ones(2, 3), target_res_frame_valid=torch.tensor([1, 0]),
    )


def test_native_endpoint_shapes_masks_and_zero_origin():
    view = _view()
    ligand = select_static_ligand_endpoint(view, {}, n_atom=2)
    residue = select_static_residue_endpoint(view, n_res=2)
    assert ligand.complex_valid and ligand.source_id == 4
    assert residue.complex_valid and residue.source_id == 4
    assert residue.residue_valid.tolist() == [True, False]
    view["target_res_frame_t"][1] = float("nan")
    assert select_static_residue_endpoint(view, n_res=2).complex_valid  # masked placeholder
    view["target_res_frame_t"][0] = float("nan")
    assert not select_static_residue_endpoint(view, n_res=2).complex_valid


@pytest.mark.parametrize("key,value", [
    ("sidecar_pt_v2_endpoint_contract", "unknown"),
    ("target_ligand_identity_uid", "wrong"),
    ("target_ligand_atom_order_uid", "wrong"),
    ("alignment_visibility", "INPUT"),
])
def test_invalid_native_provenance_cannot_fall_back_to_legacy(key, value):
    view = _view()
    view.update(sidecar_v05_schema_version="coflowdock_pt_v05_fixture",
                sidecar_target_lig_holo_pos_apo=torch.ones(2, 3),
                sidecar_holo_res_pos_aligned=torch.ones(2, 3),
                sidecar_holo_res_valid=torch.ones(2))
    view[key] = value
    assert not select_static_ligand_endpoint(view, {}, n_atom=2).complex_valid
    assert not select_static_residue_endpoint(view, n_res=2).complex_valid
    del view["sidecar_pt_v2_endpoint_contract"]
    assert select_static_ligand_endpoint(view, {}, n_atom=2).source_id == 1
    assert select_static_residue_endpoint(view, n_res=2).source_id == 1


@pytest.mark.parametrize("key,value", [
    ("target_lig_atom_pos_holo_apo", torch.zeros(1, 3)),
    ("target_lig_atom_pos_holo_apo", torch.full((2, 3), float("nan"))),
    ("target_lig_atom_valid", torch.tensor([1, 0])),
    ("target_lig_atom_valid", None),
])
def test_native_ligand_requires_complete_explicit_finite_target(key, value):
    view = _view()
    view[key] = value
    assert not select_static_ligand_endpoint(view, {}, n_atom=2).complex_valid


def test_real_producer_collate_trunk_loss_backward():
    from scripts.check_pt_v2_schema_v5_contract import check_native_static_endpoint_and_backward
    check_native_static_endpoint_and_backward()
