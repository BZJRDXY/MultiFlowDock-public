import copy

import pytest
import torch

from scripts.predict_pt_static_pockets import validate_saved_pocket


def fixture():
    inputs = {
        "protein_residue_order_uid": "protein-order",
        "ligand_atom_order_uid": "ligand-order",
        "canonical_seed_uid": "seed",
        "prot_res_ids": ["A:1", "A:2", "B:3"],
        "prot_res_pos": torch.tensor([[0., 0., 0.], [1., 0., 0.], [5., 0., 0.]]),
    }
    prediction = {
        "status": "SUCCESS", "sample_uid": "sample-uid",
        "protein_residue_order_uid": "protein-order",
        "ligand_atom_order_uid": "ligand-order", "canonical_seed_uid": "seed",
        "residue_ids": ["A:1", "A:2", "B:3"],
        "apo_residue_positions_a": inputs["prot_res_pos"].tolist(),
        "broad_residue_indices": [0, 2],
        "learned_center_apo_a": [[1., 2., 3.]],
    }
    return prediction, inputs


def test_saved_pocket_restores_dynamic_mask_and_center():
    prediction, inputs = fixture()
    mask, center = validate_saved_pocket(prediction, "sample-uid", inputs, torch.device("cpu"))
    assert mask.tolist() == [True, False, True]
    assert center.tolist() == [[1., 2., 3.]]


@pytest.mark.parametrize("field,value,error", [
    ("sample_uid", "different", "SAMPLE_MISMATCH"),
    ("canonical_seed_uid", "different", "INPUT_MISMATCH"),
    ("apo_residue_positions_a", [[1., 0., 0.], [1., 0., 0.], [5., 0., 0.]], "APO_FRAME_MISMATCH"),
    ("broad_residue_indices", [0, 0], "INVALID_BROAD_INDICES"),
    ("learned_center_apo_a", [[float("nan"), 2., 3.]], "INVALID_CENTER"),
])
def test_saved_pocket_rejects_mismatched_input(field, value, error):
    prediction, inputs = fixture()
    prediction = copy.deepcopy(prediction)
    prediction[field] = value
    with pytest.raises(ValueError, match=error):
        validate_saved_pocket(prediction, "sample-uid", inputs, torch.device("cpu"))
