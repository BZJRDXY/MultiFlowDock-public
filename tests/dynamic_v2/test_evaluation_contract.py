import math

import pytest

torch = pytest.importorskip("torch")

from multiflowdock.dynamic_v2.contracts import DynamicV2Output, DynamicV2State
from multiflowdock.dynamic_v2.evaluation import (
    endpoint_corrective_velocities,
    masked_periodic_error,
    masked_rmsd,
    masked_rotation_error,
    inter_residue_covalent_metrics,
    peptide_length_metrics,
    six_dof_total,
    velocity_amplitude_alignment,
    zero_output_like,
)
from multiflowdock.dynamic_v2.state import so3_exp
from scripts.diagnose_dynamic_v2_protein_endpoint import diagnose_covalent_summary


def _output(value=1.0):
    scalar = torch.tensor([value])
    vector = torch.tensor([[value, value, value]])
    return DynamicV2Output(vector, vector, scalar, vector, vector, scalar)


def _state(protein):
    return DynamicV2State(
        t=torch.zeros(1),
        lig_translation=torch.zeros(1, 3),
        lig_rotation=torch.eye(3)[None],
        lig_torsion=torch.zeros(0),
        prot_frame_translation=torch.zeros(2, 3),
        prot_frame_rotation=torch.zeros(2, 3),
        prot_chi=torch.zeros(0),
        lig_atom_pos=torch.zeros(1, 3),
        prot_atom_pos=protein,
    )


def test_zero_baseline_covers_all_six_outputs():
    zero = zero_output_like(_output())
    fields = (
        zero.lig_translation_velocity,
        zero.lig_rotation_velocity,
        zero.lig_torsion_velocity,
        zero.prot_frame_translation_velocity,
        zero.prot_frame_rotation_velocity,
        zero.prot_chi_velocity,
    )
    assert all(torch.equal(value, torch.zeros_like(value)) for value in fields)


def test_coordinate_rotation_and_periodic_metrics():
    assert masked_rmsd(
        torch.tensor([[3.0, 4.0, 0.0]]), torch.zeros(1, 3), torch.ones(1, dtype=torch.bool)
    ) == 5.0
    rotation = so3_exp(torch.tensor([[0.0, 0.0, 0.4]]))
    error = masked_rotation_error(rotation, torch.eye(3)[None], torch.ones(1, dtype=torch.bool))
    assert error == pytest.approx(0.4, abs=1e-5)
    periodic = masked_periodic_error(
        torch.tensor([math.pi - 0.1]),
        torch.tensor([-math.pi + 0.1]),
        2 * math.pi,
        torch.ones(1, dtype=torch.bool),
    )
    assert periodic == pytest.approx(0.2, abs=1e-5)


def test_empty_masks_report_unavailable_not_zero():
    assert masked_rmsd(torch.zeros(1, 3), torch.zeros(1, 3), torch.zeros(1, dtype=torch.bool)) is None
    assert masked_rotation_error(
        torch.eye(3)[None], torch.eye(3)[None], torch.zeros(1, dtype=torch.bool)
    ) is None
    with pytest.raises(ValueError, match="PERIOD_NOT_POSITIVE"):
        masked_periodic_error(
            torch.zeros(1), torch.zeros(1), 0.0, torch.ones(1, dtype=torch.bool)
        )


def test_peptide_lengths_compare_final_to_reachable_target():
    target = _state(torch.tensor([[0.0, 0.0, 0.0], [1.3, 0.0, 0.0]]))
    actual = _state(torch.tensor([[0.0, 0.0, 0.0], [1.7, 0.0, 0.0]]))
    result = peptide_length_metrics(
        actual, target, {"prot_peptide_atom_pair_index": torch.tensor([[0], [1]])}
    )
    assert result["peptide_pair_n"] == 1
    assert result["peptide_length_mae_to_target_a"] == pytest.approx(0.4)
    assert result["peptide_length_deviation_gt_0p2_n"] == 1


def test_inter_residue_covalent_metric_includes_nonpeptide_bond():
    state = _state(torch.tensor([[0., 0., 0.], [1.5, 0., 0.]]))
    result = inter_residue_covalent_metrics(state, {
        "prot_atom_pos_apo": torch.tensor([[0., 0., 0.], [1.3, 0., 0.]]),
        "prot_atom_res_index": torch.tensor([0, 1]),
        "prot_atom_batch": torch.tensor([0, 0]),
        "prot_peptide_atom_pair_index": torch.zeros((2, 0), dtype=torch.long),
        "prot_atom_bond_index": torch.tensor([[0], [1]]),
    })
    assert result["covalent_pair_n"] == 1
    assert result["covalent_length_max_error_to_input_a"] == pytest.approx(.2)


def test_endpoint_diagnostic_includes_nonpeptide_covalent_bond():
    endpoint = _state(torch.tensor([[0., 0., 0.], [1.5, 0., 0.]]))
    inputs = {
        "prot_atom_pos_apo": torch.tensor([[0., 0., 0.], [1.3, 0., 0.]]),
        "prot_atom_res_index": torch.tensor([0, 1]),
        "prot_atom_batch": torch.tensor([0, 0]),
        "prot_peptide_atom_pair_index": torch.zeros((2, 0), dtype=torch.long),
        "prot_atom_bond_index": torch.tensor([[0], [1]]),
    }
    targets = {
        "target_prot_atom_pos_holo_aligned": torch.tensor(
            [[0., 0., 0.], [1.4, 0., 0.]]
        ),
        "target_prot_atom_valid": torch.ones(2, dtype=torch.bool),
    }
    result = diagnose_covalent_summary(
        inputs, targets, endpoint, threshold_a=.15
    )
    assert result["covalent_pair_n"] == 1
    assert result["nonpeptide_covalent_pair_n"] == 1
    assert result["reachable_vs_input_max_a"] == pytest.approx(.2)
    assert result["reachable_vs_direct_holo_max_a"] == pytest.approx(.1)


def test_six_dof_total_excludes_auxiliary_terms():
    terms = {
        "lig_translation": torch.tensor(1.0),
        "lig_rotation": torch.tensor(2.0),
        "lig_torsion": torch.tensor(3.0),
        "prot_frame_translation": torch.tensor(4.0),
        "prot_frame_rotation": torch.tensor(5.0),
        "prot_chi": torch.tensor(6.0),
        "coordinate_aux": torch.tensor(100.0),
    }
    assert six_dof_total(terms) == 21.0


def test_velocity_diagnostic_separates_amplitude_alignment_and_scalar_sign():
    vector = velocity_amplitude_alignment(
        torch.tensor([[2., 0., 0.], [0., 0., 0.]]),
        torch.tensor([[1., 0., 0.], [0., 3., 0.]]),
        torch.tensor([1, 1], dtype=torch.bool),
    )
    assert vector["valid_n"] == 2
    assert vector["prediction_rms"] == pytest.approx((4 / 6) ** .5)
    assert vector["cosine"] == pytest.approx(2 / (2 * 10 ** .5))
    assert vector["scalar_sign_agreement"] is None
    scalar = velocity_amplitude_alignment(
        torch.tensor([2., -1.]), torch.tensor([1., 4.]),
        torch.tensor([1, 1], dtype=torch.bool),
    )
    assert scalar["scalar_sign_agreement"] == .5


def test_endpoint_corrective_velocity_uses_current_state_and_left_rotation():
    current = DynamicV2State(
        t=torch.tensor([0.5]),
        lig_translation=torch.tensor([[1.0, 0.0, 0.0]]),
        lig_rotation=so3_exp(torch.tensor([[0.0, 0.0, 0.2]])),
        lig_torsion=torch.tensor([0.3]),
        prot_frame_translation=torch.zeros(1, 3),
        prot_frame_rotation=torch.zeros(1, 3),
        prot_chi=torch.tensor([0.4]),
        lig_atom_pos=torch.zeros(1, 3),
        prot_atom_pos=torch.zeros(1, 3),
        prot_frame_translation_raw=torch.tensor([[0.5, 0.0, 0.0]]),
        prot_frame_rotation_raw=torch.tensor([[0.0, 0.1, 0.0]]),
    )
    endpoint = DynamicV2State(
        t=torch.ones(1),
        lig_translation=torch.tensor([[2.0, 0.0, 0.0]]),
        lig_rotation=so3_exp(torch.tensor([[0.0, 0.0, 0.5]])),
        lig_torsion=torch.tensor([0.7]),
        prot_frame_translation=torch.zeros(1, 3),
        prot_frame_rotation=torch.zeros(1, 3),
        prot_chi=torch.tensor([1.0]),
        lig_atom_pos=torch.zeros(1, 3),
        prot_atom_pos=torch.zeros(1, 3),
        prot_frame_translation_raw=torch.tensor([[1.5, 0.0, 0.0]]),
        prot_frame_rotation_raw=torch.tensor([[0.0, 0.3, 0.0]]),
    )
    result = endpoint_corrective_velocities(
        {
            "lig_torsion_ptr": torch.tensor([0, 1]),
            "res_batch": torch.tensor([0]),
            "chi_batch": torch.tensor([0]),
        },
        current,
        endpoint,
    )
    assert torch.allclose(result["lig_translation"], torch.tensor([[2.0, 0.0, 0.0]]))
    assert torch.allclose(result["lig_rotation"], torch.tensor([[0.0, 0.0, 0.6]]), atol=1e-5)
    assert torch.allclose(result["lig_torsion"], torch.tensor([0.8]))
    assert torch.allclose(result["prot_frame_translation"], torch.tensor([[2.0, 0.0, 0.0]]))
    assert torch.allclose(result["prot_frame_rotation"], torch.tensor([[0.0, 0.4, 0.0]]), atol=1e-5)
    assert torch.allclose(result["prot_chi"], torch.tensor([1.2]))
    from multiflowdock.dynamic_v2.evaluation import endpoint_state_errors
    from dataclasses import replace
    current = replace(current, prot_chi=endpoint.prot_chi + torch.pi)
    mask = torch.ones(1, dtype=torch.bool)
    errors = endpoint_state_errors(current, endpoint, torch.tensor([torch.pi]), mask, mask, mask, mask)
    assert errors["prot_chi_periodic_error_rad"] == pytest.approx(0., abs=1e-6)
    assert errors["prot_chi_lift_error_rad"] == pytest.approx(torch.pi)
    assert errors["prot_frame_translation_physical_error_a"] == 0.
    assert errors["prot_frame_translation_raw_error_a"] == pytest.approx(1.)
    empty = endpoint_state_errors(current, endpoint, torch.tensor([torch.pi]), mask, ~mask, ~mask, ~mask)
    assert empty["prot_chi_lift_error_rad"] is None
    assert empty["prot_frame_rotation_raw_error_rad"] is None
