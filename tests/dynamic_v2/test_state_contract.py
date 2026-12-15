import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from multiflowdock.dynamic_v2.contracts import (
    BEST_LEGAL_LIGAND_ENDPOINT_TARGET_POLICY,
    DynamicV2Output,
    pocket_mask_from_trunk_output,
    static_context_from_trunk_output,
)
from multiflowdock.dynamic_v2.state import (
    build_fm_training_state,
    build_inference_state,
    decode_state_coordinates,
    _fill_unsupervised_frame_context,
    _protein_frame_path,
    _peptide_frame_points,
    _constrain_independent_frames,
    _project_frame_translations,
    integrate_state,
    sample_fm_training_time,
    so3_exp,
    so3_log,
)


def test_startup_time_sampler_has_exact_boundary_and_full_support():
    sampled = sample_fm_training_time(
        20_000, device=torch.device("cpu"), dtype=torch.float32,
        generator=torch.Generator().manual_seed(17),
        policy="startup_mixture_v1",
    )
    exact_fraction = float((sampled == 0).float().mean())
    assert .23 < exact_fraction < .27
    assert bool(((sampled > 0) & (sampled < .05)).any())
    assert bool((sampled > .95).any())
    assert bool(((sampled >= 0) & (sampled <= 1)).all())
    with pytest.raises(ValueError, match="TIME_SAMPLING_POLICY"):
        sample_fm_training_time(
            1, device=torch.device("cpu"), dtype=torch.float32,
            generator=None, policy="unknown",
        )


def _fixture():
    inputs = {
        "lig_ptr": torch.tensor([0, 4]), "lig_batch": torch.zeros(4, dtype=torch.long),
        "res_ptr": torch.tensor([0, 2]), "res_batch": torch.zeros(2, dtype=torch.long),
        "prot_atom_ptr": torch.tensor([0, 6]), "prot_atom_batch": torch.zeros(6, dtype=torch.long),
        "chi_ptr": torch.tensor([0, 1]), "chi_batch": torch.zeros(1, dtype=torch.long),
        "lig_torsion_ptr": torch.tensor([0, 1]),
        "lig_atom_pos_seed": torch.tensor([[0., 1., 0.], [0., 0., 0.], [1., 0., 0.], [1., 1., 0.]]),
        "lig_torsion_rotatable_bonds": torch.tensor([[1, 2]]),
        "lig_torsion_group_ptr": torch.tensor([0, 2]),
        "lig_torsion_group_indices": torch.tensor([2, 3]),
        "lig_torsion_apply_order": torch.tensor([0]),
        "lig_torsion_action_valid": torch.tensor([1], dtype=torch.uint8),
        "prot_res_pos": torch.tensor([[0., 0., 0.], [4., 0., 0.]]),
        "prot_res_frame_apo_t": torch.tensor([[0., 0., 0.], [4., 0., 0.]]),
        "prot_res_frame_input_valid": torch.tensor([1, 1], dtype=torch.uint8),
        "prot_res_frame_action_valid": torch.tensor([1, 1], dtype=torch.uint8),
        "prot_atom_pos_apo": torch.tensor([[0.,0.,0.], [1.,0.,0.], [0.,1.,0.], [4.,0.,0.], [5.,0.,0.], [4.,1.,0.]]),
        "prot_atom_res_index": torch.tensor([0,0,0,1,1,1]),
        "prot_atom_bond_index": torch.tensor([[1], [3]]),
        "prot_peptide_res_pair_index": torch.tensor([[0], [1]]),
        "prot_peptide_atom_pair_index": torch.tensor([[1], [3]]),
        "prot_chi_axis": torch.tensor([[0, 1]]),
        "prot_chi_group_ptr": torch.tensor([0, 1]),
        "prot_chi_group_index": torch.tensor([2]),
        "prot_chi_action_valid": torch.tensor([1], dtype=torch.uint8),
    }
    lig_delta = torch.tensor([0.4])
    # Reachable target is generated from the same canonical topology plus rigid pose.
    internal, _ = decode_state_coordinates(
        inputs, lig_translation=torch.tensor([[0.,0.,0.]]),
        lig_rotation=torch.eye(3).unsqueeze(0), lig_torsion=lig_delta,
        prot_frame_translation=torch.zeros(2,3), prot_frame_rotation=torch.zeros(2,3),
        prot_chi=torch.zeros(1),
    )
    target_lig = internal @ so3_exp(torch.tensor([[0.2, -0.1, 0.3]]))[0].T + torch.tensor([2.,3.,4.])
    targets = {
        "target_lig_atom_pos_holo_apo": target_lig,
        "target_lig_atom_valid": torch.ones(4, dtype=torch.uint8),
        "target_lig_torsion_delta_rad": lig_delta,
        "target_lig_torsion_valid": torch.tensor([1], dtype=torch.uint8),
        "target_res_frame_delta_trans": torch.tensor([[0.1,0.,0.], [0.,0.2,0.]]),
        "target_res_frame_delta_rotvec": torch.tensor([[0.,0.,0.1], [0.1,0.,0.]]),
        "target_res_frame_valid": torch.tensor([1,1], dtype=torch.uint8),
        "target_chi_delta_rad": torch.tensor([0.3]),
        "target_chi_valid": torch.tensor([1], dtype=torch.uint8),
    }
    return inputs, targets


def _add_optimized_endpoint(targets, delta, endpoint, *, legal=True, available=True):
    targets.update({
        "target_lig_endpoint_optimized_delta_rad": delta.clone(),
        "target_lig_endpoint_optimized_atom_pos": endpoint.clone(),
        "target_lig_endpoint_optimized_available": torch.tensor([available]),
        "target_lig_endpoint_optimized_chirality_ok": torch.tensor([legal]),
        "target_lig_endpoint_optimized_bond_length_error_a": torch.tensor([0.0]),
        "target_lig_endpoint_optimized_bond_angle_error_rad": torch.tensor([0.0]),
        "target_lig_endpoint_optimized_fatal_failure_free": torch.tensor([legal]),
    })


def test_best_legal_ligand_endpoint_selects_one_coherent_three_dof_target():
    inputs, targets = _fixture()
    optimized_delta = targets["target_lig_torsion_delta_rad"].clone()
    optimized_endpoint = targets["target_lig_atom_pos_holo_apo"].clone()
    targets["target_lig_torsion_delta_rad"] = torch.tensor([0.0])
    _add_optimized_endpoint(targets, optimized_delta, optimized_endpoint)
    endpoint, teacher = build_fm_training_state(
        inputs, targets, torch.ones(2, dtype=torch.bool), time=1.0,
        ligand_endpoint_target_policy=BEST_LEGAL_LIGAND_ENDPOINT_TARGET_POLICY,
    )
    assert teacher.lig_endpoint_optimized_selected_mask.tolist() == [True]
    assert torch.allclose(endpoint.lig_torsion, optimized_delta)
    assert torch.allclose(endpoint.lig_atom_pos, optimized_endpoint, atol=1e-5)
    assert torch.allclose(
        teacher.reachable_lig_target_pos, optimized_endpoint, atol=1e-5,
    )
    assert bool(
        teacher.lig_endpoint_chosen_rmsd_a
        < teacher.lig_endpoint_measured_rmsd_a
    )


def test_best_legal_ligand_endpoint_keeps_measured_on_tie_or_illegal_candidate():
    for legal in (True, False):
        inputs, targets = _fixture()
        measured = targets["target_lig_torsion_delta_rad"].clone()
        _add_optimized_endpoint(
            targets, measured, targets["target_lig_atom_pos_holo_apo"], legal=legal,
        )
        endpoint, teacher = build_fm_training_state(
            inputs, targets, torch.ones(2, dtype=torch.bool), time=1.0,
            ligand_endpoint_target_policy=BEST_LEGAL_LIGAND_ENDPOINT_TARGET_POLICY,
        )
        assert teacher.lig_endpoint_optimized_selected_mask.tolist() == [False]
        assert torch.allclose(endpoint.lig_torsion, measured)


def test_best_legal_ligand_endpoint_keeps_measured_when_stored_projection_disagrees():
    inputs, targets = _fixture()
    measured = targets["target_lig_torsion_delta_rad"].clone()
    optimized_delta = measured + 0.25
    optimized_endpoint = targets["target_lig_atom_pos_holo_apo"].clone() + 10.0
    _add_optimized_endpoint(targets, optimized_delta, optimized_endpoint)

    endpoint, teacher = build_fm_training_state(
        inputs, targets, torch.ones(2, dtype=torch.bool), time=1.0,
        ligand_endpoint_target_policy=BEST_LEGAL_LIGAND_ENDPOINT_TARGET_POLICY,
    )

    assert teacher.lig_endpoint_optimized_selected_mask.tolist() == [False]
    assert torch.allclose(endpoint.lig_torsion, measured)


def test_best_legal_ligand_endpoint_requires_the_pt_witness():
    inputs, targets = _fixture()
    _add_optimized_endpoint(
        targets,
        targets["target_lig_torsion_delta_rad"],
        targets["target_lig_atom_pos_holo_apo"],
        available=False,
    )
    with pytest.raises(ValueError, match="OPTIMIZED_ENDPOINT_WITNESS_UNAVAILABLE"):
        build_fm_training_state(
            inputs, targets, torch.ones(2, dtype=torch.bool), time=1.0,
            ligand_endpoint_target_policy=BEST_LEGAL_LIGAND_ENDPOINT_TARGET_POLICY,
        )


@pytest.mark.parametrize("t", [.01, .4, 1.])
@pytest.mark.parametrize("steps", [1, 16])
def test_near_source_teacher_reaches_original_coordinate_endpoint(t, steps):
    inputs, targets = _fixture()
    inputs["prot_res_frame_apo_R"] = torch.eye(3).repeat(2, 1, 1)
    # Exercise a target near the pi-period branch boundary. The endpoint
    # remains the original labelled conformer even for a negative source.
    targets["target_chi_delta_rad"] = torch.tensor([1.55])
    inputs["prot_chi_period_rad"] = torch.tensor([math.pi])
    pocket = torch.ones(2, dtype=torch.bool)
    state, teacher = build_fm_training_state(
        inputs, targets, pocket, time=t, protein_source_policy="apo_near_v1",
        generator=torch.Generator().manual_seed(3),
    )
    reached = state
    for _ in range(steps):
        reached = integrate_state(inputs, reached, teacher, (1 - t) / steps)
    assert torch.allclose(reached.prot_chi, targets["target_chi_delta_rad"], atol=1e-6)
    assert torch.allclose(reached.prot_atom_pos, teacher.reachable_prot_target_pos, atol=2e-4)
    if t < 1:
        assert not torch.allclose(state.prot_frame_translation_raw / t,
                                  teacher.prot_frame_translation_velocity)


def test_smoke_endpoint_uses_angle_not_near_source_velocity():
    inputs, targets = _fixture()
    inputs["prot_res_frame_apo_R"] = torch.eye(3).repeat(2, 1, 1)
    pocket = torch.ones(2, dtype=torch.bool)
    _, teacher = build_fm_training_state(
        inputs, targets, pocket, time=.75, protein_source_policy="apo_near_v1",
        generator=torch.Generator().manual_seed(3),
    )
    endpoint, _ = build_fm_training_state(inputs, targets, pocket, time=1.)
    def decode(chi):
        return decode_state_coordinates(
            inputs, lig_translation=endpoint.lig_translation,
            lig_rotation=endpoint.lig_rotation, lig_torsion=endpoint.lig_torsion,
            prot_frame_translation=endpoint.prot_frame_translation,
            prot_frame_rotation=endpoint.prot_frame_rotation, prot_chi=chi,
        )[1]
    assert torch.allclose(decode(endpoint.prot_chi), teacher.reachable_prot_target_pos, atol=1e-5)
    assert not torch.allclose(decode(teacher.prot_chi_velocity), teacher.reachable_prot_target_pos, atol=1e-5)


def test_near_source_exact_start_matches_inference_and_targets_do_not_set_source():
    inputs, targets = _fixture()
    inputs["prot_res_frame_apo_R"] = torch.eye(3).repeat(2, 1, 1)
    pocket = torch.ones(2, dtype=torch.bool)
    def build(t, labels):
        return build_fm_training_state(inputs, labels, pocket, time=t,
            protein_source_policy="apo_near_v1", generator=torch.Generator().manual_seed(7))
    start, _ = build(0., targets)
    inference = build_inference_state(inputs, pocket, generator=torch.Generator().manual_seed(7))
    assert torch.equal(start.prot_atom_pos, inference.prot_atom_pos)
    assert torch.equal(start.lig_atom_pos, inference.lig_atom_pos)
    changed = dict(targets)
    changed["target_res_frame_delta_trans"] = targets["target_res_frame_delta_trans"] + .15
    changed["target_chi_delta_rad"] = targets["target_chi_delta_rad"] + .2
    a, va = build(.4, targets)
    b, vb = build(.4, changed)
    assert torch.allclose(a.prot_frame_translation_raw - .4 * va.prot_frame_translation_velocity,
                          b.prot_frame_translation_raw - .4 * vb.prot_frame_translation_velocity, atol=1e-6)
    assert torch.allclose(a.prot_chi - .4 * va.prot_chi_velocity,
                          b.prot_chi - .4 * vb.prot_chi_velocity, atol=1e-6)


def test_near_source_velocity_matches_finite_difference():
    inputs, targets = _fixture()
    inputs["prot_res_frame_apo_R"] = torch.eye(3).repeat(2, 1, 1)
    def build(t):
        return build_fm_training_state(inputs, targets, torch.ones(2, dtype=torch.bool),
            time=t, protein_source_policy="apo_near_v1", generator=torch.Generator().manual_seed(19))
    eps = .001
    left, teacher = build(.4-eps)
    right, _ = build(.4+eps)
    assert torch.allclose((right.prot_frame_translation_raw-left.prot_frame_translation_raw)/(2*eps),
                          teacher.prot_frame_translation_velocity, atol=5e-5)
    omega = so3_log(so3_exp(right.prot_frame_rotation_raw) @ so3_exp(left.prot_frame_rotation_raw).transpose(-1,-2))/(2*eps)
    assert torch.allclose(omega, teacher.prot_frame_rotation_velocity, atol=1e-4)
    assert torch.allclose((right.prot_chi-left.prot_chi)/(2*eps), teacher.prot_chi_velocity, atol=5e-5)


def test_near_source_seeded_noise_is_rotation_covariant():
    from multiflowdock.dynamic_v2.state import _sample_protein_source
    inputs, _ = _fixture()
    inputs["prot_res_frame_apo_R"] = torch.eye(3).repeat(2, 1, 1)
    rotation = so3_exp(torch.tensor([[.3, -.2, .4]]))[0]
    transformed = dict(inputs)
    transformed["prot_res_frame_apo_R"] = rotation @ inputs["prot_res_frame_apo_R"]
    def draw(batch):
        return _sample_protein_source(batch, generator=torch.Generator().manual_seed(23),
            policy="apo_near_v1", exact_samples=torch.tensor([False]))
    tr, rot, chi = draw(inputs)
    tr2, rot2, chi2 = draw(transformed)
    assert torch.allclose(tr2, tr @ rotation.T, atol=1e-6)
    assert torch.allclose(rot2, rot @ rotation.T, atol=1e-6)
    assert torch.equal(chi, chi2)


def test_missing_frame_target_is_context_filled_without_becoming_supervised():
    batch = {
        "prot_res_frame_apo_t": torch.zeros(3, 3),
        "prot_res_frame_action_valid": torch.ones(3, dtype=torch.uint8),
        "prot_peptide_res_pair_index": torch.tensor([[0, 1], [1, 2]]),
    }
    translation = torch.tensor([[0., 0., 0.], [0., 0., 0.], [2., 0., 0.]])
    rotation = torch.tensor([[0., 0., 0.], [0., 0., 0.], [0., 0., 1.]])
    supervised = torch.tensor([True, False, True])
    filled_translation, filled_rotation = _fill_unsupervised_frame_context(
        batch, translation, rotation, supervised,
    )
    assert torch.allclose(filled_translation[1], torch.tensor([1., 0., 0.]))
    assert torch.allclose(filled_rotation[1], torch.tensor([0., 0., .5]), atol=1e-6)
    assert supervised.tolist() == [True, False, True]


@pytest.mark.parametrize("known", [[True, False, True], [True, False, False]])
def test_missing_frame_context_transfers_rigid_motion_between_distinct_pivots(known):
    centers = torch.tensor([[0., 2., 1.], [3., 1., 2.], [5., -1., 3.]])
    batch = {
        "prot_res_frame_apo_t": centers,
        "prot_res_frame_action_valid": torch.ones(3, dtype=torch.uint8),
        "prot_peptide_res_pair_index": torch.tensor([[0, 1], [1, 2]]),
    }
    omega = torch.tensor([.3, -.4, 2.7])
    r = so3_exp(omega)
    b = torch.tensor([4., -2., 1.])
    expected = centers @ r.T + b - centers
    mask = torch.tensor(known)
    tr = torch.where(mask[:, None], expected, 0.)
    rot = torch.where(mask[:, None], omega.expand(3, 3), 0.)
    filled_tr, filled_rot = _fill_unsupervised_frame_context(batch, tr, rot, mask)
    assert torch.equal(filled_tr[mask], tr[mask])
    assert torch.equal(filled_rot[mask], rot[mask])
    assert torch.allclose(filled_tr, expected, atol=2e-6)
    assert torch.allclose(so3_exp(filled_rot), r.expand(3, 3, 3), atol=2e-6)
    # Atom positions on either side of a peptide bond undergo the same rigid
    # transform, so its length is preserved despite distinct residue pivots.
    atoms = centers + torch.tensor([[1., 0., 0.], [-.2, .1, 0.], [0., 0., .5]])
    moved = torch.einsum("nij,nj->ni", so3_exp(filled_rot), atoms - centers) + centers + filled_tr
    assert torch.allclose(torch.pdist(moved), torch.pdist(atoms), atol=2e-6)


def test_so3_left_spatial_roundtrip():
    axis = torch.tensor([0.2, -0.3, 0.7])
    axis = axis / torch.linalg.vector_norm(axis)
    value = torch.stack((torch.tensor([0.2, -0.1, 0.3]),
                         torch.tensor([-0.4, 0.2, 0.1]),
                         axis * (math.pi - 1e-6)))
    assert torch.allclose(so3_exp(so3_log(so3_exp(value))), so3_exp(value), atol=1e-5)


@pytest.mark.parametrize("angle", [0.0, 0.3, math.pi - 1e-6])
def test_so3_zero_and_near_pi_have_finite_gradients(angle):
    axis = torch.tensor([[.2, -.3, .7]], dtype=torch.float64)
    axis /= axis.norm(dim=-1, keepdim=True)
    value = (angle * axis).requires_grad_()
    result = so3_log(so3_exp(value))
    assert torch.allclose(result, value, atol=1e-7)
    gradient, = torch.autograd.grad(result.sum(), value)
    assert torch.isfinite(gradient).all()
    assert torch.allclose(gradient, torch.ones_like(gradient), atol=2e-5)


def test_zero_dof_coordinate_decoder_keeps_gradients():
    batch, _ = _fixture()
    tr = torch.zeros(2, 3, requires_grad=True)
    rot = torch.zeros(2, 3, requires_grad=True)
    tor = torch.zeros(1, requires_grad=True)
    chi = torch.zeros(1, requires_grad=True)
    ligand, protein = decode_state_coordinates(
        batch, lig_translation=torch.zeros(1, 3), lig_rotation=torch.eye(3)[None],
        lig_torsion=tor, prot_frame_translation=tr, prot_frame_rotation=rot, prot_chi=chi)
    objective = ligand[3, 2] + protein[2, 2] + protein[5, 0]
    grads = torch.autograd.grad(objective, (tr, rot, tor, chi))
    assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)


@pytest.mark.parametrize("steps", [1, 2, 4, 8, 16])
def test_multistep_ligand_teacher_matches_endpoint(steps):
    batch, targets = _fixture()
    state, teacher = build_fm_training_state(
        batch, targets, torch.ones(2, dtype=torch.bool),
        generator=torch.Generator().manual_seed(17))
    velocity = DynamicV2Output(
        teacher.lig_translation_velocity, teacher.lig_rotation_velocity,
        teacher.lig_torsion_velocity, teacher.prot_frame_translation_velocity,
        teacher.prot_frame_rotation_velocity, teacher.prot_chi_velocity)
    dt = float(1 - state.t.item()) / steps
    for _ in range(steps):
        state = integrate_state(batch, state, velocity, dt)
    assert torch.allclose(state.lig_atom_pos, teacher.reachable_lig_target_pos, atol=3e-5)
    # Ligand path remains straight; a constant protein tangent is no longer
    # an exact finite-step endpoint predictor for the corrected curved path.
    assert torch.isfinite(state.prot_atom_pos).all()


@pytest.mark.parametrize("t", [.25, .5, .75])
def test_corrected_frame_path_lengths_and_time_derivative(t):
    batch, targets = _fixture()
    batch = {k: v.double() if v.is_floating_point() else v for k, v in batch.items()}
    tr = torch.tensor([[0., 0., 0.], [-2., 1., .3]], dtype=torch.float64)
    rot = torch.tensor([[0., 0., 1.2], [.2, -.3, -1.1]], dtype=torch.float64)
    mask = torch.ones(2, dtype=torch.bool)
    time = torch.tensor([t], dtype=torch.float64)
    actual, actual_rot, velocity, rot_velocity, end, end_rot = _protein_frame_path(
        batch, tr, rot, mask, time)
    p0, _ = _peptide_frame_points(batch, tr * 0, rot * 0)
    pt, _ = _peptide_frame_points(batch, actual, actual_rot)
    wanted = (p0[1]-p0[0]).norm(dim=-1)
    assert torch.allclose((pt[1]-pt[0]).norm(dim=-1), wanted, atol=1e-7)
    h = 1e-5
    plus, plus_rot = _protein_frame_path(batch, tr, rot, mask, time+h)[:2]
    minus, minus_rot = _protein_frame_path(batch, tr, rot, mask, time-h)[:2]
    assert torch.isfinite(velocity).all() and torch.isfinite(rot_velocity).all()
    assert torch.allclose(velocity, (plus-minus)/(2*h), atol=1e-6, rtol=1e-5)
    finite_difference_omega = so3_log(
        so3_exp(plus_rot) @ so3_exp(minus_rot).transpose(-1, -2)
    ) / (2 * h)
    assert torch.allclose(
        rot_velocity, finite_difference_omega, atol=1e-6, rtol=1e-5
    )
    euler_rotation = so3_exp(h * rot_velocity) @ so3_exp(actual_rot)
    assert torch.allclose(euler_rotation, so3_exp(plus_rot), atol=2e-9, rtol=1e-7)
    # Protein rotation velocity is the left/spatial SO(3) tangent consumed by
    # integrate_state, not the derivative of the rotvec chart coordinates.
    finite_difference_omega = so3_log(
        so3_exp(plus_rot) @ so3_exp(minus_rot).transpose(-1, -2)
    ) / (2 * h)
    assert torch.allclose(
        rot_velocity, finite_difference_omega, atol=2e-6, rtol=2e-5
    )
    predicted_plus_rotation = so3_exp(h * rot_velocity) @ so3_exp(actual_rot)
    assert torch.allclose(
        predicted_plus_rotation, so3_exp(plus_rot), atol=2e-8, rtol=2e-6
    )
    q = so3_exp(torch.tensor([.7, -.1, .2], dtype=torch.float64))
    shifted = dict(batch)
    for key in ("prot_atom_pos_apo", "prot_res_frame_apo_t"):
        shifted[key] = batch[key] @ q.T + torch.tensor([8., -2., 3.])
    transformed, _, transformed_v, transformed_rot_v, _, _ = _protein_frame_path(
        shifted, tr @ q.T, rot @ q.T, mask, time)
    assert torch.allclose(transformed, actual @ q.T, atol=1e-7)
    assert torch.allclose(transformed_v, velocity @ q.T, atol=1e-6)
    assert torch.allclose(transformed_rot_v, rot_velocity @ q.T, atol=1e-6)


def test_missing_endpoint_projection_preserves_covalent_length_and_mask():
    batch, _ = _fixture()
    mask = torch.tensor([True, False])
    tr = torch.tensor([[0., 0., 0.], [-2.7, .1, 0.]])
    rot = torch.zeros_like(tr)
    result, result_rot, _, _, end, end_rot = _protein_frame_path(
        batch, tr, rot, mask, torch.ones(1))
    assert torch.allclose(result, end, atol=1e-6)
    assert torch.allclose(result_rot, end_rot, atol=1e-6)
    assert mask.tolist() == [True, False]
    apo, _ = _peptide_frame_points(batch, tr*0, rot)
    points, _ = _peptide_frame_points(batch, result, result_rot)
    assert torch.allclose((points[1]-points[0]).norm(dim=-1),
                          (apo[1]-apo[0]).norm(dim=-1), atol=1e-5)


def test_no_action_frame_is_dependent_follower_not_apo_fixed_boundary():
    batch, _ = _fixture()
    batch["prot_res_frame_action_valid"] = torch.tensor([0, 1], dtype=torch.uint8)
    # The second inter-residue pair is not a peptide bond and exercises the
    # authoritative atom-bond graph used for crosslinks/disulfides.
    batch["prot_atom_bond_index"] = torch.tensor([[1, 2], [3, 5]])
    tr = torch.tensor([[0., 0., 0.], [40., 0., 0.]])
    rot = torch.zeros_like(tr)
    result, result_rot, _, _, endpoint, endpoint_rot = _protein_frame_path(
        batch, tr, rot, torch.tensor([False, True]), torch.ones(1))
    apo_points, _ = _peptide_frame_points(batch, tr * 0, rot)
    moved_points, _ = _peptide_frame_points(batch, result, result_rot)
    assert torch.allclose(result, endpoint, atol=1e-6)
    assert torch.allclose(result_rot, endpoint_rot, atol=1e-6)
    assert result[0].norm() > 1.0
    assert torch.allclose(
        (moved_points[1] - moved_points[0]).norm(dim=-1),
        (apo_points[1] - apo_points[0]).norm(dim=-1), atol=1e-5,
    )
    bonds = batch["prot_atom_bond_index"]
    _, decoded = decode_state_coordinates(
        batch, lig_translation=torch.zeros(1, 3), lig_rotation=torch.eye(3)[None],
        lig_torsion=torch.zeros(1), prot_frame_translation=result,
        prot_frame_rotation=result_rot, prot_chi=torch.zeros(1),
    )
    assert torch.allclose(
        (batch["prot_atom_pos_apo"][bonds[1]] - batch["prot_atom_pos_apo"][bonds[0]]).norm(dim=-1),
        (decoded[bonds[1]] - decoded[bonds[0]]).norm(dim=-1), atol=1e-5,
    )


def _chain_fixture(n=3):
    batch, _ = _fixture()
    batch = {k: v.double() if v.is_floating_point() else v for k, v in batch.items()}
    centers = torch.zeros(n, 3, dtype=torch.float64)
    centers[:, 0] = torch.arange(n) * 3.
    pairs = torch.stack((torch.arange(n - 1), torch.arange(1, n)))
    batch.update(
        prot_atom_pos_apo=centers, prot_res_frame_apo_t=centers,
        prot_res_pos=centers, prot_atom_res_index=torch.arange(n),
        prot_atom_batch=torch.zeros(n, dtype=torch.long),
        res_batch=torch.zeros(n, dtype=torch.long),
        prot_res_frame_input_valid=torch.ones(n, dtype=torch.bool),
        prot_res_frame_action_valid=torch.ones(n, dtype=torch.bool),
        prot_peptide_atom_pair_index=pairs, prot_peptide_res_pair_index=pairs,
        prot_atom_bond_index=pairs,
        prot_chi_action_valid=torch.empty(0, dtype=torch.bool),
        prot_chi_axis=torch.empty(0, 2, dtype=torch.long),
        prot_chi_group_index=torch.empty(0, dtype=torch.long),
        prot_chi_group_ptr=torch.tensor([0]), chi_batch=torch.empty(0, dtype=torch.long),
    )
    return batch


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_offset_bond_chain_converges_after_large_frame_motion(dtype):
    # Two separated bond endpoints per residue exercise rotation/translation
    # coupling; point-at-center chains miss the real 1a7c overshoot mechanism.
    n = 32
    batch = _chain_fixture(n)
    centers = torch.zeros(n, 3, dtype=torch.float64)
    centers[:, 0] = torch.arange(n, dtype=torch.float64) * 3.8
    pos = (centers[:, None] + torch.tensor(
        [[-1.2, 0., 0.], [1.2, 0., 0.]], dtype=torch.float64)).reshape(-1, 3)
    pairs = torch.stack((2 * torch.arange(n - 1) + 1, 2 * torch.arange(1, n)))
    batch.update(prot_atom_pos_apo=pos, prot_res_frame_apo_t=centers,
                 prot_atom_res_index=torch.arange(n).repeat_interleave(2),
                 prot_atom_batch=torch.zeros(2 * n, dtype=torch.long),
                 prot_peptide_atom_pair_index=pairs, prot_atom_bond_index=pairs)
    batch = {k: v.to(dtype) if v.is_floating_point() else v for k, v in batch.items()}
    generator = torch.Generator().manual_seed(0)
    translation = (5 * torch.randn(n, 3, generator=generator, dtype=torch.float64)).to(dtype)
    rotation = torch.randn(n, 3, generator=generator, dtype=torch.float64).to(dtype)
    pos, centers = batch["prot_atom_pos_apo"], batch["prot_res_frame_apo_t"]
    desired = (pos[pairs[1]] - pos[pairs[0]]).norm(dim=-1)
    corrected = _project_frame_translations(
        batch, translation, rotation, desired, batch["prot_res_frame_input_valid"])
    atom_res = batch["prot_atom_res_index"]
    xyz = (torch.einsum("nij,nj->ni", so3_exp(rotation)[atom_res],
                        pos - centers[atom_res]) + centers[atom_res] + corrected[atom_res])
    residual = ((xyz[pairs[1]] - xyz[pairs[0]]).norm(dim=-1) - desired).abs().max()
    # Include rounding incurred by reconstructing atom coordinates in float32.
    assert float(residual) < (2e-4 if dtype == torch.float32 else 2e-8)


def test_closed_crosslink_needs_rotation_correction_and_is_equivariant():
    batch = _chain_fixture(2)
    centers = torch.tensor([[0., 0., 0.], [1., 0., 0.]], dtype=torch.float64)
    apo = torch.tensor([[0., -2., 0.], [0., 2., 0.],
                        [1., -2., 0.], [1., 2., 0.]], dtype=torch.float64)
    pairs = torch.tensor([[0, 1], [2, 3]])
    batch.update(prot_res_frame_apo_t=centers, prot_atom_pos_apo=apo,
                 prot_atom_res_index=torch.tensor([0, 0, 1, 1]),
                 prot_atom_batch=torch.zeros(4, dtype=torch.long),
                 prot_atom_bond_index=pairs, prot_peptide_atom_pair_index=pairs[:, :1])
    tr = torch.zeros_like(centers)
    rot = torch.tensor([[0., 0., 0.], [0., 0., math.pi / 2]], dtype=torch.float64)
    # Fixed rotations require two length-1 bonds to close a vector of length
    # sqrt(32): no translation-only solution exists, however many iterations.
    with pytest.raises(RuntimeError, match="PROJECTION_NOT_CONVERGED"):
        _project_frame_translations(batch, tr, rot, torch.ones(2, dtype=torch.float64),
                                    batch["prot_res_frame_input_valid"])
    physical_tr, physical_rot = _constrain_independent_frames(batch, tr, rot)
    indices = batch["prot_atom_res_index"]
    xyz = (torch.einsum("nij,nj->ni", so3_exp(physical_rot)[indices], apo-centers[indices])
           + centers[indices] + physical_tr[indices])
    assert torch.allclose((xyz[pairs[1]]-xyz[pairs[0]]).norm(dim=-1),
                          torch.ones(2, dtype=torch.float64), atol=1e-8)
    assert not torch.allclose(so3_exp(physical_rot), so3_exp(rot))
    # No atom-level deformation within a residue.
    assert torch.allclose((xyz[1::2]-xyz[::2]).norm(dim=-1), torch.full((2,),4.,dtype=torch.float64))
    q = so3_exp(torch.tensor([.2, -.3, .1], dtype=torch.float64))
    offset = torch.tensor([2., 1., -1.], dtype=torch.float64)
    moved = {**batch, "prot_atom_pos_apo": apo @ q.T + offset,
             "prot_res_frame_apo_t": centers @ q.T + offset}
    moved_tr, moved_rot = _constrain_independent_frames(moved, tr @ q.T, rot @ q.T)
    assert torch.allclose(moved_tr, physical_tr @ q.T, atol=1e-7)
    assert torch.allclose(so3_exp(moved_rot), q @ so3_exp(physical_rot) @ q.T, atol=1e-7)


def test_two_neighbour_follower_zero_velocity_preserves_projected_state():
    from dataclasses import replace
    batch = _chain_fixture()
    batch["prot_res_frame_action_valid"][1] = False
    raw = torch.tensor([[0., 0., 0.], [0., 0., 0.], [0., 4., 0.]], dtype=torch.float64)
    rot = torch.zeros_like(raw)
    physical, rotation = _constrain_independent_frames(batch, raw, rot)
    state = build_inference_state(batch, torch.ones(3, dtype=torch.bool))
    ligand, protein = decode_state_coordinates(
        batch, lig_translation=state.lig_translation, lig_rotation=state.lig_rotation,
        lig_torsion=state.lig_torsion, prot_frame_translation=physical,
        prot_frame_rotation=rotation, prot_chi=state.prot_chi)
    state = replace(state, prot_frame_translation=physical, prot_frame_rotation=rotation,
                    prot_frame_translation_raw=raw, prot_frame_rotation_raw=rot,
                    lig_atom_pos=ligand, prot_atom_pos=protein)
    zero = DynamicV2Output(torch.zeros_like(state.lig_translation),
                          torch.zeros_like(state.lig_translation), torch.zeros_like(state.lig_torsion),
                          rot, rot, torch.zeros_like(state.prot_chi))
    assert integrate_state(batch, state, zero, 0.) is state
    for dt in [.1, .01, .0001]:
        moved = integrate_state(batch, state, zero, dt)
        assert torch.allclose(moved.prot_atom_pos, state.prot_atom_pos, atol=1e-12)


def test_teacher_integration_matches_decoded_path_with_two_neighbour_follower():
    batch = _chain_fixture()
    batch["prot_res_frame_action_valid"][1] = False
    tr = torch.tensor([[0., 0., 0.], [0., 0., 0.], [0., 4., 0.]], dtype=torch.float64)
    rot = torch.tensor([[.2, -.1, .3], [0., 0., 0.], [-.1, .3, .2]], dtype=torch.float64)
    expected_tr, expected_rot = _constrain_independent_frames(batch, tr, rot)
    for steps in [1, 2, 4, 8, 16]:
        state = build_inference_state(batch, torch.ones(3, dtype=torch.bool))
        velocity = DynamicV2Output(torch.zeros_like(state.lig_translation),
                                  torch.zeros_like(state.lig_translation), torch.zeros_like(state.lig_torsion),
                                  tr, rot, torch.zeros_like(state.prot_chi))
        for _ in range(steps):
            state = integrate_state(batch, state, velocity, 1. / steps)
        assert torch.allclose(state.prot_frame_translation, expected_tr, atol=1e-8)
        assert torch.allclose(so3_exp(state.prot_frame_rotation), so3_exp(expected_rot), atol=1e-8)


def test_long_chain_coupled_projection_resolves_large_boundary_displacement():
    batch = _chain_fixture(256)
    raw = torch.zeros(256, 3, dtype=torch.float64)
    raw[128:, 0] = 40.
    corrected, rot = _constrain_independent_frames(batch, raw, torch.zeros_like(raw))
    points, _ = _peptide_frame_points(batch, corrected, rot)
    assert ((points[1] - points[0]).norm(dim=-1) - 3.).abs().max() < 1e-8


def test_unsatisfiable_constraints_fail_with_residual_not_finite_success():
    batch = _chain_fixture(2)
    raw = torch.zeros(2, 3, dtype=torch.float64)
    raw[1, 0] = 4.
    with pytest.raises(RuntimeError, match="COVALENT_PROJECTION_NOT_CONVERGED:atoms=.*residual_a"):
        _project_frame_translations(batch, raw, raw * 0, torch.tensor([3.]),
                                    torch.zeros(2, dtype=torch.bool))


def test_integrator_projects_action_boundary_with_input_only_geometry():
    batch, _ = _fixture()
    batch["prot_res_frame_action_valid"] = torch.tensor([0, 1], dtype=torch.uint8)
    state = build_inference_state(
        batch, torch.ones(2, dtype=torch.bool),
        generator=torch.Generator().manual_seed(3),
    )
    velocity = DynamicV2Output(
        torch.zeros(1, 3), torch.zeros(1, 3), torch.zeros(1),
        torch.tensor([[999., 0., 0.], [40., 0., 0.]]),
        torch.zeros(2, 3), torch.zeros(1),
    )
    moved = integrate_state(batch, state, velocity, 1.0)
    pairs = batch["prot_peptide_atom_pair_index"]
    before = (state.prot_atom_pos[pairs[1]] - state.prot_atom_pos[pairs[0]]).norm(dim=-1)
    after = (moved.prot_atom_pos[pairs[1]] - moved.prot_atom_pos[pairs[0]]).norm(dim=-1)
    assert moved.prot_frame_translation[0].norm() > 1.0
    assert torch.allclose(after, before, atol=1e-5)


def test_corrected_path_defaults_to_six_dof_loss_without_coordinate_auxiliary():
    from multiflowdock.dynamic_v2.loss import DynamicV2LossConfig, dynamic_v2_flow_loss
    batch, targets = _fixture()
    batch["prot_atom_name"] = ["CA", "C", "O", "N", "CA", "C"]
    targets["target_prot_atom_valid"] = torch.ones(6, dtype=torch.bool)
    targets["target_res_frame_loss_weight"] = torch.ones(2)
    targets["target_chi_loss_weight"] = torch.ones(1)
    state, teacher = build_fm_training_state(batch, targets, torch.ones(2, dtype=torch.bool), time=.75)
    pred = DynamicV2Output(teacher.lig_translation_velocity, teacher.lig_rotation_velocity,
                           teacher.lig_torsion_velocity, teacher.prot_frame_translation_velocity,
                           teacher.prot_frame_rotation_velocity, teacher.prot_chi_velocity)
    loss, terms = dynamic_v2_flow_loss(pred, teacher, targets, inputs=batch, state=state)
    assert "coordinate_aux" not in terms
    assert float(terms["coordinate_aux_weight"]) == 0
    assert float(loss) < 1e-9
    with pytest.raises(ValueError, match="COORDINATE_AUX_REQUIRES_CONSTRAINED_ROLLOUT"):
        dynamic_v2_flow_loss(
            pred, teacher, targets, DynamicV2LossConfig(coordinate_aux=.1),
            inputs=batch, state=state)


def test_teacher_state_reaches_single_decoded_endpoint():
    batch, targets = _fixture()
    state, velocity = build_fm_training_state(
        batch, targets, torch.tensor([1, 1], dtype=torch.bool),
        generator=torch.Generator().manual_seed(7),
    )
    prediction = DynamicV2Output(
        velocity.lig_translation_velocity, velocity.lig_rotation_velocity,
        velocity.lig_torsion_velocity, velocity.prot_frame_translation_velocity,
        velocity.prot_frame_rotation_velocity, velocity.prot_chi_velocity,
    )
    final = integrate_state(batch, state, prediction, float(1.0 - state.t.item()))
    assert torch.allclose(final.lig_atom_pos, velocity.reachable_lig_target_pos, atol=2e-4)
    assert torch.isfinite(final.prot_atom_pos).all()
    assert torch.allclose(final.prot_atom_pos, velocity.reachable_prot_target_pos, atol=2e-4)


def test_protein_chi_sign_is_converted_once():
    batch, _ = _fixture()
    _, zero = decode_state_coordinates(
        batch, lig_translation=torch.zeros(1,3), lig_rotation=torch.eye(3).unsqueeze(0),
        lig_torsion=torch.zeros(1), prot_frame_translation=torch.zeros(2,3),
        prot_frame_rotation=torch.zeros(2,3), prot_chi=torch.zeros(1))
    _, moved = decode_state_coordinates(
        batch, lig_translation=torch.zeros(1,3), lig_rotation=torch.eye(3).unsqueeze(0),
        lig_torsion=torch.zeros(1), prot_frame_translation=torch.zeros(2,3),
        prot_frame_rotation=torch.zeros(2,3), prot_chi=torch.tensor([math.pi / 2]))
    # Axis 0->1 is +x; PT-positive chi becomes Rodrigues -pi/2: +y -> -z.
    assert moved[2, 2] < -0.99 and torch.allclose(zero[2], torch.tensor([0.,1.,0.]))


def test_decoder_matches_independent_axis_rotation():
    batch, _ = _fixture()
    angle = .63
    ligand, protein = decode_state_coordinates(
        batch, lig_translation=torch.zeros(1, 3), lig_rotation=torch.eye(3)[None],
        lig_torsion=torch.tensor([angle]), prot_frame_translation=torch.zeros(2, 3),
        prot_frame_rotation=torch.zeros(2, 3), prot_chi=torch.tensor([angle]))
    # Independent analytic +x-axis rotation, not a target made by this decoder.
    expected_lig = batch["lig_atom_pos_seed"].clone()
    expected_lig[3] = torch.tensor([1., math.cos(angle), math.sin(angle)])
    expected_lig -= expected_lig.mean(0)
    assert torch.allclose(ligand, expected_lig, atol=1e-6)
    expected_prot = batch["prot_atom_pos_apo"].clone()
    expected_prot[2] = torch.tensor([0., math.cos(angle), -math.sin(angle)])
    assert torch.allclose(protein, expected_prot, atol=1e-6)


def test_explicit_diagnostic_time_does_not_change_teacher():
    batch, targets = _fixture()
    pocket = torch.ones(2, dtype=torch.bool)
    random_state, random_teacher = build_fm_training_state(
        batch, targets, pocket, generator=torch.Generator().manual_seed(9))
    fixed_state, fixed_teacher = build_fm_training_state(
        batch, targets, pocket, generator=torch.Generator().manual_seed(9), time=.75)
    assert torch.equal(fixed_state.t, torch.tensor([.75]))
    assert torch.equal(random_teacher.lig_translation_velocity, fixed_teacher.lig_translation_velocity)
    assert torch.equal(random_teacher.reachable_prot_target_pos, fixed_teacher.reachable_prot_target_pos)
    with pytest.raises(ValueError, match="TIME_OUT_OF_RANGE"):
        build_fm_training_state(batch, targets, pocket, time=1.1)


def test_standalone_initial_state_uses_no_targets():
    batch, _ = _fixture()
    state = build_inference_state(
        batch, torch.tensor([1, 1], dtype=torch.bool),
        generator=torch.Generator().manual_seed(3),
    )
    assert torch.equal(state.prot_frame_translation, torch.zeros(2, 3))
    assert torch.equal(state.prot_chi, torch.zeros(1))
    assert torch.isfinite(state.lig_atom_pos).all()


def test_canonical_frozen_trunk_adapter_uses_broad_and_no_anchor():
    output = SimpleNamespace(
        s_lig=torch.randn(4, 160, requires_grad=True),
        s_res=torch.randn(2, 160, requires_grad=True),
        z_lr=torch.randn(3, 160, requires_grad=True),
        edge_lig_index=torch.tensor([0, 1, 2]),
        edge_res_index=torch.tensor([0, 1, 1]),
        global_distance_logits=torch.randn(8, 24, requires_grad=True),
        global_edge_lig_index=torch.arange(4).repeat_interleave(2),
        global_edge_res_index=torch.arange(2).repeat(4),
        broad_res_mask=torch.tensor([1, 0], dtype=torch.uint8),
        s_anchor=torch.randn(1, 160),
    )
    context = static_context_from_trunk_output(output)
    assert context.s_lig.requires_grad is False
    assert context.global_distance_logits.shape[-1] == 24
    assert not hasattr(context, "s_anchor")
    assert torch.equal(pocket_mask_from_trunk_output(output), torch.tensor([True, False]))
