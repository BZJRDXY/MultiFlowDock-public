from __future__ import annotations

import math
from dataclasses import replace
from typing import Mapping

import torch

from multiflowdock.geometry.protein_chi_torch import apply_protein_chi_delta
from multiflowdock.geometry.torsion_torch import rodrigues_rotate

from .contracts import (
    BEST_LEGAL_LIGAND_ENDPOINT_TARGET_POLICY,
    LEGACY_LIGAND_ENDPOINT_TARGET_POLICY,
    LIGAND_ENDPOINT_TARGET_POLICIES,
    DynamicV2Output,
    DynamicV2State,
    DynamicV2Targets,
)


LIGAND_ENDPOINT_PARITY_TOLERANCE_A = 1e-4
LIGAND_ENDPOINT_STRICT_IMPROVEMENT_A = 1e-4
LIGAND_ENDPOINT_BOND_LENGTH_TOLERANCE_A = 1e-6
LIGAND_ENDPOINT_BOND_ANGLE_TOLERANCE_RAD = 1e-5


def select_ligand_endpoint_candidate(
    measured_rmsd: torch.Tensor, optimized_rmsd: torch.Tensor,
    parity_rmsd: torch.Tensor, *, finite_ok: torch.Tensor,
    chirality_ok: torch.Tensor, bond_length_error: torch.Tensor,
    bond_angle_error: torch.Tensor, fatal_failure_free: torch.Tensor,
    measured_identifiable: torch.Tensor, optimized_identifiable: torch.Tensor,
    parity_tolerance_a: float = LIGAND_ENDPOINT_PARITY_TOLERANCE_A,
    bond_length_tolerance_a: float = LIGAND_ENDPOINT_BOND_LENGTH_TOLERANCE_A,
    bond_angle_tolerance_rad: float = LIGAND_ENDPOINT_BOND_ANGLE_TOLERANCE_RAD,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shared training/audit decision; ties retain the measured endpoint."""
    legal = (
        finite_ok & chirality_ok & fatal_failure_free
        & torch.isfinite(optimized_rmsd) & torch.isfinite(parity_rmsd)
        & torch.isfinite(bond_length_error)
        & (bond_length_error <= bond_length_tolerance_a)
        & torch.isfinite(bond_angle_error)
        & (bond_angle_error <= bond_angle_tolerance_rad)
    )
    parity_ok = finite_ok & torch.isfinite(parity_rmsd) & (parity_rmsd <= parity_tolerance_a)
    selected = (
        legal & parity_ok & measured_identifiable & optimized_identifiable
        & torch.isfinite(measured_rmsd)
        & (optimized_rmsd + LIGAND_ENDPOINT_STRICT_IMPROVEMENT_A < measured_rmsd)
    )
    return legal, parity_ok, selected


def _require(batch: Mapping[str, object], key: str) -> torch.Tensor:
    if key not in batch or not torch.is_tensor(batch[key]):
        raise KeyError(f"DYNAMIC_V2_BATCH_FIELD_MISSING:{key}")
    return batch[key]  # type: ignore[return-value]


def _hat(v: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(v[..., 0])
    x, y, w = v.unbind(-1)
    return torch.stack((z, -w, y, w, z, -x, -y, x, z), dim=-1).reshape(*v.shape[:-1], 3, 3)


def so3_exp(rotvec: torch.Tensor) -> torch.Tensor:
    """Stable exponential map for spatial/left SO(3) rotation vectors."""

    theta2 = (rotvec * rotvec).sum(-1, keepdim=True)
    theta = torch.sqrt(theta2.clamp_min(1e-16))
    a = torch.where(theta2 > 1e-8, torch.sin(theta) / theta, 1 - theta2 / 6 + theta2 * theta2 / 120)
    b = torch.where(theta2 > 1e-8, (1 - torch.cos(theta)) / theta2.clamp_min(1e-16), 0.5 - theta2 / 24 + theta2 * theta2 / 720)
    k = _hat(rotvec)
    eye = torch.eye(3, dtype=rotvec.dtype, device=rotvec.device).expand(k.shape)
    return eye + a[..., None] * k + b[..., None] * (k @ k)


def so3_log(rotation: torch.Tensor) -> torch.Tensor:
    """Stable principal logarithm; used to construct the continuous FM lift.

    The skew formula loses its axis as theta approaches pi.  In that regime the
    axis is recovered from the symmetric part of R instead of falling back to a
    fixed global direction (which would break equivariance).
    """

    trace = rotation.diagonal(dim1=-2, dim2=-1).sum(-1)
    cos_theta = ((trace - 1) * 0.5).clamp(-1.0, 1.0)
    vee = torch.stack(
        (rotation[..., 2, 1] - rotation[..., 1, 2],
         rotation[..., 0, 2] - rotation[..., 2, 0],
         rotation[..., 1, 0] - rotation[..., 0, 1]), dim=-1,
    )
    # atan2 avoids the infinite acos derivative at identity.  The norm has a
    # well-defined zero subgradient; the selected small-angle branch is linear.
    theta = torch.atan2(0.5 * torch.linalg.vector_norm(vee, dim=-1), cos_theta)
    small = theta.abs() < 1e-5
    regular = theta / (2 * torch.sin(theta).abs().clamp_min(1e-8))
    regular_log = regular[..., None] * vee
    small_log = (0.5 + theta * theta / 12)[..., None] * vee

    result = torch.where(small[..., None], small_log, regular_log)
    near_pi = theta > (math.pi - 1e-4)
    if bool(near_pi.any()):
        flat_rotation = rotation.reshape(-1, 3, 3)
        flat_vee = vee.reshape(-1, 3)
        flat_theta = theta.reshape(-1)
        flat_near_pi = near_pi.reshape(-1)
        selected = flat_rotation[flat_near_pi]
        eye = torch.eye(3, dtype=rotation.dtype, device=rotation.device)
        symmetric = 0.25 * (selected + selected.transpose(-1, -2) + 2 * eye)
        # Its largest diagonal chooses a nonzero column, avoiding eigenvector
        # differentiation through the repeated perpendicular eigenvalues.
        column = symmetric.diagonal(dim1=-2, dim2=-1).argmax(-1)
        axis = symmetric.gather(-1, column[:, None, None].expand(-1, 3, 1)).squeeze(-1)
        axis = axis / torch.linalg.vector_norm(axis, dim=-1, keepdim=True).clamp_min(1e-8)
        alignment = (axis * flat_vee[flat_near_pi]).sum(-1, keepdim=True)
        axis = torch.where(alignment < 0, -axis, axis)
        flat_result = result.reshape(-1, 3).clone()
        flat_result[flat_near_pi] = flat_theta[flat_near_pi, None] * axis
        result = flat_result.reshape(result.shape)
    return result


def _random_haar_so3(n: int, *, device: torch.device, dtype: torch.dtype,
                     generator: torch.Generator | None) -> torch.Tensor:
    q = torch.randn((n, 4), device=device, dtype=dtype, generator=generator)
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-8)
    q = torch.where(q[:, :1] < 0, -q, q)
    w, x, y, z = q.unbind(-1)
    return torch.stack((
        1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w),
        2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w),
        2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y),
    ), dim=-1).reshape(n, 3, 3)


def _packed_kabsch(mobile: torch.Tensor, target: torch.Tensor, ptr: torch.Tensor,
                   valid_atom: torch.Tensor,
                   fallback_rotation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rotations, translations, valid = [], [], []
    for bid, (lo, hi) in enumerate(zip(ptr[:-1].tolist(), ptr[1:].tolist())):
        keep = valid_atom[lo:hi].bool()
        all_x = mobile[lo:hi]
        x, y = all_x[keep], target[lo:hi][keep]
        if x.shape[0] < 1:
            raise ValueError("DYNAMIC_V2_EMPTY_LIGAND")
        xc, yc = x - x.mean(0), y - y.mean(0)
        covariance = xc.transpose(0, 1) @ yc
        u, singular, vh = torch.linalg.svd(covariance)
        identifiable = x.shape[0] >= 3 and bool(singular[1] > 1e-7)
        correction = torch.eye(3, dtype=x.dtype, device=x.device)
        correction[-1, -1] = torch.sign(torch.det(vh.transpose(0, 1) @ u.transpose(0, 1)))
        r = vh.transpose(0, 1) @ correction @ u.transpose(0, 1)
        selected_r = r if identifiable else fallback_rotation[bid]
        rotations.append(selected_r)
        # The decoder centers on all canonical ligand atoms, whereas Kabsch may
        # use a strict valid-atom subset.  Account for that center difference.
        translations.append(
            y.mean(0) - (x.mean(0) - all_x.mean(0)) @ selected_r.transpose(0, 1)
        )
        valid.append(identifiable)
    return torch.stack(rotations), torch.stack(translations), torch.tensor(valid, device=mobile.device)


def _membership_ids(ptr: torch.Tensor) -> torch.Tensor:
    lengths = ptr[1:] - ptr[:-1]
    return torch.repeat_interleave(torch.arange(lengths.numel(), device=ptr.device), lengths)


def apply_packed_ligand_torsions(batch: Mapping[str, object], base: torch.Tensor,
                                 angles: torch.Tensor) -> torch.Tensor:
    xyz = base.clone()
    bonds = _require(batch, "lig_torsion_rotatable_bonds").long()
    group_ptr = _require(batch, "lig_torsion_group_ptr").long()
    groups = _require(batch, "lig_torsion_group_indices").long()
    order = _require(batch, "lig_torsion_apply_order").long()
    valid = _require(batch, "lig_torsion_action_valid").bool()
    if angles.shape != valid.shape or group_ptr.numel() != angles.numel() + 1:
        raise ValueError("DYNAMIC_V2_LIG_TORSION_SHAPE")
    for tid in torch.argsort(order, stable=True).tolist():
        if not bool(valid[tid]):
            continue
        a, b = bonds[tid].tolist()
        lo, hi = int(group_ptr[tid]), int(group_ptr[tid + 1])
        idx = groups[lo:hi]
        axis = xyz[b] - xyz[a]
        norm = torch.linalg.vector_norm(axis)
        if not bool(torch.isfinite(norm)) or float(norm.detach()) <= 1e-8:
            raise ValueError(f"DYNAMIC_V2_LIG_TORSION_DEGENERATE_AXIS:{tid}")
        rotated = rodrigues_rotate(xyz[idx], axis / norm, angles[tid], xyz[a])
        xyz = xyz.index_copy(0, idx, rotated)
    return xyz


def _ligand_endpoint_from_rigid_fit(
    internal: torch.Tensor,
    rotation: torch.Tensor,
    translation: torch.Tensor,
    ptr: torch.Tensor,
) -> torch.Tensor:
    endpoint = internal.clone()
    for bid, (lo, hi) in enumerate(zip(ptr[:-1].tolist(), ptr[1:].tolist())):
        centered = internal[lo:hi] - internal[lo:hi].mean(0)
        endpoint[lo:hi] = centered @ rotation[bid].transpose(0, 1) + translation[bid]
    return endpoint


def _packed_masked_rmsd(
    actual: torch.Tensor,
    expected: torch.Tensor,
    ptr: torch.Tensor,
    valid_atom: torch.Tensor,
) -> torch.Tensor:
    values = []
    for lo, hi in zip(ptr[:-1].tolist(), ptr[1:].tolist()):
        keep = valid_atom[lo:hi].bool()
        if not bool(keep.any()):
            raise ValueError("DYNAMIC_V2_EMPTY_LIGAND_TARGET_MASK")
        delta = actual[lo:hi][keep] - expected[lo:hi][keep]
        values.append(torch.sqrt(delta.square().sum(-1).mean()))
    return torch.stack(values)


def _packed_all_finite(value: torch.Tensor, ptr: torch.Tensor) -> torch.Tensor:
    return torch.stack([
        torch.isfinite(value[lo:hi]).all()
        for lo, hi in zip(ptr[:-1].tolist(), ptr[1:].tolist())
    ])


def _build_ligand_endpoint_target(
    batch: Mapping[str, object],
    targets: Mapping[str, object],
    lig_seed: torch.Tensor,
    target_lig: torch.Tensor,
    lig_tor_mask: torch.Tensor,
    rot0: torch.Tensor,
    *,
    policy: str,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    """Choose one coherent torsion/rotation/translation endpoint per sample."""

    if policy not in LIGAND_ENDPOINT_TARGET_POLICIES:
        raise ValueError(f"DYNAMIC_V2_LIGAND_ENDPOINT_TARGET_POLICY:{policy}")
    lig_ptr = _require(batch, "lig_ptr").long()
    torsion_ptr = _require(batch, "lig_torsion_ptr").long()
    valid_atom = _require(targets, "target_lig_atom_valid").bool()
    measured_delta = torch.where(
        lig_tor_mask,
        _require(targets, "target_lig_torsion_delta_rad").to(lig_seed),
        0,
    )
    measured_internal = apply_packed_ligand_torsions(batch, lig_seed, measured_delta)
    measured_rot, measured_trans, measured_identifiable = _packed_kabsch(
        measured_internal, target_lig, lig_ptr, valid_atom, rot0,
    )
    measured_endpoint = _ligand_endpoint_from_rigid_fit(
        measured_internal, measured_rot, measured_trans, lig_ptr,
    )
    measured_rmsd = _packed_masked_rmsd(
        measured_endpoint, target_lig, lig_ptr, valid_atom,
    )
    selected = torch.zeros_like(measured_identifiable, dtype=torch.bool)
    optimized_rmsd = torch.full_like(measured_rmsd, float("nan"))
    if policy == LEGACY_LIGAND_ENDPOINT_TARGET_POLICY:
        return (
            measured_delta, measured_internal, measured_rot, measured_trans,
            measured_identifiable, selected, measured_rmsd,
            optimized_rmsd, measured_rmsd,
        )

    available = _require(
        targets, "target_lig_endpoint_optimized_available"
    ).bool()
    if tuple(available.shape) != tuple(selected.shape) or not bool(available.all()):
        raise ValueError("DYNAMIC_V2_OPTIMIZED_ENDPOINT_WITNESS_UNAVAILABLE")
    optimized_raw = _require(
        targets, "target_lig_endpoint_optimized_delta_rad"
    ).to(lig_seed)
    if optimized_raw.shape != measured_delta.shape:
        raise ValueError("DYNAMIC_V2_OPTIMIZED_ENDPOINT_TORSION_SHAPE")
    torsion_finite = _packed_all_finite(optimized_raw, torsion_ptr)
    optimized_delta = torch.where(
        lig_tor_mask & torch.isfinite(optimized_raw), optimized_raw, 0,
    )
    optimized_internal = apply_packed_ligand_torsions(
        batch, lig_seed, optimized_delta,
    )
    optimized_rot, optimized_trans, optimized_identifiable = _packed_kabsch(
        optimized_internal, target_lig, lig_ptr, valid_atom, rot0,
    )
    optimized_endpoint = _ligand_endpoint_from_rigid_fit(
        optimized_internal, optimized_rot, optimized_trans, lig_ptr,
    )
    optimized_rmsd = _packed_masked_rmsd(
        optimized_endpoint, target_lig, lig_ptr, valid_atom,
    )
    stored_endpoint = _require(
        targets, "target_lig_endpoint_optimized_atom_pos"
    ).to(lig_seed)
    if stored_endpoint.shape != target_lig.shape:
        raise ValueError("DYNAMIC_V2_OPTIMIZED_ENDPOINT_COORDINATE_SHAPE")
    parity_rmsd = _packed_masked_rmsd(
        optimized_endpoint, stored_endpoint, lig_ptr, valid_atom,
    )
    endpoint_finite = _packed_all_finite(optimized_endpoint, lig_ptr)
    stored_finite = _packed_all_finite(stored_endpoint, lig_ptr)

    chirality_ok = _require(
        targets, "target_lig_endpoint_optimized_chirality_ok"
    ).bool()
    bond_length_error = _require(
        targets, "target_lig_endpoint_optimized_bond_length_error_a"
    ).to(lig_seed)
    bond_angle_error = _require(
        targets, "target_lig_endpoint_optimized_bond_angle_error_rad"
    ).to(lig_seed)
    fatal_failure_free = _require(
        targets, "target_lig_endpoint_optimized_fatal_failure_free"
    ).bool()
    for name, value in (
        ("chirality", chirality_ok),
        ("bond_length", bond_length_error),
        ("bond_angle", bond_angle_error),
        ("failure", fatal_failure_free),
    ):
        if tuple(value.shape) != tuple(selected.shape):
            raise ValueError(f"DYNAMIC_V2_OPTIMIZED_ENDPOINT_METADATA_SHAPE:{name}")

    _, _, selected = select_ligand_endpoint_candidate(
        measured_rmsd, optimized_rmsd, parity_rmsd,
        finite_ok=torsion_finite & endpoint_finite & stored_finite,
        chirality_ok=chirality_ok, bond_length_error=bond_length_error,
        bond_angle_error=bond_angle_error, fatal_failure_free=fatal_failure_free,
        measured_identifiable=measured_identifiable,
        optimized_identifiable=optimized_identifiable,
    )
    torsion_batch = _membership_ids(torsion_ptr)
    ligand_batch = _membership_ids(lig_ptr)
    chosen_delta = torch.where(selected[torsion_batch], optimized_delta, measured_delta)
    chosen_internal = torch.where(
        selected[ligand_batch, None], optimized_internal, measured_internal,
    )
    chosen_rot = torch.where(
        selected[:, None, None], optimized_rot, measured_rot,
    )
    chosen_trans = torch.where(
        selected[:, None], optimized_trans, measured_trans,
    )
    chosen_identifiable = torch.where(
        selected, optimized_identifiable, measured_identifiable,
    )
    chosen_rmsd = torch.where(selected, optimized_rmsd, measured_rmsd)
    return (
        chosen_delta, chosen_internal, chosen_rot, chosen_trans,
        chosen_identifiable, selected, measured_rmsd, optimized_rmsd, chosen_rmsd,
    )


def decode_state_coordinates(batch: Mapping[str, object], *,
                             lig_translation: torch.Tensor, lig_rotation: torch.Tensor,
                             lig_torsion: torch.Tensor,
                             prot_frame_translation: torch.Tensor,
                             prot_frame_rotation: torch.Tensor,
                             prot_chi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    lig_seed = _require(batch, "lig_atom_pos_seed").to(lig_translation)
    lig_ptr = _require(batch, "lig_ptr").long()
    lig_internal = apply_packed_ligand_torsions(batch, lig_seed, lig_torsion)
    lig_xyz = lig_internal.clone()
    for bid, (lo, hi) in enumerate(zip(lig_ptr[:-1].tolist(), lig_ptr[1:].tolist())):
        centered = lig_internal[lo:hi] - lig_internal[lo:hi].mean(0)
        lig_xyz[lo:hi] = centered @ lig_rotation[bid].transpose(0, 1) + lig_translation[bid]

    apo = _require(batch, "prot_atom_pos_apo").to(prot_frame_translation)
    atom_res = _require(batch, "prot_atom_res_index").long()
    apo_res = _require(batch, "prot_res_frame_apo_t").to(apo)
    physical = _require(batch, "prot_res_frame_input_valid").bool()
    action = _require(batch, "prot_res_frame_action_valid").bool()
    if bool((action & ~physical).any()):
        raise ValueError("DYNAMIC_V2_FRAME_ACTION_EXCEEDS_INPUT_VALID")
    prot_xyz = apo.clone()
    r = so3_exp(prot_frame_rotation)
    for rid in range(apo_res.shape[0]):
        if not bool(physical[rid]):
            continue
        mask = atom_res == rid
        local = apo[mask] - apo_res[rid]
        prot_xyz[mask] = local @ r[rid].transpose(0, 1) + apo_res[rid] + prot_frame_translation[rid]

    # PT chi is a canonical dihedral increase. The coordinate primitive uses
    # a positive right-handed Rodrigues angle, hence the one explicit minus.
    prot_xyz = apply_protein_chi_delta(
        prot_xyz, -prot_chi,
        _require(batch, "prot_chi_axis").long(),
        _require(batch, "prot_chi_group_index").long(),
        _require(batch, "prot_chi_group_ptr").long(),
        chi_mask=_require(batch, "prot_chi_action_valid").bool(),
    )
    return lig_xyz, prot_xyz


def _expand_sample(value: torch.Tensor, batch_index: torch.Tensor) -> torch.Tensor:
    return value[batch_index]


def _sample_pocket_initial_pose(batch: Mapping[str, object], pocket_res_mask: torch.Tensor,
                                *, generator: torch.Generator | None,
                                pose_noise_std_a: float,
                                pose_noise_max_a: float,
                                initial_center: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    seed = _require(batch, "lig_atom_pos_seed")
    if pose_noise_std_a < 0 or pose_noise_max_a <= 0:
        raise ValueError("DYNAMIC_V2_INITIAL_POSE_NOISE_INVALID")
    device, dtype = seed.device, seed.dtype
    res_batch = _require(batch, "res_batch").long()
    batch_n = int(_require(batch, "lig_ptr").numel() - 1)
    centers = torch.zeros((batch_n, 3), device=device, dtype=dtype)
    res_pos = _require(batch, "prot_res_pos").to(seed)
    for bid in range(batch_n):
        mask = (res_batch == bid) & pocket_res_mask.bool()
        if not bool(mask.any()):
            raise ValueError(f"DYNAMIC_V2_EMPTY_POCKET:{bid}")
        centers[bid] = res_pos[mask].mean(0)
    if initial_center is not None:
        if initial_center.shape != centers.shape or not torch.isfinite(initial_center).all():
            raise ValueError("DYNAMIC_V2_INITIAL_CENTER_INVALID")
        centers = initial_center.to(centers)
    noise = torch.randn((batch_n, 3), device=device, dtype=dtype, generator=generator) * pose_noise_std_a
    rejected = torch.linalg.vector_norm(noise, dim=-1) > pose_noise_max_a
    while bool(rejected.any()):
        noise[rejected] = torch.randn(
            (int(rejected.sum()), 3), device=device, dtype=dtype, generator=generator
        ) * pose_noise_std_a
        rejected = torch.linalg.vector_norm(noise, dim=-1) > pose_noise_max_a
    return centers + noise, _random_haar_so3(
        batch_n, device=device, dtype=dtype, generator=generator
    )


def build_inference_state(batch: Mapping[str, object], pocket_res_mask: torch.Tensor,
                          *, generator: torch.Generator | None = None,
                          pose_noise_std_a: float = 2.0,
                          pose_noise_max_a: float = 6.0,
                          initial_center: torch.Tensor | None = None) -> DynamicV2State:
    """Standalone q0 from INPUT plus an externally supplied pocket only."""

    trans, rotation = _sample_pocket_initial_pose(
        batch, pocket_res_mask, generator=generator,
        pose_noise_std_a=pose_noise_std_a, pose_noise_max_a=pose_noise_max_a,
        initial_center=initial_center,
    )
    seed = _require(batch, "lig_atom_pos_seed")
    lig_torsion = seed.new_zeros(_require(batch, "lig_torsion_action_valid").shape)
    frame_translation = seed.new_zeros((_require(batch, "res_batch").numel(), 3))
    frame_rotation = torch.zeros_like(frame_translation)
    chi = seed.new_zeros(_require(batch, "prot_chi_action_valid").shape)
    lig_xyz, prot_xyz = decode_state_coordinates(
        batch, lig_translation=trans, lig_rotation=rotation,
        lig_torsion=lig_torsion, prot_frame_translation=frame_translation,
        prot_frame_rotation=frame_rotation, prot_chi=chi,
    )
    return DynamicV2State(
        seed.new_zeros((trans.shape[0],)), trans, rotation, lig_torsion,
        frame_translation, frame_rotation, chi, lig_xyz, prot_xyz,
        frame_translation, frame_rotation,
    )


def build_true_pocket_training_mask(batch: Mapping[str, object],
                                    targets: Mapping[str, object],
                                    cutoff_a: float = 8.0) -> torch.Tensor:
    """Target-derived pocket curriculum input, legal only for training/eval.

    Inference must pass a Trunk- or user-provided mask and must never call this
    function.  The mask is residue context, not a learned move/not-move label.
    """

    lig = _require(targets, "target_lig_atom_pos_holo_apo")
    prot = _require(targets, "target_prot_atom_pos_holo_aligned").to(lig)
    lig_valid = _require(targets, "target_lig_atom_valid").bool()
    prot_valid = _require(targets, "target_prot_atom_valid").bool()
    lig_batch = _require(batch, "lig_batch").long()
    atom_batch = _require(batch, "prot_atom_batch").long()
    atom_res = _require(batch, "prot_atom_res_index").long()
    res_n = int(_require(batch, "res_batch").numel())
    pocket = torch.zeros(res_n, dtype=torch.bool, device=lig.device)
    for bid in torch.unique(lig_batch).tolist():
        li = (lig_batch == bid) & lig_valid
        pi = (atom_batch == bid) & prot_valid
        if not bool(li.any()) or not bool(pi.any()):
            raise ValueError(f"DYNAMIC_V2_TRUE_POCKET_TARGET_UNAVAILABLE:{bid}")
        contact_atom = (torch.cdist(lig[li], prot[pi]) <= float(cutoff_a)).any(0)
        if not bool(contact_atom.any()):
            raise ValueError(f"DYNAMIC_V2_TRUE_POCKET_EMPTY:{bid}")
        pocket[atom_res[pi][contact_atom]] = True
    if not bool(pocket.any()):
        raise ValueError("DYNAMIC_V2_TRUE_POCKET_EMPTY")
    return pocket


def _fill_unsupervised_frame_context(
    batch: Mapping[str, object],
    translation: torch.Tensor,
    rotation: torch.Tensor,
    supervised_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Interpolate context motion across target-missing peptide residues.

    Missing holo frames remain excluded from every supervised loss.  This fill
    is used only to construct a continuous q_t context, so one missing residue
    is not left at apo while its covalently connected neighbours move toward
    holo.  Authoritative PT peptide adjacency defines each path.
    """

    action = _require(batch, "prot_res_frame_action_valid").bool()
    pairs = _require(batch, "prot_peptide_res_pair_index").long()
    n_res = int(action.numel())
    if translation.shape != (n_res, 3) or rotation.shape != (n_res, 3):
        raise ValueError("DYNAMIC_V2_FRAME_CONTEXT_SHAPE")
    if supervised_mask.shape != action.shape:
        raise ValueError("DYNAMIC_V2_FRAME_CONTEXT_MASK_SHAPE")

    # Topology and validity are discrete metadata.  Building the small path
    # map on CPU avoids introducing an n_res^2 GPU tensor or a new PT sidecar.
    action_cpu = action.detach().cpu().tolist()
    supervised_cpu = supervised_mask.detach().cpu().tolist()
    adjacency: list[list[int]] = [[] for _ in range(n_res)]
    for left, right in pairs.detach().cpu().transpose(0, 1).tolist():
        left, right = int(left), int(right)
        if not (0 <= left < n_res and 0 <= right < n_res):
            raise ValueError("DYNAMIC_V2_PEPTIDE_RESIDUE_RANGE")
        if action_cpu[left] and action_cpu[right]:
            adjacency[left].append(right)
            adjacency[right].append(left)
    if any(len(neighbours) > 2 for neighbours in adjacency):
        raise ValueError("DYNAMIC_V2_PEPTIDE_PATH_BRANCH")

    filled_translation = translation.clone()
    filled_rotation = rotation.clone()
    centers = _require(batch, "prot_res_frame_apo_t").to(translation)
    rotations = so3_exp(rotation)

    def transported_displacement(source: int, node: int) -> torch.Tensor:
        # Decoder translations are displacements of different CA pivots,
        # not the affine translation b in x' = R x + b. Transfer the entire
        # rigid motion to the receiving pivot before blending displacements.
        offset = centers[node] - centers[source]
        return translation[source] + rotations[source] @ offset - offset

    visited: set[int] = set()
    for seed in range(n_res):
        if seed in visited or not action_cpu[seed]:
            continue
        component: list[int] = []
        stack = [seed]
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            component.append(node)
            stack.extend(neighbour for neighbour in adjacency[node]
                         if neighbour not in visited)

        endpoints = [node for node in component if len(adjacency[node]) <= 1]
        start = min(endpoints) if endpoints else min(component)
        ordered: list[int] = []
        previous = -1
        current = start
        while current >= 0 and current not in ordered:
            ordered.append(current)
            following = [node for node in adjacency[current] if node != previous]
            previous, current = current, (following[0] if following else -1)
        if len(ordered) != len(component):
            raise ValueError("DYNAMIC_V2_PEPTIDE_PATH_ORDER")

        known = [position for position, node in enumerate(ordered)
                 if supervised_cpu[node]]
        if not known:
            continue
        for position, node in enumerate(ordered):
            if supervised_cpu[node]:
                continue
            left_positions = [value for value in known if value < position]
            right_positions = [value for value in known if value > position]
            if left_positions and right_positions:
                left_pos, right_pos = left_positions[-1], right_positions[0]
                left, right = ordered[left_pos], ordered[right_pos]
                alpha = (position - left_pos) / float(right_pos - left_pos)
                filled_translation[node] = (
                    (1.0 - alpha) * transported_displacement(left, node)
                    + alpha * transported_displacement(right, node)
                )
                left_r = so3_exp(rotation[left])
                right_r = so3_exp(rotation[right])
                relative = so3_log(right_r @ left_r.transpose(-1, -2))
                filled_rotation[node] = so3_log(
                    so3_exp(relative * alpha) @ left_r
                )
            else:
                source_pos = left_positions[-1] if left_positions else right_positions[0]
                source = ordered[source_pos]
                filled_translation[node] = transported_displacement(source, node)
                filled_rotation[node] = rotation[source]
    return filled_translation, filled_rotation


def _frame_constraint_atom_pairs(batch: Mapping[str, object]) -> torch.Tensor:
    """Return unique authoritative inter-residue covalent atom pairs.

    PT peptide pairs are included explicitly and the remaining pairs come from
    the authoritative protein atom bond graph.  Generic spatial proximity is
    never promoted to a covalent constraint.
    """

    peptide = _require(batch, "prot_peptide_atom_pair_index").long()
    bonds = _require(batch, "prot_atom_bond_index").long()
    atom_res = _require(batch, "prot_atom_res_index").long()
    atom_n = int(atom_res.numel())
    for name, pairs in (("PEPTIDE", peptide), ("BOND", bonds)):
        if pairs.ndim != 2 or pairs.shape[0] != 2:
            raise ValueError(f"DYNAMIC_V2_{name}_ATOM_PAIR_SHAPE")
        if pairs.numel() and (int(pairs.min()) < 0 or int(pairs.max()) >= atom_n):
            raise ValueError(f"DYNAMIC_V2_{name}_ATOM_PAIR_RANGE")
    inter = bonds[:, atom_res[bonds[0]] != atom_res[bonds[1]]]
    combined = torch.cat((peptide, inter), dim=1)
    if not combined.numel():
        return combined
    canonical = torch.sort(combined, dim=0).values
    key = canonical[0] * atom_n + canonical[1]
    order = torch.argsort(key, stable=True)
    canonical, key = canonical[:, order], key[order]
    keep = torch.ones_like(key, dtype=torch.bool)
    keep[1:] = key[1:] != key[:-1]
    pairs = canonical[:, keep]
    atom_batch = _require(batch, "prot_atom_batch").long()
    if bool((atom_batch[pairs[0]] != atom_batch[pairs[1]]).any()):
        raise ValueError("DYNAMIC_V2_COVALENT_PAIR_CROSSES_SAMPLE")
    return pairs


def _constraint_residue_adjacency(batch: Mapping[str, object]) -> list[list[int]]:
    n_res = int(_require(batch, "res_batch").numel())
    atom_res = _require(batch, "prot_atom_res_index").long()
    pairs = _frame_constraint_atom_pairs(batch)
    adjacency: list[set[int]] = [set() for _ in range(n_res)]
    for left, right in atom_res[pairs].detach().cpu().transpose(0, 1).tolist():
        left, right = int(left), int(right)
        if left != right:
            adjacency[left].add(right)
            adjacency[right].add(left)
    return [sorted(values) for values in adjacency]


def _complete_dependent_frame_context(
    batch: Mapping[str, object],
    translation: torch.Tensor,
    rotation: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive non-action frame-valid states from nearest independent frames.

    The network still owns only ``action_valid`` residues.  A frame-valid
    disulfide/crosslink residue is a deterministic dependent state, not a new
    learned DOF and not an apo-fixed obstacle.  All information used here is
    INPUT topology plus the current independently predicted state.
    """

    physical = _require(batch, "prot_res_frame_input_valid").bool()
    action = _require(batch, "prot_res_frame_action_valid").bool()
    n_res = int(physical.numel())
    if translation.shape != (n_res, 3) or rotation.shape != (n_res, 3):
        raise ValueError("DYNAMIC_V2_DEPENDENT_FRAME_SHAPE")
    if bool((action & ~physical).any()):
        raise ValueError("DYNAMIC_V2_FRAME_ACTION_EXCEEDS_INPUT_VALID")

    adjacency = _constraint_residue_adjacency(batch)
    physical_cpu = physical.detach().cpu().tolist()
    action_cpu = action.detach().cpu().tolist()
    centers = _require(batch, "prot_res_frame_apo_t").to(translation)
    source_rotation = so3_exp(rotation)
    completed_translation = translation.clone()
    completed_rotation = rotation.clone()

    for follower in range(n_res):
        if not physical_cpu[follower] or action_cpu[follower]:
            continue
        visited = {follower}
        frontier = [follower]
        source = None
        while frontier and source is None:
            candidates: list[int] = []
            following: list[int] = []
            for node in frontier:
                for neighbour in adjacency[node]:
                    if neighbour in visited or not physical_cpu[neighbour]:
                        continue
                    visited.add(neighbour)
                    following.append(neighbour)
                    if action_cpu[neighbour]:
                        candidates.append(neighbour)
            if candidates:
                source = min(candidates)
            frontier = sorted(set(following))
        if source is None:
            completed_translation[follower] = 0
            completed_rotation[follower] = 0
            continue
        offset = centers[follower] - centers[source]
        completed_translation[follower] = (
            translation[source] + source_rotation[source] @ offset - offset
        )
        completed_rotation[follower] = rotation[source]
    return completed_translation, completed_rotation


def _frame_constraint_points(batch, translation, rotation):
    pairs = _frame_constraint_atom_pairs(batch)
    residues = _require(batch, "prot_atom_res_index").long()[pairs]
    centers = _require(batch, "prot_res_frame_apo_t").to(translation)
    apo = _require(batch, "prot_atom_pos_apo").to(translation)
    physical = _require(batch, "prot_res_frame_input_valid").bool()
    tr = torch.where(physical[:, None], translation, 0.)
    rot = torch.where(physical[:, None], rotation, 0.)
    r = so3_exp(rot)
    points = (torch.einsum("...ij,...j->...i", r[residues], apo[pairs] - centers[residues])
              + centers[residues] + tr[residues])
    return points, residues, pairs


def _peptide_frame_points(batch, translation, rotation):
    pairs = _require(batch, "prot_peptide_atom_pair_index").long()
    residues = _require(batch, "prot_atom_res_index").long()[pairs]
    centers = _require(batch, "prot_res_frame_apo_t").to(translation)
    apo = _require(batch, "prot_atom_pos_apo").to(translation)
    physical = _require(batch, "prot_res_frame_input_valid").bool()
    tr = torch.where(physical[:, None], translation, 0.)
    rot = torch.where(physical[:, None], rotation, 0.)
    r = so3_exp(rot)
    points = (torch.einsum("...ij,...j->...i", r[residues], apo[pairs] - centers[residues])
              + centers[residues] + tr[residues])
    return points, residues


def _project_frames(batch, translation, rotation, desired, movable, *, rotate=True):
    """Newton distance constraints with a matrix-free conjugate-gradient solve.

    Coupled corrections propagate across a whole chain instead of one residue
    per damped sweep. A finite result is returned only after a residual check.
    No dense residue/edge matrix or external force field is constructed.
    """
    # The small geometric solve needs more precision than the neural network:
    # float32 SO(3) retractions/line-search residuals stalled around 2.5e-4 A
    # on real 1a69, while the same problem converged in float64. Promote only
    # geometry, retaining the model/PT dtype and autograd links on return.
    if translation.dtype != torch.float64:
        geometry = dict(batch)
        for key in ("prot_atom_pos_apo", "prot_res_frame_apo_t"):
            geometry[key] = _require(batch, key).double()
        tr, rot = _project_frames(geometry, translation.double(), rotation.double(),
                                 desired.double(), movable, rotate=rotate)
        return tr.to(translation), rot.to(rotation)
    points, residues, pairs = _frame_constraint_points(batch, translation, rotation)
    if not desired.numel():
        return translation, rotation
    left, right = residues
    weights = movable.to(translation)
    centers = _require(batch, "prot_res_frame_apo_t").to(translation)
    apo = _require(batch, "prot_atom_pos_apo").to(translation)
    fallback = apo[pairs[1]] - apo[pairs[0]]
    fallback = torch.einsum("nij,nj->ni", so3_exp(rotation)[left], fallback)
    fallback = fallback / fallback.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    current_tr, current_rot = translation, rotation
    # Scale angular corrections by each residue's atom radius, so the local
    # least-norm solve compares induced atom displacement with translation.
    atom_res = _require(batch, "prot_atom_res_index").long()
    radius2 = torch.zeros_like(weights).index_add(
        0, atom_res, (apo - centers[atom_res]).square().sum(-1))
    count = torch.zeros_like(weights).index_add(0, atom_res, torch.ones_like(atom_res, dtype=translation.dtype))
    angular_weight = weights / (radius2 / count.clamp_min(1)).clamp_min(1.) if rotate else torch.zeros_like(weights)

    def vectors(tr, rot):
        arms = torch.einsum("...ij,...j->...i", so3_exp(rot)[residues], apo[pairs] - centers[residues])
        xyz = arms + centers[residues] + tr[residues]
        return xyz[1] - xyz[0], arms
    tolerance = 1e-8 if translation.dtype == torch.float64 else 1e-4
    for _ in range(256):
        vector, arms = vectors(current_tr, current_rot)
        squared = vector.square().sum(-1)
        length = squared.clamp_min(1e-16).sqrt()
        direction = torch.where((squared > 1e-16)[:, None], vector / length[:, None], fallback)
        residual = length - desired
        if bool(torch.isfinite(residual).all()) and float(residual.detach().abs().max()) <= tolerance:
            return current_tr, current_rot
        left_angular = -torch.linalg.cross(arms[0], direction)
        right_angular = torch.linalg.cross(arms[1], direction)

        def transpose_jacobian(value):
            edge = value[:, None] * direction
            tr = (torch.zeros_like(translation).index_add(0, right, edge)
                  .index_add(0, left, -edge)) * weights[:, None]
            rot = (torch.zeros_like(translation).index_add(0, right, value[:, None] * right_angular)
                   .index_add(0, left, value[:, None] * left_angular)) * angular_weight[:, None]
            return tr, rot

        def jacobian(delta):
            tr, rot = delta
            return (((tr[right] - tr[left]) * direction).sum(-1)
                    + (rot[left] * left_angular).sum(-1)
                    + (rot[right] * right_angular).sum(-1))

        def normal_matrix(value):
            return jacobian(transpose_jacobian(value))

        solution = torch.zeros_like(residual)
        remainder = residual
        search = remainder
        squared_error = (remainder * remainder).sum()
        cg_goal = max(float(squared_error.detach()) * 1e-12, tolerance ** 2 * .01)
        for _ in range(min(2 * desired.numel() + 1, 1024)):
            product = normal_matrix(search)
            denominator = (search * product).sum()
            if not bool(torch.isfinite(denominator)) or float(denominator.detach()) <= 1e-30:
                break
            alpha = squared_error / denominator
            solution = solution + alpha * search
            remainder = remainder - alpha * product
            next_error = (remainder * remainder).sum()
            if float(next_error.detach()) <= cg_goal:
                break
            search = remainder + (next_error / squared_error) * search
            squared_error = next_error
        correction = transpose_jacobian(solution)
        # A full Newton step can overshoot short bonds by several Angstroms.
        # Backtrack on the actual nonlinear residual (Armijo decrease).
        # Keep the same constraints and length tolerance; stop as soon as met.
        error_before = residual.square().sum()
        descent = (residual * jacobian(correction)).sum()
        if not bool(torch.isfinite(descent)) or float(descent.detach()) <= 0:
            break
        step_size = 1.0
        accepted = False
        for _ in range(16):
            candidate_tr = current_tr - step_size * correction[0]
            candidate_rot = (so3_log(so3_exp(-step_size * correction[1]) @ so3_exp(current_rot))
                             if rotate else current_rot)
            candidate_error = (vectors(candidate_tr, candidate_rot)[0].norm(dim=-1) - desired).square().sum()
            if bool(torch.isfinite(candidate_error)) and bool(
                candidate_error <= error_before - 2e-4 * step_size * descent
            ):
                current_tr, current_rot = candidate_tr, candidate_rot
                accepted = True
                break
            step_size *= .5
        if not accepted:
            break
    final_error = (vectors(current_tr, current_rot)[0].norm(dim=-1) - desired).abs()
    if bool(torch.isfinite(final_error).all()) and float(final_error.detach().max()) <= tolerance:
        return current_tr, current_rot
    worst = int(torch.nan_to_num(final_error.detach(), nan=float('inf')).argmax())
    raise RuntimeError(
        f"DYNAMIC_V2_COVALENT_PROJECTION_NOT_CONVERGED:"
        f"atoms={pairs[:, worst].tolist()}:residual_a={float(final_error[worst].detach())}:"
        f"tolerance_a={tolerance}:residues={residues[:, worst].tolist()}:"
        f"movable={movable[residues[:, worst]].tolist()}:"
        f"desired_a={float(desired[worst].detach())}:dtype={translation.dtype}"
    )


def _project_frame_translations(batch, translation, rotation, desired, movable):
    """Translation-only diagnostic used to isolate fixed-rotation feasibility."""
    return _project_frames(batch, translation, rotation, desired, movable, rotate=False)[0]


def _constrain_independent_frames(batch, translation, rotation):
    """Decode independent frame variables into physical frame coordinates."""
    translation, rotation = _complete_dependent_frame_context(batch, translation, rotation)
    zero = torch.zeros_like(translation)
    points, _, _ = _frame_constraint_points(batch, zero, zero)
    translation, rotation = _project_frames(
        batch, translation, rotation, (points[1] - points[0]).norm(dim=-1),
        _require(batch, "prot_res_frame_input_valid").bool(),
    )
    return translation, rotation


def protein_covalent_constraint_metrics(
    batch: Mapping[str, object], translation: torch.Tensor, rotation: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Return INPUT-length residuals for diagnostics without changing state."""

    zero = torch.zeros_like(translation)
    start, _, _ = _frame_constraint_points(batch, zero, zero)
    current, _, _ = _frame_constraint_points(batch, translation, rotation)
    reference = (start[1] - start[0]).norm(dim=-1)
    actual = (current[1] - current[0]).norm(dim=-1)
    error = (actual - reference).abs()
    return {"reference_length": reference, "actual_length": actual, "absolute_error": error}


def _protein_frame_path(batch, endpoint_tr, endpoint_rot, supervised, time):
    """Return constrained frame q_t, exact derivative, and reachable q_1.

    Diagnostic derivative of the decoded physical path. Training predicts
    independent-variable velocities; coordinate motion is their decoder image.
    """
    action = _require(batch, "prot_res_frame_action_valid").bool()
    if supervised.shape != action.shape:
        raise ValueError("DYNAMIC_V2_FRAME_SUPERVISION_MASK_SHAPE")
    res_batch = _require(batch, "res_batch").long()

    def path(t):
        tr = t[res_batch, None] * torch.where(action[:, None], endpoint_tr, 0.)
        rot = t[res_batch, None] * torch.where(action[:, None], endpoint_rot, 0.)
        return _constrain_independent_frames(batch, tr, rot)

    def path_with_rotation_matrix(t):
        tr, rotvec = path(t)
        return tr, so3_exp(rotvec)

    # The integrator applies protein rotation velocity by left multiplication,
    # exp(dt * omega) @ R.  Therefore the teacher must be the spatial angular
    # velocity vee(dR/dt @ R^T), not the chart derivative d(rotvec)/dt.  The
    # two also agree along exp(t * fixed_axis_rotvec); this conversion alone
    # is not evidence of a defect in that fixed-axis teacher.
    (tr_t, rotation_t), (tr_velocity, rotation_derivative) = (
        torch.autograd.functional.jvp(
            path_with_rotation_matrix,
            time,
            torch.ones_like(time),
            create_graph=False,
        )
    )
    angular_matrix = rotation_derivative @ rotation_t.transpose(-1, -2)
    angular_matrix = 0.5 * (angular_matrix - angular_matrix.transpose(-1, -2))
    rot_velocity = torch.stack(
        (
            angular_matrix[..., 2, 1],
            angular_matrix[..., 0, 2],
            angular_matrix[..., 1, 0],
        ),
        dim=-1,
    )
    rot_t = so3_log(rotation_t)
    end_tr, end_rot = path(torch.ones_like(time))
    return tuple(value.detach() for value in (
        tr_t, rot_t, tr_velocity, rot_velocity, end_tr, end_rot,
    ))


def sample_fm_training_time(batch_n: int, *, device: torch.device,
                            dtype: torch.dtype,
                            generator: torch.Generator | None,
                            policy: str) -> torch.Tensor:
    """Draw one sample time per complex from an explicit training measure."""

    if batch_n < 1:
        raise ValueError("DYNAMIC_V2_TIME_BATCH_EMPTY")
    u = torch.rand((batch_n,), device=device, dtype=dtype, generator=generator)
    if policy == "uniform_v1":
        return u
    if policy != "startup_mixture_v1":
        raise ValueError(f"DYNAMIC_V2_TIME_SAMPLING_POLICY_UNKNOWN:{policy}")
    # One draw implements 25% exact apo boundary, 25% near-start and 50%
    # full-path coverage.  This intentionally reweights the FM regression
    # measure without changing q0, q1, the conditional path or its teacher.
    exact = u < 0.25
    near = (u >= 0.25) & (u < 0.50)
    result = torch.where(near, (u - 0.25) * 0.20, (u - 0.50) * 2.0)
    return torch.where(exact, torch.zeros_like(result), result).clamp_(0.0, 1.0)


PROTEIN_SOURCE_NOISE = {
    "translation_std_a": 0.25,
    "translation_max_a": 0.75,
    "rotation_std_rad": 0.10,
    "rotation_max_rad": 0.30,
    "chi_std_rad": 0.20,
    "chi_max_rad": 0.60,
}


def _sample_protein_source(batch, *, generator, policy, exact_samples):
    """INPUT-only source; exact_samples selects the explicit apo curriculum."""
    reference = _require(batch, "lig_atom_pos_seed")
    action = _require(batch, "prot_res_frame_action_valid").bool()
    chi_action = _require(batch, "prot_chi_action_valid").bool()
    tr = reference.new_zeros((action.numel(), 3))
    rot = torch.zeros_like(tr)
    chi = reference.new_zeros(chi_action.shape)
    if policy == "exact_apo":
        return tr, rot, chi
    if policy != "apo_near_v1":
        raise ValueError(f"DYNAMIC_V2_PROTEIN_SOURCE_POLICY:{policy}")

    def vector_noise(std, cap):
        value = torch.randn(tr.shape, device=tr.device, dtype=tr.dtype,
                            generator=generator) * std
        value = value * (cap / value.norm(dim=-1, keepdim=True).clamp_min(cap))
        # Sampling in the apo frame makes the same seeded draw covariant
        # under a common rigid transform, not just isotropic in distribution.
        return torch.einsum("nij,nj->ni", _require(batch, "prot_res_frame_apo_R").to(tr), value)

    tr = vector_noise(PROTEIN_SOURCE_NOISE["translation_std_a"], PROTEIN_SOURCE_NOISE["translation_max_a"])
    rot = vector_noise(PROTEIN_SOURCE_NOISE["rotation_std_rad"], PROTEIN_SOURCE_NOISE["rotation_max_rad"])
    chi = (torch.randn(chi.shape, device=chi.device, dtype=chi.dtype,
                       generator=generator) * PROTEIN_SOURCE_NOISE["chi_std_rad"]
           ).clamp(-PROTEIN_SOURCE_NOISE["chi_max_rad"], PROTEIN_SOURCE_NOISE["chi_max_rad"])
    move_frame = action & ~exact_samples[_require(batch, "res_batch").long()]
    move_chi = chi_action & ~exact_samples[_require(batch, "chi_batch").long()]
    return (torch.where(move_frame[:, None], tr, 0),
            torch.where(move_frame[:, None], rot, 0), torch.where(move_chi, chi, 0))


def build_fm_training_state(batch: Mapping[str, object], targets: Mapping[str, object],
                              pocket_res_mask: torch.Tensor, *,
                              generator: torch.Generator | None = None,
                              initial_center: torch.Tensor | None = None,
                              pose_noise_std_a: float = 2.0,
                              pose_noise_max_a: float = 6.0,
                              time: float | None = None,
                              time_sampling_policy: str = "uniform_v1",
                              protein_source_policy: str = "exact_apo",
                              ligand_endpoint_target_policy: str = LEGACY_LIGAND_ENDPOINT_TARGET_POLICY,
                              ) -> tuple[DynamicV2State, DynamicV2Targets]:
    """Build q0, reachable q1 and q_t without using target data for routing."""

    lig_seed = _require(batch, "lig_atom_pos_seed")
    device, dtype = lig_seed.device, lig_seed.dtype
    lig_ptr, lig_batch = _require(batch, "lig_ptr").long(), _require(batch, "lig_batch").long()
    res_batch = _require(batch, "res_batch").long()
    batch_n = int(lig_ptr.numel() - 1)
    if pocket_res_mask.shape != res_batch.shape or not bool(pocket_res_mask.bool().any()):
        raise ValueError("DYNAMIC_V2_POCKET_MASK_INVALID")

    trans0, rot0 = _sample_pocket_initial_pose(
        batch, pocket_res_mask, generator=generator,
        pose_noise_std_a=pose_noise_std_a, pose_noise_max_a=pose_noise_max_a,
        initial_center=initial_center,
    )

    lig_tor_mask = _require(batch, "lig_torsion_action_valid").bool() & _require(targets, "target_lig_torsion_valid").bool()
    target_lig = _require(targets, "target_lig_atom_pos_holo_apo").to(lig_seed)
    (
        lig_tor1, reachable_internal, rot1, trans1, rotation_mask,
        optimized_selected, measured_endpoint_rmsd, optimized_endpoint_rmsd,
        chosen_endpoint_rmsd,
    ) = _build_ligand_endpoint_target(
        batch, targets, lig_seed, target_lig, lig_tor_mask, rot0,
        policy=ligand_endpoint_target_policy,
    )
    omega = so3_log(rot1 @ rot0.transpose(-1, -2))

    frame_mask = _require(batch, "prot_res_frame_action_valid").bool() & _require(targets, "target_res_frame_valid").bool()
    frame_tr1 = torch.where(frame_mask[:, None], _require(targets, "target_res_frame_delta_trans").to(lig_seed), 0)
    frame_rot1 = torch.where(frame_mask[:, None], _require(targets, "target_res_frame_delta_rotvec").to(lig_seed), 0)
    frame_tr1, frame_rot1 = _fill_unsupervised_frame_context(
        batch, frame_tr1, frame_rot1, frame_mask,
    )
    chi_mask = _require(batch, "prot_chi_action_valid").bool() & _require(targets, "target_chi_valid").bool()
    chi1 = torch.where(chi_mask, _require(targets, "target_chi_delta_rad").to(lig_seed), 0)

    if time is not None and not 0 <= time <= 1:
        raise ValueError("DYNAMIC_V2_TIME_OUT_OF_RANGE")
    t = (sample_fm_training_time(
        batch_n, device=device, dtype=dtype, generator=generator,
        policy=time_sampling_policy,
    ) if time is None else torch.full((batch_n,), time, device=device, dtype=dtype))
    trans_t = trans0 + t[:, None] * (trans1 - trans0)
    rot_t = so3_exp(t[:, None] * omega) @ rot0
    torsion_ptr = _require(batch, "lig_torsion_ptr").long()
    torsion_batch = torch.repeat_interleave(
        torch.arange(batch_n, device=device), torsion_ptr[1:] - torsion_ptr[:-1]
    )
    lig_tor_t = _expand_sample(t, torsion_batch) * lig_tor1
    chi_t = _expand_sample(t, _require(batch, "chi_batch").long())
    # Exact t=0 is an explicit inference-start curriculum. Positive-time
    # training uses a target-independent nearby source, never supplied to the
    # network separately (otherwise endpoint inversion would be restored).
    tr0, frame_rot0, chi0 = _sample_protein_source(
        batch, generator=generator, policy=protein_source_policy,
        exact_samples=(t == 0),
    )
    frame_tr_velocity = frame_tr1 - tr0
    frame_rotation0 = so3_exp(frame_rot0)
    frame_rot_velocity = (frame_rot1 if protein_source_policy == "exact_apo" else
                          so3_log(so3_exp(frame_rot1) @ frame_rotation0.transpose(-1, -2)))
    raw_tr_t = tr0 + t[res_batch, None] * frame_tr_velocity
    raw_rot_t = (t[res_batch, None] * frame_rot1 if protein_source_policy == "exact_apo" else
                 so3_log(so3_exp(t[res_batch, None] * frame_rot_velocity) @ frame_rotation0))
    frame_tr_t, frame_rot_t = _constrain_independent_frames(batch, raw_tr_t, raw_rot_t)
    frame_tr_reachable, frame_rot_reachable = _constrain_independent_frames(
        batch, frame_tr1, frame_rot1)
    # Keep the chosen labelled-coordinate endpoint. Re-wrapping by a pi
    # supervision period here can permute atoms at t=1 relative to that endpoint.
    chi_velocity = chi1 - chi0
    prot_chi_t = chi0 + chi_t * chi_velocity
    lig_xyz, prot_xyz = decode_state_coordinates(
        batch, lig_translation=trans_t, lig_rotation=rot_t, lig_torsion=lig_tor_t,
        prot_frame_translation=frame_tr_t, prot_frame_rotation=frame_rot_t, prot_chi=prot_chi_t,
    )
    reachable_lig, reachable_prot = decode_state_coordinates(
        batch, lig_translation=trans1, lig_rotation=rot1, lig_torsion=lig_tor1,
        prot_frame_translation=frame_tr_reachable, prot_frame_rotation=frame_rot_reachable, prot_chi=chi1,
    )
    state = DynamicV2State(t, trans_t, rot_t, lig_tor_t, frame_tr_t, frame_rot_t,
                          prot_chi_t, lig_xyz, prot_xyz, raw_tr_t, raw_rot_t)
    velocity = DynamicV2Targets(
        trans1 - trans0, omega, lig_tor1, frame_tr_velocity, frame_rot_velocity, chi_velocity,
        lig_tor_mask, rotation_mask, frame_mask, chi_mask, reachable_lig, reachable_prot,
        optimized_selected, measured_endpoint_rmsd, optimized_endpoint_rmsd,
        chosen_endpoint_rmsd,
    )
    return state, velocity


def integrate_state(batch: Mapping[str, object], state: DynamicV2State,
                    velocity: DynamicV2Output, dt: float | torch.Tensor) -> DynamicV2State:
    """One Lie-Euler step; angular lifts remain continuous and unwrapped."""

    step = torch.as_tensor(dt, device=state.t.device, dtype=state.t.dtype).expand_as(state.t)
    if bool((step == 0).all()):
        return state
    frame_step = step[_require(batch, "res_batch").long()][:, None]
    chi_step = step[_require(batch, "chi_batch").long()]
    ptr = _require(batch, "lig_torsion_ptr").long()
    tor_step = torch.repeat_interleave(step, ptr[1:] - ptr[:-1])
    lig_tr = state.lig_translation + step[:, None] * velocity.lig_translation_velocity
    lig_rot = so3_exp(step[:, None] * velocity.lig_rotation_velocity) @ state.lig_rotation
    lig_tor = state.lig_torsion + tor_step * velocity.lig_torsion_velocity
    action = _require(batch, "prot_res_frame_action_valid").bool()
    if state.prot_frame_translation_raw is None or state.prot_frame_rotation_raw is None:
        raise ValueError("DYNAMIC_V2_INDEPENDENT_FRAME_STATE_MISSING")
    raw_tr = state.prot_frame_translation_raw + frame_step * torch.where(
        action[:, None], velocity.prot_frame_translation_velocity, 0.)
    # Protein frame state is stored as spatial rotation vector from apo. Compose
    # on SO(3), then map back only for the next network state.
    raw_rot = so3_log(so3_exp(frame_step * torch.where(
        action[:, None], velocity.prot_frame_rotation_velocity, 0.))
        @ so3_exp(state.prot_frame_rotation_raw))
    frame_tr, frame_rot = _constrain_independent_frames(batch, raw_tr, raw_rot)
    chi_action = _require(batch, "prot_chi_action_valid").bool()
    chi = state.prot_chi + chi_step * torch.where(
        chi_action, velocity.prot_chi_velocity, 0.)
    lig_xyz, prot_xyz = decode_state_coordinates(
        batch, lig_translation=lig_tr, lig_rotation=lig_rot, lig_torsion=lig_tor,
        prot_frame_translation=frame_tr, prot_frame_rotation=frame_rot, prot_chi=chi,
    )
    return replace(state, t=(state.t + dt).clamp_max(1), lig_translation=lig_tr,
                   lig_rotation=lig_rot, lig_torsion=lig_tor,
                   prot_frame_translation=frame_tr, prot_frame_rotation=frame_rot,
                   prot_frame_translation_raw=raw_tr, prot_frame_rotation_raw=raw_rot,
                   prot_chi=chi, lig_atom_pos=lig_xyz, prot_atom_pos=prot_xyz)
