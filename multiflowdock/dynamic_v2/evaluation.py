from __future__ import annotations

import math
from typing import Mapping, Sequence
from dataclasses import fields

import torch

from .contracts import DynamicV2Output, DynamicV2State
from .state import _frame_constraint_atom_pairs, so3_exp, so3_log


def assert_finite_state(state: DynamicV2State) -> None:
    # Check all six state families, not only the atoms selected by loss masks.
    for field in fields(state):
        value = getattr(state, field.name)
        if value is not None and not bool(torch.isfinite(value).all()):
            raise RuntimeError(f"DYNAMIC_V2_EVAL_NONFINITE_STATE:{field.name}")


def assert_finite_output(output: DynamicV2Output) -> None:
    for field in fields(output):
        if field.name.endswith("_velocity"):
            if not bool(torch.isfinite(getattr(output, field.name)).all()):
                raise RuntimeError(f"DYNAMIC_V2_EVAL_NONFINITE_VELOCITY:{field.name}")


SIX_DOF_TERMS = (
    "lig_translation",
    "lig_rotation",
    "lig_torsion",
    "prot_frame_translation",
    "prot_frame_rotation",
    "prot_chi",
)


def ligand_rotation_path_consistency(
    state_rotation: torch.Tensor,
    endpoint_rotation: torch.Tensor,
    target_velocity: torch.Tensor,
    time: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, float | int | None]:
    """Check the implemented left-geodesic teacher without redefining it."""

    if (
        state_rotation.shape != endpoint_rotation.shape
        or state_rotation.ndim != 3
        or state_rotation.shape[-2:] != (3, 3)
        or target_velocity.shape != state_rotation.shape[:-2] + (3,)
        or time.shape != state_rotation.shape[:-2]
        or mask.shape != time.shape
    ):
        raise ValueError("DYNAMIC_V2_ROTATION_PATH_AUDIT_SHAPE")
    remaining = 1 - time
    keep = mask.bool() & (remaining > 1e-6)
    if not bool(keep.any()):
        return {
            "valid_n": 0,
            "velocity_rms_error": None,
            "velocity_max_abs_error": None,
            "endpoint_reconstruction_error_rad": None,
        }
    residual_velocity = so3_log(
        endpoint_rotation @ state_rotation.transpose(-1, -2)
    ) / remaining[..., None]
    delta = (residual_velocity - target_velocity)[keep].float()
    reconstructed = so3_exp(remaining[..., None] * target_velocity) @ state_rotation
    endpoint_error = torch.linalg.vector_norm(
        so3_log(reconstructed @ endpoint_rotation.transpose(-1, -2)), dim=-1,
    )[keep]
    return {
        "valid_n": int(keep.sum()),
        "velocity_rms_error": float(delta.square().mean().sqrt()),
        "velocity_max_abs_error": float(delta.abs().max()),
        "endpoint_reconstruction_error_rad": float(endpoint_error.max()),
    }


def ligand_automorphism_permutations(
    mol: object, *, max_matches: int = 4096,
) -> tuple[tuple[tuple[int, ...], ...], bool]:
    """Enumerate stereo-respecting graph automorphisms in the molecule's order."""

    if max_matches <= 0:
        raise ValueError("DYNAMIC_V2_SYMMETRY_MAX_MATCHES_INVALID")
    atom_n = int(mol.GetNumAtoms())  # type: ignore[attr-defined]
    raw = mol.GetSubstructMatches(  # type: ignore[attr-defined]
        mol, uniquify=False, useChirality=True, maxMatches=max_matches + 1,
    )
    identity = tuple(range(atom_n))
    unique: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    for value in (identity, *raw):
        permutation = tuple(int(index) for index in value)
        if len(permutation) != atom_n or set(permutation) != set(identity):
            raise ValueError("DYNAMIC_V2_SYMMETRY_MATCH_NOT_PERMUTATION")
        if permutation not in seen:
            seen.add(permutation)
            unique.append(permutation)
    truncated = len(unique) > max_matches
    return tuple(unique[:max_matches]), truncated


def ligand_symmetry_pose_rmsd(
    *,
    predicted_atom_pos: torch.Tensor,
    target_atom_pos: torch.Tensor,
    atom_valid: torch.Tensor,
    permutations: Sequence[Sequence[int]],
) -> dict[str, float | int]:
    """Fixed-protein-frame RMSD minimized only over atom relabellings."""

    atom_n = int(predicted_atom_pos.shape[0])
    if (
        predicted_atom_pos.shape != target_atom_pos.shape
        or predicted_atom_pos.ndim != 2
        or predicted_atom_pos.shape[1] != 3
        or atom_valid.shape != (atom_n,)
        or not permutations
    ):
        raise ValueError("DYNAMIC_V2_SYMMETRY_POSE_AUDIT_SHAPE")
    valid = atom_valid.bool()
    if not bool(valid.any()):
        raise ValueError("DYNAMIC_V2_SYMMETRY_POSE_AUDIT_EMPTY_VALID_ATOMS")
    values: list[float] = []
    best_index = 0
    identity = torch.arange(atom_n, device=predicted_atom_pos.device)
    for permutation_index, raw_permutation in enumerate(permutations):
        permutation = torch.as_tensor(
            raw_permutation, dtype=torch.long, device=predicted_atom_pos.device,
        )
        if permutation.shape != (atom_n,) or not torch.equal(
            permutation.sort().values, identity,
        ):
            raise ValueError("DYNAMIC_V2_SYMMETRY_POSE_AUDIT_BAD_PERMUTATION")
        keep = valid & valid[permutation]
        if not bool(keep.any()):
            raise ValueError("DYNAMIC_V2_SYMMETRY_POSE_AUDIT_NO_COMMON_VALID_ATOMS")
        value = float(
            (predicted_atom_pos[keep].float() - target_atom_pos[permutation][keep].float())
            .square().sum(-1).mean().sqrt()
        )
        values.append(value)
        if value < values[best_index]:
            best_index = permutation_index
    return {
        "canonical_rmsd_a": values[0],
        "symmetry_rmsd_a": values[best_index],
        "best_permutation_index": int(best_index),
    }


def _proper_kabsch(source: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Return R for ``source @ R.T ~= target`` and its residual RMSD."""

    source_centered = source - source.mean(0)
    target_centered = target - target.mean(0)
    u, _, vh = torch.linalg.svd(source_centered.transpose(0, 1) @ target_centered)
    correction = torch.eye(3, dtype=source.dtype, device=source.device)
    correction[-1, -1] = torch.sign(
        torch.det(vh.transpose(0, 1) @ u.transpose(0, 1))
    )
    rotation = vh.transpose(0, 1) @ correction @ u.transpose(0, 1)
    residual = source_centered @ rotation.transpose(0, 1) - target_centered
    return rotation, float(residual.square().sum(-1).mean().sqrt())


def ligand_symmetry_errors(
    *,
    predicted_atom_pos: torch.Tensor,
    endpoint_atom_pos: torch.Tensor,
    endpoint_internal_pos: torch.Tensor,
    predicted_rotation: torch.Tensor,
    endpoint_rotation: torch.Tensor,
    atom_valid: torch.Tensor,
    permutations: Sequence[Sequence[int]],
    search_truncated: bool,
    rigid_tolerance_a: float = 1e-3,
) -> dict[str, float | int | bool | None]:
    """Measure label symmetry without aligning a predicted docking pose.

    Pose RMSD minimizes only over atom relabellings. Rotation error uses the
    smaller subset of automorphisms that are realizable as a rigid symmetry of
    the endpoint internal conformer; Kabsch is used only for that membership
    test, never to align the predicted pose.
    """

    atom_n = int(predicted_atom_pos.shape[0])
    if (
        predicted_atom_pos.shape != endpoint_atom_pos.shape
        or endpoint_internal_pos.shape != endpoint_atom_pos.shape
        or predicted_atom_pos.ndim != 2
        or predicted_atom_pos.shape[1] != 3
        or atom_valid.shape != (atom_n,)
        or predicted_rotation.shape != (3, 3)
        or endpoint_rotation.shape != (3, 3)
        or not permutations
        or not math.isfinite(rigid_tolerance_a)
        or rigid_tolerance_a < 0
    ):
        raise ValueError("DYNAMIC_V2_SYMMETRY_AUDIT_SHAPE_OR_CONFIG")
    pose_report = ligand_symmetry_pose_rmsd(
        predicted_atom_pos=predicted_atom_pos,
        target_atom_pos=endpoint_atom_pos,
        atom_valid=atom_valid,
        permutations=permutations,
    )
    rigid_rotation_values: list[float] = []
    rigid_residuals: list[float] = []
    rigid_permutation_indices: list[int] = []
    best_rotation_index = 0
    for permutation_index, raw_permutation in enumerate(permutations):
        permutation = torch.as_tensor(
            raw_permutation, dtype=torch.long, device=predicted_atom_pos.device,
        )
        if permutation.shape != (atom_n,) or not torch.equal(
            permutation.sort().values,
            torch.arange(atom_n, device=permutation.device),
        ):
            raise ValueError("DYNAMIC_V2_SYMMETRY_AUDIT_BAD_PERMUTATION")
        if permutation_index == 0 and torch.equal(
            permutation, torch.arange(atom_n, device=permutation.device)
        ):
            intrinsic_rotation = torch.eye(
                3, dtype=endpoint_internal_pos.dtype,
                device=endpoint_internal_pos.device,
            )
            rigid_rmsd = 0.0
        else:
            intrinsic_rotation, rigid_rmsd = _proper_kabsch(
                endpoint_internal_pos.float(), endpoint_internal_pos[permutation].float(),
            )
        if rigid_rmsd <= rigid_tolerance_a:
            equivalent_endpoint = endpoint_rotation.float() @ intrinsic_rotation
            rotation_error = float(torch.linalg.vector_norm(so3_log(
                predicted_rotation.float() @ equivalent_endpoint.transpose(0, 1)
            )))
            rigid_residuals.append(rigid_rmsd)
            rigid_rotation_values.append(rotation_error)
            rigid_permutation_indices.append(permutation_index)
            if rotation_error < rigid_rotation_values[best_rotation_index]:
                best_rotation_index = len(rigid_rotation_values) - 1

    if not rigid_rotation_values:
        raise RuntimeError("DYNAMIC_V2_SYMMETRY_IDENTITY_NOT_RIGID")
    return {
        "automorphism_n_evaluated": len(permutations),
        "automorphism_search_truncated": bool(search_truncated),
        "rigid_automorphism_n": len(rigid_rotation_values),
        "rigid_tolerance_a": float(rigid_tolerance_a),
        "canonical_pose_rmsd_a": pose_report["canonical_rmsd_a"],
        "symmetry_pose_rmsd_a": pose_report["symmetry_rmsd_a"],
        "symmetry_pose_best_permutation_index": pose_report["best_permutation_index"],
        "canonical_rotation_error_rad": rigid_rotation_values[0],
        "rigid_symmetry_rotation_error_rad": rigid_rotation_values[best_rotation_index],
        "rigid_symmetry_best_permutation_index": int(
            rigid_permutation_indices[best_rotation_index]
        ),
        "best_rigid_automorphism_residual_a": rigid_residuals[best_rotation_index],
    }


def ligand_intervention_sensitivity(model, batch, state, teacher, endpoint,
                                   pocket, frame_mask, chi_mask):
    """Single-complex, read-only paired forwards on identical protein state.

    Local means within 8 A of endpoint ligand in the reference protein state.
    This target-derived grouping is reporting-only, fixed across interventions.
    All forwards use FP32 to resolve small responses without BF16 quantization.
    """
    from dataclasses import replace

    if state.t.numel() != 1:
        raise ValueError("SENSITIVITY_REQUIRES_SINGLE_COMPLEX")
    rotation = so3_exp(state.lig_atom_pos.new_tensor([[0., 0., 0.35]]))[0]
    shift = state.lig_atom_pos.new_tensor([[2., 0., 0.]])
    variants = {
        "free": state,
        "teacher": replace(state, lig_translation=teacher.lig_translation,
                           lig_rotation=teacher.lig_rotation,
                           lig_torsion=teacher.lig_torsion,
                           lig_atom_pos=teacher.lig_atom_pos),
        "rotate_0p35rad": replace(
            state, lig_rotation=rotation[None] @ state.lig_rotation,
            lig_atom_pos=(state.lig_atom_pos - state.lig_translation) @ rotation.T
            + state.lig_translation),
        "translate_2a": replace(state, lig_translation=state.lig_translation + shift,
                                lig_atom_pos=state.lig_atom_pos + shift),
    }
    atom_res = batch["prot_atom_res_index"].long()
    local = torch.zeros_like(frame_mask, dtype=torch.bool)
    for indices in torch.arange(atom_res.numel(), device=atom_res.device).split(512):
        near = torch.cdist(state.prot_atom_pos[indices].float(),
                           endpoint.lig_atom_pos.float()).amin(-1) <= 8.
        local[atom_res[indices[near]]] = True
    chi_local = local[batch["prot_chi_res_index"].long()]
    corrective = endpoint_corrective_velocities(batch, state, endpoint)
    families = {
        "prot_chi": ("prot_chi_velocity", chi_mask, chi_local),
        "prot_frame_translation": ("prot_frame_translation_velocity", frame_mask, local),
        "prot_frame_rotation": ("prot_frame_rotation_velocity", frame_mask, local),
    }
    records, baseline = {}, None
    for name, variant in variants.items():
        graph = {}
        def capture(_module, args):
            _, types, _, edges, *_ = args
            src, dst = edges
            graph.update(node_n=int(types.numel()), edge_n=int(src.numel()),
                         local_atom_n=int((types == 2).sum()),
                         residue_n=int((types == 1).sum()))
            for kind, code in (("residue", 1), ("atom", 2), ("anchor", 3)):
                graph["ligand_to_" + kind] = int(((types[src] == 0) & (types[dst] == code)).sum())
                graph[kind + "_to_ligand"] = int(((types[src] == code) & (types[dst] == 0)).sum())
        hook = model.backbone.register_forward_pre_hook(capture)
        try:
            devices = ([state.t.device.index] if state.t.device.type == "cuda" else [])
            # Auxiliary forwards must not advance the free rollout's RNG.
            # Each paired variant also starts with the same backend RNG state.
            with torch.random.fork_rng(devices=devices), torch.no_grad(), torch.autocast(device_type=state.t.device.type, enabled=False):
                prediction = model(batch, variant, pocket)
            assert_finite_output(prediction)
        finally:
            hook.remove()
        if baseline is None:
            baseline = prediction
        metrics = {}
        for family, (attribute, valid, nearby) in families.items():
            pred = getattr(prediction, attribute).float()
            reference = getattr(baseline, attribute).float()
            groups = {}
            for group, mask in (("all", valid), ("local", valid & nearby),
                                ("remote", valid & ~nearby)):
                report = velocity_amplitude_alignment(pred, corrective[family], mask)
                if bool(mask.any()):
                    delta = (pred[mask] - reference[mask]).square().mean().sqrt()
                    ref_rms = reference[mask].square().mean().sqrt()
                    report.update(delta_rms=float(delta), baseline_rms=float(ref_rms),
                                  relative_delta=(float(delta / ref_rms) if ref_rms > 1e-8 else None),
                                  target_mse=float((pred[mask] - corrective[family][mask]).square().mean()))
                groups[group] = report
            metrics[family] = groups
        records[name] = {"graph": graph, "prediction": metrics}
    return {"t": float(state.t.item()), "precision": "fp32",
            "grouping": "fixed_reference_protein_to_endpoint_ligand_8A_reporting_only",
            "perturbation_axes": "fixed_apo_coordinate_axes_not_equivariance_test",
            "variants": records}


def zero_output_like(output: DynamicV2Output) -> DynamicV2Output:
    """Return the explicit zero-velocity baseline for all six DOF families."""

    return DynamicV2Output(
        lig_translation_velocity=torch.zeros_like(output.lig_translation_velocity),
        lig_rotation_velocity=torch.zeros_like(output.lig_rotation_velocity),
        lig_torsion_velocity=torch.zeros_like(output.lig_torsion_velocity),
        prot_frame_translation_velocity=torch.zeros_like(
            output.prot_frame_translation_velocity
        ),
        prot_frame_rotation_velocity=torch.zeros_like(
            output.prot_frame_rotation_velocity
        ),
        prot_chi_velocity=torch.zeros_like(output.prot_chi_velocity),
    )


def velocity_amplitude_alignment(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, float | int | None]:
    """Separate amplitude and alignment without changing the training loss."""

    keep = mask.bool()
    if prediction.shape != target.shape or keep.shape != prediction.shape[:1]:
        raise ValueError("DYNAMIC_V2_VELOCITY_DIAGNOSTIC_SHAPE")
    if not bool(keep.any()):
        return {
            "valid_n": 0, "prediction_rms": None, "target_rms": None,
            "cosine": None, "scalar_sign_agreement": None,
        }
    pred = prediction[keep].float().reshape(int(keep.sum()), -1)
    truth = target[keep].float().reshape(int(keep.sum()), -1)
    pred_flat, truth_flat = pred.reshape(-1), truth.reshape(-1)
    denom = pred_flat.norm() * truth_flat.norm()
    cosine = (float((pred_flat @ truth_flat) / denom)
              if float(denom) > 1e-12 else None)
    sign = None
    if pred.shape[1] == 1:
        nonzero = truth[:, 0].abs() > 1e-8
        sign = (float((torch.sign(pred[nonzero, 0]) == torch.sign(truth[nonzero, 0])).float().mean())
                if bool(nonzero.any()) else None)
    return {
        "valid_n": int(keep.sum()),
        "prediction_rms": float(pred.square().mean().sqrt()),
        "target_rms": float(truth.square().mean().sqrt()),
        "cosine": cosine,
        "scalar_sign_agreement": sign,
    }


def endpoint_corrective_velocities(
    batch: Mapping[str, object],
    state: DynamicV2State,
    endpoint: DynamicV2State,
) -> dict[str, torch.Tensor]:
    """Velocity that would reach ``endpoint`` over the remaining time.

    This is a read-only rollout diagnostic, not an alternative FM teacher.
    Unlike the source-to-endpoint training velocity, it remains meaningful
    after a learned free rollout has moved off the supervised path.
    """

    remaining = (1 - state.t).clamp_min(1e-6)
    if state.prot_frame_translation_raw is None or state.prot_frame_rotation_raw is None:
        raise ValueError("DYNAMIC_V2_CORRECTIVE_STATE_RAW_FRAME_MISSING")
    if endpoint.prot_frame_translation_raw is None or endpoint.prot_frame_rotation_raw is None:
        raise ValueError("DYNAMIC_V2_CORRECTIVE_ENDPOINT_RAW_FRAME_MISSING")

    torsion_ptr = torch.as_tensor(batch["lig_torsion_ptr"], device=state.t.device).long()
    torsion_time = torch.repeat_interleave(remaining, torsion_ptr[1:] - torsion_ptr[:-1])
    residue_time = remaining[torch.as_tensor(batch["res_batch"], device=state.t.device).long()]
    chi_time = remaining[torch.as_tensor(batch["chi_batch"], device=state.t.device).long()]

    return {
        "lig_translation": (
            endpoint.lig_translation - state.lig_translation
        ) / remaining[:, None],
        # The integrator left-composes exp(dt * velocity) with the current
        # rotation, hence endpoint @ current.T is the matching residual.
        "lig_rotation": so3_log(
            endpoint.lig_rotation @ state.lig_rotation.transpose(-1, -2)
        ) / remaining[:, None],
        "lig_torsion": (
            endpoint.lig_torsion - state.lig_torsion
        ) / torsion_time,
        "prot_frame_translation": (
            endpoint.prot_frame_translation_raw - state.prot_frame_translation_raw
        ) / residue_time[:, None],
        "prot_frame_rotation": so3_log(
            so3_exp(endpoint.prot_frame_rotation_raw)
            @ so3_exp(state.prot_frame_rotation_raw).transpose(-1, -2)
        ) / residue_time[:, None],
        # Keep the labelled continuous chi lift. A shortest-period wrap here
        # can select an atom-permuted endpoint for symmetric side chains.
        "prot_chi": (endpoint.prot_chi - state.prot_chi) / chi_time,
    }


def endpoint_state_errors(state, endpoint, chi_period, rotation_mask, torsion_mask, frame_mask, chi_mask):
    """Read-only endpoint errors; raw frames and physical actions stay distinct."""
    result = {
        "lig_translation_error_a": masked_vector_error(state.lig_translation, endpoint.lig_translation, torch.ones_like(rotation_mask)),
        "lig_rotation_error_rad": masked_rotation_error(state.lig_rotation, endpoint.lig_rotation, rotation_mask),
        "lig_torsion_error_rad": masked_periodic_error(state.lig_torsion, endpoint.lig_torsion, 2 * torch.pi, torsion_mask),
        "prot_chi_periodic_error_rad": masked_periodic_error(state.prot_chi, endpoint.prot_chi, chi_period, chi_mask),
        "prot_chi_lift_error_rad": (float((state.prot_chi - endpoint.prot_chi)[chi_mask.bool()].abs().mean()) if bool(chi_mask.any()) else None),
    }
    for suffix, label in (("", "physical"), ("_raw", "raw")):
        tr, end_tr = (getattr(s, "prot_frame_translation" + suffix) for s in (state, endpoint))
        rot, end_rot = (getattr(s, "prot_frame_rotation" + suffix) for s in (state, endpoint))
        if tr is None or end_tr is None or rot is None or end_rot is None:
            raise ValueError("DYNAMIC_V2_ENDPOINT_ERROR_RAW_FRAME_MISSING")
        result[f"prot_frame_translation_{label}_error_a"] = masked_vector_error(tr, end_tr, frame_mask)
        result[f"prot_frame_rotation_{label}_error_rad"] = masked_rotation_error(so3_exp(rot), so3_exp(end_rot), frame_mask)
    return result


def startup_diagnostics(model, inputs, state, pocket, prediction, teacher, targets):
    """Read-only feature sensitivity and chi strata; never an alternative FM path."""
    def stats(pred, truth, mask):
        result = velocity_amplitude_alignment(pred, truth, mask)
        keep = mask.bool()
        result["model_mse"] = float((pred[keep].float() - truth[keep].float()).square().mean()) if bool(keep.any()) else None
        result["zero_mse"] = float(truth[keep].float().square().mean()) if bool(keep.any()) else None
        return result

    # Match model._nodes' current-geometry local-residue rule. Pocket membership
    # alone is not the full local atom context.
    local = pocket.bool().clone()
    atom_res = inputs["prot_atom_res_index"].long()
    for bid in range(state.t.numel()):
        ligand = state.lig_atom_pos[inputs["lig_batch"] == bid]
        atoms = torch.nonzero(inputs["prot_atom_batch"] == bid, as_tuple=False).flatten()
        for part in atoms.split(512):
            near = torch.cdist(state.prot_atom_pos[part], ligand).amin(-1) <= model.cfg.residue_radius_a
            local[atom_res[part[near]]] = True
    chi_local = local[inputs["prot_chi_res_index"].long()]
    valid = teacher.prot_chi_mask & (targets["target_chi_loss_weight"] > 0)
    order = inputs["prot_chi_order"]
    strata = {}
    for scope, scope_mask in (("local", chi_local), ("remote", ~chi_local)):
        for number in (None, 1, 2, 3, 4):
            mask = valid & scope_mask
            if number is not None:
                mask = mask & (order == number)
            name = scope + ("_all" if number is None else f"_chi{number}")
            strata[name] = stats(prediction.prot_chi_velocity, teacher.prot_chi_velocity, mask)

    def zero_displacement(_module, args):
        # Channel 6 is the physical displacement. Raw axes/displacement added
        # by the V2 readout remain intact; the intervention keeps its original
        # meaning across the architecture migration.
        vectors = args[0].clone()
        vectors[..., 6] = 0
        return (vectors,)

    handle = model.frame_vector_input.register_forward_pre_hook(zero_displacement)
    try:
        ablated = model(inputs, state, pocket)
    finally:
        handle.remove()
    assert_finite_output(ablated)
    mask = teacher.prot_frame_mask & (targets["target_res_frame_loss_weight"] > 0)
    sensitivity = {}
    for name in ("prot_frame_translation", "prot_frame_rotation"):
        attr = name + "_velocity"
        original, changed, truth = (getattr(prediction, attr), getattr(ablated, attr), getattr(teacher, attr))
        sensitivity[name] = {
            "original": stats(original, truth, mask),
            "zero_displacement_channel": stats(changed, truth, mask),
            "prediction_change_rms": float((changed[mask].float() - original[mask].float()).square().mean().sqrt()) if bool(mask.any()) else None,
        }
    report = {"chi_strata": strata, "frame_feature_sensitivity": sensitivity,
              "interpretation": "Feature-only interventions keep coordinates, graph, time and targets fixed. OOD sensitivity, not causal proof or rollout."}
    if getattr(model.frame_vector_input, "in_features", None) == 11:
        def reset_raw_progress(_module, args):
            vectors = args[0].clone()
            vectors[..., 7:10] = vectors[..., :3]
            vectors[..., 10] = 0
            return (vectors,)
        handle = model.frame_vector_input.register_forward_pre_hook(reset_raw_progress)
        try:
            raw_reset = model(inputs, state, pocket)
        finally:
            handle.remove()
        assert_finite_output(raw_reset)
        report["raw_frame_progress_removed"] = {
            name: stats(getattr(raw_reset, name + "_velocity"),
                        getattr(teacher, name + "_velocity"), mask)
            for name in ("prot_frame_translation", "prot_frame_rotation")
        }
        def reset_chi_progress(_module, args):
            context, geometry, order, symmetry = args
            geometry = geometry.clone()
            geometry[:, 11:13] = geometry[:, 9:11]
            geometry[:, 15:17] = geometry[:, 13:15]
            return context, geometry, order, symmetry
        handle = model.prot_chi_head.register_forward_pre_hook(reset_chi_progress)
        try:
            chi_reset = model(inputs, state, pocket)
        finally:
            handle.remove()
        assert_finite_output(chi_reset)
        report["chi_phase_progress_removed"] = stats(
            chi_reset.prot_chi_velocity, teacher.prot_chi_velocity, valid)
    return report


def masked_rmsd(
    actual: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> float | None:
    keep = mask.bool()
    if not bool(keep.any()):
        return None
    delta = actual[keep].float() - target[keep].float()
    return float(delta.square().sum(-1).mean().sqrt())


def masked_vector_error(
    actual: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> float | None:
    keep = mask.bool()
    if not bool(keep.any()):
        return None
    return float(torch.linalg.vector_norm((actual - target).float(), dim=-1)[keep].mean())


def masked_rotation_error(
    actual: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> float | None:
    keep = mask.bool()
    if not bool(keep.any()):
        return None
    relative = actual.float() @ target.float().transpose(-1, -2)
    return float(torch.linalg.vector_norm(so3_log(relative), dim=-1)[keep].mean())


def masked_periodic_error(
    actual: torch.Tensor,
    target: torch.Tensor,
    period: torch.Tensor | float,
    mask: torch.Tensor,
) -> float | None:
    keep = mask.bool()
    if not bool(keep.any()):
        return None
    period_tensor = torch.as_tensor(period, device=actual.device, dtype=actual.dtype)
    if period_tensor.ndim == 0:
        period_tensor = period_tensor.expand_as(actual)
    period_tensor = period_tensor[keep]
    if not bool((torch.isfinite(period_tensor) & (period_tensor > 0)).all()):
        raise ValueError("DYNAMIC_V2_PERIOD_NOT_POSITIVE")
    delta = torch.remainder(actual[keep] - target[keep] + period_tensor / 2, period_tensor) - period_tensor / 2
    return float(delta.abs().float().mean())


def peptide_length_metrics(
    state: DynamicV2State,
    target: DynamicV2State,
    batch: Mapping[str, object],
    *,
    deviation_a: float = 0.2,
) -> dict[str, float | int | None]:
    pairs = batch["prot_peptide_atom_pair_index"]
    if not torch.is_tensor(pairs):
        raise TypeError("DYNAMIC_V2_PEPTIDE_PAIR_INDEX_NOT_TENSOR")
    pairs = pairs.long()
    if pairs.ndim != 2 or pairs.shape[0] != 2:
        raise ValueError("DYNAMIC_V2_PEPTIDE_PAIR_INDEX_SHAPE")
    if pairs.shape[1] == 0:
        return {
            "peptide_pair_n": 0,
            "peptide_length_mae_to_target_a": None,
            "peptide_length_max_error_to_target_a": None,
            "peptide_length_deviation_gt_0p2_n": 0,
            "peptide_length_min_a": None,
            "peptide_length_max_a": None,
        }
    actual_length = torch.linalg.vector_norm(
        state.prot_atom_pos[pairs[1]] - state.prot_atom_pos[pairs[0]], dim=-1
    ).float()
    target_length = torch.linalg.vector_norm(
        target.prot_atom_pos[pairs[1]] - target.prot_atom_pos[pairs[0]], dim=-1
    ).float()
    error = (actual_length - target_length).abs()
    return {
        "peptide_pair_n": int(error.numel()),
        "peptide_length_mae_to_target_a": float(error.mean()),
        "peptide_length_max_error_to_target_a": float(error.max()),
        "peptide_length_deviation_gt_0p2_n": int((error > deviation_a).sum()),
        "peptide_length_min_a": float(actual_length.min()),
        "peptide_length_max_a": float(actual_length.max()),
    }


def inter_residue_covalent_metrics(
    state: DynamicV2State,
    batch: Mapping[str, object],
    *,
    deviation_a: float = 0.2,
) -> dict[str, float | int | None]:
    """Measure peptide plus explicit crosslink lengths against INPUT geometry."""

    pairs = _frame_constraint_atom_pairs(batch)
    if pairs.shape[1] == 0:
        return {
            "covalent_pair_n": 0,
            "covalent_length_mae_to_input_a": None,
            "covalent_length_max_error_to_input_a": None,
            "covalent_length_deviation_gt_0p2_n": 0,
        }
    apo = batch.get("prot_atom_pos_apo")
    if not torch.is_tensor(apo):
        raise TypeError("DYNAMIC_V2_PROTEIN_APO_POSITION_NOT_TENSOR")
    reference = torch.linalg.vector_norm(apo[pairs[1]] - apo[pairs[0]], dim=-1).float()
    actual = torch.linalg.vector_norm(
        state.prot_atom_pos[pairs[1]] - state.prot_atom_pos[pairs[0]], dim=-1
    ).float()
    error = (actual - reference).abs()
    return {
        "covalent_pair_n": int(error.numel()),
        "covalent_length_mae_to_input_a": float(error.mean()),
        "covalent_length_max_error_to_input_a": float(error.max()),
        "covalent_length_deviation_gt_0p2_n": int((error > deviation_a).sum()),
    }


def six_dof_total(terms: Mapping[str, torch.Tensor]) -> float:
    return float(sum(terms[name].detach().float() for name in SIX_DOF_TERMS))
