"""Read-only audit of measured versus optimized ligand torsion endpoints.

This module does not choose or mutate the Dynamic training target.  It replays
both PT V2 witnesses through the same Torch torsion and rigid-pose decoder used
by ``build_fm_training_state`` so a later target decision is evidence based.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch

from multiflowdock.data_v2.contracts import (
    OPTIMIZED_REACHABILITY_FATAL_FAILURE_CODES,
)

from .state import (
    _packed_kabsch, apply_packed_ligand_torsions,
    select_ligand_endpoint_candidate,
)


def _finite_tensor(value: torch.Tensor) -> bool:
    return bool(torch.isfinite(value).all())


def _finite_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _require_tensor(values: Mapping[str, Any], key: str) -> torch.Tensor:
    value = values.get(key)
    if not torch.is_tensor(value):
        raise KeyError(f"DYNAMIC_V2_ENDPOINT_AUDIT_FIELD_MISSING:{key}")
    return value


def _masked_rmsd(
    actual: torch.Tensor,
    expected: torch.Tensor,
    valid: torch.Tensor,
) -> float:
    mask = valid.bool()
    if actual.shape != expected.shape or tuple(actual.shape[-1:]) != (3,):
        raise ValueError("DYNAMIC_V2_ENDPOINT_AUDIT_COORDINATE_SHAPE")
    if mask.shape != actual.shape[:-1] or not bool(mask.any()):
        raise ValueError("DYNAMIC_V2_ENDPOINT_AUDIT_EMPTY_OR_INVALID_MASK")
    delta = actual[mask] - expected[mask]
    return float(torch.sqrt((delta.square().sum(-1)).mean()).detach().cpu())


def replay_ligand_endpoint(
    batch: Mapping[str, Any],
    targets: Mapping[str, Any],
    torsion_delta_rad: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Decode a torsion witness and fit its whole-ligand pose to measured holo.

    The operations intentionally mirror the ligand endpoint construction in
    ``build_fm_training_state``.  Invalid torsions are held at the seed value.
    """

    seed = _require_tensor(batch, "lig_atom_pos_seed")
    ptr = _require_tensor(batch, "lig_ptr").long()
    action_valid = _require_tensor(batch, "lig_torsion_action_valid").bool()
    target_valid = _require_tensor(targets, "target_lig_torsion_valid").bool()
    if torsion_delta_rad.shape != action_valid.shape or target_valid.shape != action_valid.shape:
        raise ValueError("DYNAMIC_V2_ENDPOINT_AUDIT_TORSION_SHAPE")
    effective_delta = torch.where(
        action_valid & target_valid,
        torsion_delta_rad.to(device=seed.device, dtype=seed.dtype),
        torch.zeros_like(torsion_delta_rad, device=seed.device, dtype=seed.dtype),
    )
    internal = apply_packed_ligand_torsions(batch, seed, effective_delta)
    target = _require_tensor(targets, "target_lig_atom_pos_holo_apo").to(seed)
    atom_valid = _require_tensor(targets, "target_lig_atom_valid").bool()
    batch_n = int(ptr.numel() - 1)
    identity = torch.eye(3, dtype=seed.dtype, device=seed.device).expand(batch_n, -1, -1).clone()
    rotation, translation, identifiable = _packed_kabsch(
        internal, target, ptr, atom_valid, identity,
    )
    endpoint = internal.clone()
    for bid, (lo, hi) in enumerate(zip(ptr[:-1].tolist(), ptr[1:].tolist())):
        centered = internal[lo:hi] - internal[lo:hi].mean(0)
        endpoint[lo:hi] = centered @ rotation[bid].transpose(0, 1) + translation[bid]
    return {
        "effective_torsion_delta_rad": effective_delta,
        "internal_atom_pos": internal,
        "endpoint_atom_pos": endpoint,
        "rotation": rotation,
        "translation": translation,
        "rotation_identifiable": identifiable,
    }


def audit_ligand_endpoint_targets(
    batch: Mapping[str, Any],
    targets: Mapping[str, Any],
    reachability: Mapping[str, Any],
    stored_optimized_endpoint: Any,
    *,
    parity_tolerance_a: float = 1e-4,
    no_worse_tolerance_a: float = 1e-4,
    bond_length_tolerance_a: float = 1e-6,
    bond_angle_tolerance_rad: float = 1e-5,
) -> dict[str, Any]:
    """Compare measured and optimized PT witnesses without changing training."""

    measured_delta = _require_tensor(targets, "target_lig_torsion_delta_rad")
    optimized_delta = torch.as_tensor(
        reachability.get("optimized_delta_rad", ()),
        dtype=measured_delta.dtype,
        device=measured_delta.device,
    )
    if optimized_delta.shape != measured_delta.shape:
        raise ValueError(
            "DYNAMIC_V2_ENDPOINT_AUDIT_OPTIMIZED_DELTA_SHAPE:"
            f"expected={tuple(measured_delta.shape)} actual={tuple(optimized_delta.shape)}"
        )

    measured = replay_ligand_endpoint(batch, targets, measured_delta)
    optimized = replay_ligand_endpoint(batch, targets, optimized_delta)
    target = _require_tensor(targets, "target_lig_atom_pos_holo_apo").to(measured_delta)
    atom_valid = _require_tensor(targets, "target_lig_atom_valid").bool()
    stored = torch.as_tensor(
        stored_optimized_endpoint,
        dtype=target.dtype,
        device=target.device,
    )
    measured_rmsd = _masked_rmsd(measured["endpoint_atom_pos"], target, atom_valid)
    optimized_rmsd = _masked_rmsd(optimized["endpoint_atom_pos"], target, atom_valid)
    parity_rmsd = _masked_rmsd(optimized["endpoint_atom_pos"], stored, atom_valid)
    improvement = measured_rmsd - optimized_rmsd
    no_worse = optimized_rmsd <= measured_rmsd + float(no_worse_tolerance_a)

    failure_codes = tuple(str(value) for value in reachability.get("failure_codes", ()))
    fatal_failure_codes = tuple(sorted(
        OPTIMIZED_REACHABILITY_FATAL_FAILURE_CODES.intersection(failure_codes)
    ))
    chirality_ok = reachability.get("chirality_preserved") is True
    bond_length_error = reachability.get("bond_length_max_abs_error")
    bond_angle_error = reachability.get("bond_angle_max_abs_error_rad")
    bond_length_ok = (
        _finite_number(bond_length_error)
        and float(bond_length_error) <= float(bond_length_tolerance_a)
    )
    bond_angle_ok = (
        _finite_number(bond_angle_error)
        and float(bond_angle_error) <= float(bond_angle_tolerance_rad)
    )
    bond_invariance_ok = bond_length_ok and bond_angle_ok
    measured_rotation_identifiable = bool(measured["rotation_identifiable"].all())
    optimized_rotation_identifiable = bool(optimized["rotation_identifiable"].all())
    rotation_identifiable = measured_rotation_identifiable and optimized_rotation_identifiable
    finite_ok = all((
        _finite_tensor(optimized_delta),
        _finite_tensor(stored),
        _finite_tensor(optimized["internal_atom_pos"]),
        _finite_tensor(optimized["endpoint_atom_pos"]),
        _finite_number(optimized_rmsd),
        _finite_number(parity_rmsd),
        _finite_number(bond_length_error),
        _finite_number(bond_angle_error),
    ))
    measured_finite_ok = all((
        _finite_tensor(measured_delta),
        _finite_tensor(measured["internal_atom_pos"]),
        _finite_tensor(measured["endpoint_atom_pos"]),
        _finite_number(measured_rmsd),
    ))
    # no_worse is descriptive only. The actual choice uses the same strict
    # improvement rule as training, including its float32 comparison boundary.
    def scalar(value):
        return torch.as_tensor(
            value, device=measured_delta.device,
            dtype=torch.bool if isinstance(value, bool) else measured_delta.dtype,
        )

    optimized_legal, parity_ok, optimized_eligible = select_ligand_endpoint_candidate(
        scalar(measured_rmsd).to(measured_delta),
        scalar(optimized_rmsd).to(measured_delta),
        scalar(parity_rmsd).to(measured_delta),
        finite_ok=scalar(finite_ok), chirality_ok=scalar(chirality_ok),
        bond_length_error=scalar(float(bond_length_error) if _finite_number(bond_length_error) else float("nan")).to(measured_delta),
        bond_angle_error=scalar(float(bond_angle_error) if _finite_number(bond_angle_error) else float("nan")).to(measured_delta),
        fatal_failure_free=scalar(not fatal_failure_codes),
        measured_identifiable=scalar(measured_rotation_identifiable),
        optimized_identifiable=scalar(optimized_rotation_identifiable),
        parity_tolerance_a=parity_tolerance_a,
        bond_length_tolerance_a=bond_length_tolerance_a,
        bond_angle_tolerance_rad=bond_angle_tolerance_rad,
    )
    measured_eligible = measured_finite_ok and measured_rotation_identifiable
    if optimized_eligible:
        candidate = "optimized"
        reason = "LEGAL_PARITY_CLEAN_IDENTIFIABLE_AND_STRICTLY_BETTER"
    elif measured_eligible:
        candidate = "measured"
        reason = "OPTIMIZED_INELIGIBLE_KEEP_CURRENT_MEASURED"
    else:
        candidate = "inconclusive"
        reason = "NO_IDENTIFIABLE_FINITE_CANDIDATE"

    return {
        "measured": measured,
        "optimized": optimized,
        "measured_canonical_rmsd_a": measured_rmsd,
        "optimized_canonical_rmsd_a": optimized_rmsd,
        "optimized_minus_measured_rmsd_a": optimized_rmsd - measured_rmsd,
        "measured_minus_optimized_improvement_a": improvement,
        "optimized_replay_vs_stored_projection_rmsd_a": parity_rmsd,
        "optimized_is_no_worse": bool(no_worse),
        "finite_ok": bool(finite_ok),
        "chirality_ok": bool(chirality_ok),
        "bond_length_invariance_ok": bool(bond_length_ok),
        "bond_angle_invariance_ok": bool(bond_angle_ok),
        "bond_invariance_ok": bool(bond_invariance_ok),
        "measured_rotation_identifiable": bool(measured_rotation_identifiable),
        "optimized_rotation_identifiable": bool(optimized_rotation_identifiable),
        "rotation_identifiable": bool(rotation_identifiable),
        "parity_ok": bool(parity_ok),
        "optimized_legal": bool(optimized_legal),
        "optimized_eligible": bool(optimized_eligible),
        "measured_eligible": bool(measured_eligible),
        "fatal_failure_codes": list(fatal_failure_codes),
        "decision_support_candidate": candidate,
        "decision_support_reason": reason,
        "valid_torsion_n": int(
            (
                _require_tensor(batch, "lig_torsion_action_valid").bool()
                & _require_tensor(targets, "target_lig_torsion_valid").bool()
            ).sum()
        ),
        "torsion_n": int(measured_delta.numel()),
    }
