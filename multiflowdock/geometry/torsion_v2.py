"""Strict, opt-in torsion V2 coordinate updates.

This module intentionally does not replace the legacy NumPy or Torch updater.
It exists so candidate V2 contracts can be tested before any shared production
change is considered.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Literal, Sequence

import numpy as np
try:  # Keep the strict NumPy preprocessing path usable without Torch.
    import torch
except Exception:  # pragma: no cover - exercised in lightweight build envs
    torch = None

from multiflowdock.chemistry.torsion_v2.schema import TorsionTopology

CentroidPolicy = Literal["none", "preserve_heavy_centroid"]


@dataclass(frozen=True)
class TorsionApplyReport:
    backend: str
    action_count: int
    requested_nonzero_count: int
    applied_nonzero_count: int
    silent_noop_count: int
    degenerate_axis_count: int
    empty_group_count: int
    invalid_index_count: int
    topology_invalid_count: int
    action_applied_mask: tuple[bool, ...]
    action_failure_code: tuple[str, ...]
    centroid_policy: str
    centroid_shift_norm: float

    def payload(self) -> dict:
        return asdict(self)


def _validate_lengths(topology: TorsionTopology, angles: Sequence[float]) -> np.ndarray:
    arr = np.asarray(angles, dtype=np.float64).reshape(-1)
    if len(arr) != len(topology.actions):
        raise ValueError(f"angles length {len(arr)} != action count {len(topology.actions)}")
    if not np.isfinite(arr).all():
        raise ValueError("angles contain non-finite values")
    return arr


def _rotation_matrix_column(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(axis))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError("degenerate rotation axis")
    x, y, z = axis / norm
    c, s = float(np.cos(angle)), float(np.sin(angle))
    C = 1.0 - c
    return np.asarray(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=np.float64,
    )


def _ordered_action_indices(topology: TorsionTopology, *, inverse: bool) -> list[int]:
    order = sorted(range(len(topology.actions)), key=lambda i: int(topology.actions[i].apply_order))
    return list(reversed(order)) if inverse else order


def apply_torsion_v2_numpy(
    coords: np.ndarray,
    topology: TorsionTopology,
    angles_rad: Sequence[float],
    *,
    centroid_policy: CentroidPolicy = "none",
    strict: bool = True,
    eps_axis: float = 1e-10,
    eps_angle: float = 1e-12,
    inverse: bool = False,
) -> tuple[np.ndarray, TorsionApplyReport]:
    """Apply a full torsion vector with RDKit-compatible positive sign.

    Coordinates are row vectors, so the active column-vector rotation matrix is
    applied as ``v @ R.T``. ``inverse=True`` reverses action order and negates
    the supplied angles, which is the exact inverse of the ordered action list.
    """
    xyz = np.asarray(coords, dtype=np.float64).reshape(-1, 3).copy()
    angles = _validate_lengths(topology, angles_rad)
    if inverse:
        angles = -angles
    center_before = xyz.mean(axis=0) if len(xyz) else np.zeros(3, dtype=np.float64)
    applied = [False] * len(topology.actions)
    failures = [""] * len(topology.actions)
    degenerate = empty = invalid_index = topology_invalid = requested = applied_count = 0

    for tid in _ordered_action_indices(topology, inverse=inverse):
        action = topology.actions[tid]
        angle = float(angles[tid])
        if abs(angle) <= eps_angle:
            failures[tid] = "ZERO_REQUEST"
            continue
        requested += 1
        if not bool(action.topology_valid):
            topology_invalid += 1
            failures[tid] = "TOPOLOGY_INVALID"
            continue
        a, b = map(int, action.oriented_bond)
        group = tuple(int(x) for x in action.rotating_group)
        if a < 0 or b < 0 or a >= len(xyz) or b >= len(xyz) or any(x < 0 or x >= len(xyz) for x in group):
            invalid_index += 1
            failures[tid] = "INVALID_INDEX"
            continue
        if not group:
            empty += 1
            failures[tid] = "EMPTY_GROUP"
            continue
        axis = xyz[b] - xyz[a]
        norm = float(np.linalg.norm(axis))
        if not np.isfinite(norm) or norm <= eps_axis:
            degenerate += 1
            failures[tid] = "DEGENERATE_AXIS"
            continue
        R = _rotation_matrix_column(axis, angle)
        idx = np.asarray(group, dtype=np.int64)
        rel = xyz[idx] - xyz[a]
        xyz[idx] = rel @ R.T + xyz[a]
        applied[tid] = True
        applied_count += 1
        failures[tid] = ""

    center_after_raw = xyz.mean(axis=0) if len(xyz) else center_before
    if centroid_policy == "preserve_heavy_centroid" and len(xyz):
        xyz += center_before - center_after_raw
    elif centroid_policy != "none":
        raise ValueError(f"unsupported centroid_policy={centroid_policy!r}")
    center_after = xyz.mean(axis=0) if len(xyz) else center_before
    silent = max(0, requested - applied_count)
    report = TorsionApplyReport(
        backend="numpy_v2_candidate",
        action_count=len(topology.actions),
        requested_nonzero_count=requested,
        applied_nonzero_count=applied_count,
        silent_noop_count=silent,
        degenerate_axis_count=degenerate,
        empty_group_count=empty,
        invalid_index_count=invalid_index,
        topology_invalid_count=topology_invalid,
        action_applied_mask=tuple(applied),
        action_failure_code=tuple(failures),
        centroid_policy=centroid_policy,
        centroid_shift_norm=float(np.linalg.norm(center_after - center_before)),
    )
    if strict and silent:
        raise ValueError(f"torsion V2 requested {requested} nonzero actions but applied {applied_count}: {report.payload()}")
    return xyz, report


def _rodrigues_torch(points: torch.Tensor, axis_unit: torch.Tensor, angle: torch.Tensor, origin: torch.Tensor) -> torch.Tensor:
    if torch is None:
        raise ImportError("Torch is required for the Torch torsion updater")
    rel = points - origin
    k = axis_unit
    c, s = torch.cos(angle), torch.sin(angle)
    kxp = torch.cross(k.expand_as(rel), rel, dim=-1)
    kdp = (rel * k).sum(dim=-1, keepdim=True)
    return rel * c + kxp * s + k * kdp * (1.0 - c) + origin


def apply_torsion_v2_torch(
    coords: torch.Tensor,
    topology: TorsionTopology,
    angles_rad: torch.Tensor | Sequence[float],
    *,
    centroid_policy: CentroidPolicy = "none",
    strict: bool = True,
    eps_axis: float = 1e-8,
    eps_angle: float = 1e-12,
    inverse: bool = False,
) -> tuple[torch.Tensor, TorsionApplyReport]:
    """Torch parity implementation with explicit no-op accounting."""
    if torch is None:
        raise ImportError("Torch is required for apply_torsion_v2_torch")
    xyz = coords.clone()
    if xyz.ndim != 2 or xyz.shape[-1] != 3:
        raise ValueError("coords must have shape [N,3]")
    angles = torch.as_tensor(angles_rad, dtype=xyz.dtype, device=xyz.device).reshape(-1)
    if int(angles.numel()) != len(topology.actions):
        raise ValueError(f"angles length {angles.numel()} != action count {len(topology.actions)}")
    if not bool(torch.isfinite(angles).all()):
        raise ValueError("angles contain non-finite values")
    if inverse:
        angles = -angles
    center_before = xyz.mean(dim=0) if int(xyz.shape[0]) else torch.zeros(3, dtype=xyz.dtype, device=xyz.device)
    applied = [False] * len(topology.actions)
    failures = [""] * len(topology.actions)
    degenerate = empty = invalid_index = topology_invalid = requested = applied_count = 0

    for tid in _ordered_action_indices(topology, inverse=inverse):
        action = topology.actions[tid]
        angle = angles[tid]
        if float(torch.abs(angle).detach().cpu()) <= eps_angle:
            failures[tid] = "ZERO_REQUEST"
            continue
        requested += 1
        if not bool(action.topology_valid):
            topology_invalid += 1
            failures[tid] = "TOPOLOGY_INVALID"
            continue
        a, b = map(int, action.oriented_bond)
        group = tuple(int(x) for x in action.rotating_group)
        n_atom = int(xyz.shape[0])
        if a < 0 or b < 0 or a >= n_atom or b >= n_atom or any(x < 0 or x >= n_atom for x in group):
            invalid_index += 1
            failures[tid] = "INVALID_INDEX"
            continue
        if not group:
            empty += 1
            failures[tid] = "EMPTY_GROUP"
            continue
        axis = xyz[b] - xyz[a]
        norm = torch.linalg.vector_norm(axis)
        if not bool(torch.isfinite(norm)) or float(norm.detach().cpu()) <= eps_axis:
            degenerate += 1
            failures[tid] = "DEGENERATE_AXIS"
            continue
        idx = torch.as_tensor(group, dtype=torch.long, device=xyz.device)
        xyz[idx] = _rodrigues_torch(xyz[idx], axis / norm, angle, xyz[a])
        applied[tid] = True
        applied_count += 1
        failures[tid] = ""

    center_after_raw = xyz.mean(dim=0) if int(xyz.shape[0]) else center_before
    if centroid_policy == "preserve_heavy_centroid" and int(xyz.shape[0]):
        xyz = xyz + (center_before - center_after_raw)
    elif centroid_policy != "none":
        raise ValueError(f"unsupported centroid_policy={centroid_policy!r}")
    center_after = xyz.mean(dim=0) if int(xyz.shape[0]) else center_before
    silent = max(0, requested - applied_count)
    report = TorsionApplyReport(
        backend="torch_v2_candidate",
        action_count=len(topology.actions),
        requested_nonzero_count=requested,
        applied_nonzero_count=applied_count,
        silent_noop_count=silent,
        degenerate_axis_count=degenerate,
        empty_group_count=empty,
        invalid_index_count=invalid_index,
        topology_invalid_count=topology_invalid,
        action_applied_mask=tuple(applied),
        action_failure_code=tuple(failures),
        centroid_policy=centroid_policy,
        centroid_shift_norm=float(torch.linalg.vector_norm(center_after - center_before).detach().cpu()),
    )
    if strict and silent:
        raise ValueError(f"torsion V2 requested {requested} nonzero actions but applied {applied_count}: {report.payload()}")
    return xyz, report
