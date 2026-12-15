"""Shared signed-dihedral conventions for ligand torsion data and training.

The canonical project convention is the RDKit signed dihedral convention.  It
is also the convention whose positive increment is produced by
``apply_torsions_inplace`` for the graph-oriented ``i-a-b-j`` quad.
"""

from __future__ import annotations

import math
from typing import Any, Sequence, Tuple

import numpy as np
try:  # NumPy-only preprocessing/audits must not require a Torch install.
    import torch
except Exception:  # pragma: no cover - exercised in lightweight build envs
    torch = None


RDKIT_TORSION_SIDECAR_V01 = "rdkit_torsion_sidecar_v0.1"
RDKIT_TORSION_SIDECAR_V02 = "rdkit_torsion_sidecar_v0.2"
LEGACY_CRYSTAL_CONVENTION = "project_custom_pi_minus_rdkit"
RDKIT_SIGNED_DIHEDRAL_CONVENTION = "rdkit_signed_dihedral"


def wrap_to_pi(value: Any) -> Any:
    if torch is not None and torch.is_tensor(value):
        return torch.atan2(torch.sin(value), torch.cos(value))
    if isinstance(value, np.ndarray):
        return np.arctan2(np.sin(value), np.cos(value))
    x = float(value)
    return math.atan2(math.sin(x), math.cos(x))


def convert_theta_convention(value: Any, source: str, target: str = RDKIT_SIGNED_DIHEDRAL_CONVENTION) -> Any:
    source = str(source or "").strip()
    target = str(target or "").strip()
    if source == target:
        return value.clone() if torch is not None and torch.is_tensor(value) else np.array(value, copy=True) if isinstance(value, np.ndarray) else value
    if {source, target} == {LEGACY_CRYSTAL_CONVENTION, RDKIT_SIGNED_DIHEDRAL_CONVENTION}:
        if isinstance(value, (list, tuple)):
            value = np.asarray(value)
        return wrap_to_pi(math.pi - value)
    raise ValueError(f"unsupported torsion theta convention conversion: {source!r} -> {target!r}")


def signed_dihedral_from_points_torch(points: torch.Tensor, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return RDKit-convention signed dihedrals and validity for ``[...,4,3]`` points."""
    if torch is None:
        raise ImportError("Torch is required for signed_dihedral_from_points_torch")
    pts = points.to(torch.float32)
    b0 = pts[..., 0, :] - pts[..., 1, :]
    b1 = pts[..., 2, :] - pts[..., 1, :]
    b2 = pts[..., 3, :] - pts[..., 2, :]
    b1_norm = torch.linalg.vector_norm(b1, dim=-1, keepdim=True)
    b1u = b1 / b1_norm.clamp_min(eps)
    v = b0 - (b0 * b1u).sum(dim=-1, keepdim=True) * b1u
    w = b2 - (b2 * b1u).sum(dim=-1, keepdim=True) * b1u
    v_norm = torch.linalg.vector_norm(v, dim=-1)
    w_norm = torch.linalg.vector_norm(w, dim=-1)
    x = (v * w).sum(dim=-1)
    y = (torch.cross(b1u, v, dim=-1) * w).sum(dim=-1)
    angle = torch.atan2(y, x)
    valid = (
        torch.isfinite(pts).all(dim=-1).all(dim=-1)
        & (b1_norm.squeeze(-1) > eps)
        & (v_norm > eps)
        & (w_norm > eps)
        & torch.isfinite(angle)
    )
    return angle, valid


def signed_dihedral_from_coords_torch(pos: torch.Tensor, quads: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if torch is None:
        raise ImportError("Torch is required for signed_dihedral_from_coords_torch")
    quads = quads.to(device=pos.device, dtype=torch.long).view(-1, 4)
    n_atom = int(pos.shape[0])
    index_valid = (quads >= 0).all(dim=-1) & (quads < n_atom).all(dim=-1)
    safe = quads.clamp(min=0, max=max(0, n_atom - 1))
    angle, geom_valid = signed_dihedral_from_points_torch(pos[safe])
    return angle, index_valid & geom_valid


def signed_dihedral_from_points_numpy(points: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(points, dtype=np.float64)
    b0 = pts[..., 0, :] - pts[..., 1, :]
    b1 = pts[..., 2, :] - pts[..., 1, :]
    b2 = pts[..., 3, :] - pts[..., 2, :]
    b1_norm = np.linalg.norm(b1, axis=-1, keepdims=True)
    b1u = b1 / np.maximum(b1_norm, eps)
    v = b0 - np.sum(b0 * b1u, axis=-1, keepdims=True) * b1u
    w = b2 - np.sum(b2 * b1u, axis=-1, keepdims=True) * b1u
    v_norm = np.linalg.norm(v, axis=-1)
    w_norm = np.linalg.norm(w, axis=-1)
    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1u, v) * w, axis=-1)
    angle = np.arctan2(y, x)
    valid = (
        np.isfinite(pts).all(axis=-1).all(axis=-1)
        & (b1_norm[..., 0] > eps)
        & (v_norm > eps)
        & (w_norm > eps)
        & np.isfinite(angle)
    )
    return angle, valid


def signed_dihedral_from_coords_numpy(coords: np.ndarray, quads: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    coords = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    quads = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    n_atom = int(coords.shape[0])
    index_valid = np.all((quads >= 0) & (quads < n_atom), axis=-1)
    safe = np.clip(quads, 0, max(0, n_atom - 1))
    angle, geom_valid = signed_dihedral_from_points_numpy(coords[safe])
    return angle, index_valid & geom_valid


def fallback_pool_row_uses_crystal_convention(source: str) -> bool:
    text = str(source or "").strip().lower()
    return "crystal" in text and "fallback" in text
