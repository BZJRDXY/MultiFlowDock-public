from __future__ import annotations

import math
from typing import Optional

import torch


def rodrigues_rotate(points: torch.Tensor, axis_unit: torch.Tensor, angle: torch.Tensor, origin: torch.Tensor) -> torch.Tensor:
    """Rotate `points` around an axis by `angle` (radians) using Rodrigues.

    points: [N,3]
    axis_unit: [3] unit vector
    angle: scalar tensor
    origin: [3] a point on the axis
    """
    p = points - origin
    k = axis_unit
    cos_t = torch.cos(angle)
    sin_t = torch.sin(angle)
    # p_rot = p*cos + (k x p)*sin + k*(k·p)*(1-cos)
    kxp = torch.cross(k.expand_as(p), p, dim=-1)
    kdp = (p * k).sum(-1, keepdim=True)
    p_rot = p * cos_t + kxp * sin_t + k * kdp * (1.0 - cos_t)
    return p_rot + origin


def apply_torsions_inplace(
    xyz: torch.Tensor,
    rotatable_bonds: torch.Tensor,
    torsion_group_tid: torch.Tensor,
    torsion_group_index: torch.Tensor,
    angles: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Apply torsion rotations to ligand atoms.

    All indices are *global* (batch-flattened) atom indices.

    xyz: [A,3] (will be modified in-place)
    rotatable_bonds: [T,2] bond atom indices
    torsion_group_tid: [M] torsion id for each group membership
    torsion_group_index: [M] atom index for each membership
    angles: [T] torsion angle increments (radians)

    Returns xyz (same object).
    """
    if rotatable_bonds.numel() == 0:
        return xyz
    T = rotatable_bonds.shape[0]
    assert angles.shape[0] == T

    # Group memberships per torsion id.
    # We keep a simple loop over torsions; CASF ligands are small (T typically <= 40).
    for tid in range(T):
        ang = angles[tid]
        if torch.abs(ang) < 1e-12:
            continue
        a0 = int(rotatable_bonds[tid, 0].item())
        a1 = int(rotatable_bonds[tid, 1].item())
        p0 = xyz[a0]
        p1 = xyz[a1]
        axis = p1 - p0
        n = torch.linalg.norm(axis)
        if float(n) < eps:
            continue
        axis_unit = axis / n
        mask = torsion_group_tid == tid
        if not bool(mask.any()):
            continue
        idx = torsion_group_index[mask]
        pts = xyz[idx]
        xyz[idx] = rodrigues_rotate(pts, axis_unit, ang, origin=p0)
    return xyz


def torsion_velocity_for_group(
    xyz: torch.Tensor,
    bond: torch.Tensor,
    group_idx: torch.Tensor,
    theta_dot: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute induced velocities for atoms in `group_idx` from torsion angular velocity.

    xyz: [A,3]
    bond: [2] atom indices (a0,a1)
    group_idx: [G] atom indices
    theta_dot: scalar
    Returns vel: [G,3]
    """
    a0 = int(bond[0].item())
    a1 = int(bond[1].item())
    p0 = xyz[a0]
    p1 = xyz[a1]
    axis = p1 - p0
    n = torch.linalg.norm(axis)
    if float(n) < eps:
        return torch.zeros((group_idx.shape[0], 3), device=xyz.device, dtype=xyz.dtype)
    axis_unit = axis / n
    pts = xyz[group_idx]
    r = pts - p0
    # component perpendicular to axis
    r_perp = r - (r * axis_unit).sum(-1, keepdim=True) * axis_unit
    vel_dir = torch.cross(axis_unit.expand_as(r_perp), r_perp, dim=-1)
    return theta_dot * vel_dir


def wrap_angle_rad(x: torch.Tensor) -> torch.Tensor:
    """Wrap to (-pi, pi]."""
    return (x + math.pi) % (2 * math.pi) - math.pi
