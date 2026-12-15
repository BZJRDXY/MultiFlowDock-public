from __future__ import annotations

import math
from typing import Optional

import torch

from .torsion_torch import rodrigues_rotate


def wrap_angle_rad(x: torch.Tensor) -> torch.Tensor:
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def build_chi_from_sidecar(
    chi_init_deg: Optional[torch.Tensor],
    *,
    dtype: Optional[torch.dtype] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Convert sidecar chi initialization angles (degrees) to radians.

    Returns an empty tensor when ``chi_init_deg`` is missing.
    """
    if chi_init_deg is None or (not torch.is_tensor(chi_init_deg)):
        dev = device if device is not None else torch.device("cpu")
        dt = dtype if dtype is not None else torch.float32
        return torch.zeros((0,), device=dev, dtype=dt)
    out = chi_init_deg.to(
        device=device if device is not None else chi_init_deg.device,
        dtype=torch.float32,
    )
    out = out * (math.pi / 180.0)
    if dtype is not None:
        out = out.to(dtype=dtype)
    return out


def _as_bool_mask(x: Optional[torch.Tensor], n: int, device: torch.device) -> torch.Tensor:
    if x is None or (not torch.is_tensor(x)) or int(x.numel()) != n:
        return torch.ones((n,), device=device, dtype=torch.bool)
    return x.to(device=device).view(n).bool()


def _safe_ptr(chi_atom_ptr: Optional[torch.Tensor], num_chi: int, device: torch.device) -> torch.Tensor:
    if chi_atom_ptr is None or (not torch.is_tensor(chi_atom_ptr)):
        return torch.zeros((num_chi + 1,), device=device, dtype=torch.long)
    ptr = chi_atom_ptr.to(device=device, dtype=torch.long).view(-1)
    if ptr.numel() == num_chi + 1:
        return ptr
    if ptr.numel() < num_chi + 1:
        fill = int(ptr[-1].item()) if ptr.numel() > 0 else 0
        pad = torch.full((num_chi + 1 - ptr.numel(),), fill, device=device, dtype=torch.long)
        return torch.cat([ptr, pad], dim=0)
    return ptr[: num_chi + 1]


def apply_protein_chi_delta(
    flex_atom_pos_base: torch.Tensor,
    chi_delta: torch.Tensor,
    chi_axis_bond_index: torch.Tensor,
    chi_atom_index: torch.Tensor,
    chi_atom_ptr: torch.Tensor,
    *,
    chi_mask: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Apply side-chain chi deltas to flex atom coordinates.

    All indices are assumed to be global flex-atom indices already offset by batch collate.
    The function clones ``flex_atom_pos_base`` and returns the rotated coordinates.
    """
    xyz = flex_atom_pos_base.clone()
    if (not torch.is_tensor(chi_delta)) or int(chi_delta.numel()) == 0:
        return xyz

    num_chi = int(chi_delta.numel())
    device = xyz.device
    chi_delta = chi_delta.to(device=device, dtype=xyz.dtype).view(num_chi)
    axis = chi_axis_bond_index.to(device=device, dtype=torch.long).view(num_chi, 2)
    members = chi_atom_index.to(device=device, dtype=torch.long).view(-1)
    ptr = _safe_ptr(chi_atom_ptr, num_chi, device)
    mask = _as_bool_mask(chi_mask, num_chi, device)

    n_atom = int(xyz.shape[0])
    for cid in range(num_chi):
        if not bool(mask[cid]):
            continue
        ang = chi_delta[cid]
        if not ang.requires_grad and bool(torch.abs(ang) < 1e-12):
            continue
        a0 = int(axis[cid, 0].item())
        a1 = int(axis[cid, 1].item())
        if a0 < 0 or a1 < 0 or a0 >= n_atom or a1 >= n_atom:
            continue
        lo = int(ptr[cid].item())
        hi = int(ptr[cid + 1].item())
        if hi <= lo:
            continue
        idx = members[lo:hi]
        if idx.numel() == 0:
            continue
        keep = (idx >= 0) & (idx < n_atom)
        if not bool(keep.any()):
            continue
        idx = idx[keep]
        p0 = xyz[a0]
        p1 = xyz[a1]
        ax = p1 - p0
        n = torch.linalg.norm(ax)
        if float(n.detach()) < eps:
            continue
        axis_unit = ax / n
        rotated = rodrigues_rotate(xyz[idx], axis_unit, ang, origin=p0)
        xyz = xyz.index_copy(0, idx, rotated)
    return xyz


def apply_protein_chi_angles(
    flex_atom_pos_base: torch.Tensor,
    chi_angles: torch.Tensor,
    chi_init_deg: Optional[torch.Tensor],
    chi_axis_bond_index: torch.Tensor,
    chi_atom_index: torch.Tensor,
    chi_atom_ptr: torch.Tensor,
    *,
    chi_mask: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Rebuild flex atom positions from absolute chi angles in radians."""
    chi0 = build_chi_from_sidecar(
        chi_init_deg,
        dtype=flex_atom_pos_base.dtype,
        device=flex_atom_pos_base.device,
    )
    if chi0.numel() == 0:
        return flex_atom_pos_base.clone()

    chi_angles = chi_angles.to(
        device=flex_atom_pos_base.device,
        dtype=flex_atom_pos_base.dtype,
    ).view(-1)
    n = min(int(chi0.numel()), int(chi_angles.numel()))
    if n == 0:
        return flex_atom_pos_base.clone()

    delta = wrap_angle_rad(chi_angles[:n] - chi0[:n])
    return apply_protein_chi_delta(
        flex_atom_pos_base,
        delta,
        chi_axis_bond_index[:n],
        chi_atom_index,
        chi_atom_ptr[: n + 1],
        chi_mask=chi_mask[:n] if torch.is_tensor(chi_mask) else chi_mask,
        eps=eps,
    )


def rebuild_flex_atom_pos_from_chi(
    flex_atom_pos_base: torch.Tensor,
    chi_angles: torch.Tensor,
    chi_init_deg: Optional[torch.Tensor],
    chi_axis_bond_index: torch.Tensor,
    chi_atom_index: torch.Tensor,
    chi_atom_ptr: torch.Tensor,
    *,
    chi_mask: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Main entry point used by FM / trainer / model code paths."""
    return apply_protein_chi_angles(
        flex_atom_pos_base=flex_atom_pos_base,
        chi_angles=chi_angles,
        chi_init_deg=chi_init_deg,
        chi_axis_bond_index=chi_axis_bond_index,
        chi_atom_index=chi_atom_index,
        chi_atom_ptr=chi_atom_ptr,
        chi_mask=chi_mask,
        eps=eps,
    )
