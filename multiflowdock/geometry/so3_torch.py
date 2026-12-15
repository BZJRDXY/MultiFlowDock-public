from __future__ import annotations

import math
from typing import Tuple

import torch


def _skew(w: torch.Tensor) -> torch.Tensor:
    """w: [..., 3] -> skew-symmetric matrix [..., 3, 3]."""
    wx, wy, wz = w.unbind(-1)
    O = torch.zeros_like(wx)
    return torch.stack(
        [
            torch.stack([O, -wz, wy], dim=-1),
            torch.stack([wz, O, -wx], dim=-1),
            torch.stack([-wy, wx, O], dim=-1),
        ],
        dim=-2,
    )


def axis_angle_to_matrix(w: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Exponential map so(3)->SO(3).

    w: [...,3] axis-angle vector (angle = ||w|| in radians)
    returns: [...,3,3] rotation matrix
    """
    theta = torch.linalg.norm(w, dim=-1, keepdim=True).clamp_min(eps)
    k = w / theta
    K = _skew(k)
    I = torch.eye(3, device=w.device, dtype=w.dtype).expand(w.shape[:-1] + (3, 3))
    sin_t = torch.sin(theta)[..., None]  # [...,1,1]
    cos_t = torch.cos(theta)[..., None]
    return I + sin_t * K + (1.0 - cos_t) * (K @ K)


def matrix_to_axis_angle(R: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Log map SO(3)->so(3) as axis-angle vector.

    R: [...,3,3]
    returns w: [...,3]
    """
    # Clamp trace to valid range.
    tr = (R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]).clamp(-1.0, 3.0)
    cos_theta = ((tr - 1.0) / 2.0).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    theta = torch.acos(cos_theta)
    # For small angles, use first-order approximation.
    small = theta < 1e-4
    w = torch.zeros(R.shape[:-2] + (3,), device=R.device, dtype=R.dtype)
    if small.any():
        # w ~ vee(R - R^T)/2
        Rt = R.transpose(-1, -2)
        vee = torch.stack(
            [
                (R[..., 2, 1] - Rt[..., 2, 1]),
                (R[..., 0, 2] - Rt[..., 0, 2]),
                (R[..., 1, 0] - Rt[..., 1, 0]),
            ],
            dim=-1,
        )
        w_small = 0.5 * vee
        w = torch.where(small[..., None], w_small, w)

    if (~small).any():
        denom = (2.0 * torch.sin(theta)).clamp_min(eps)
        wx = (R[..., 2, 1] - R[..., 1, 2]) / denom
        wy = (R[..., 0, 2] - R[..., 2, 0]) / denom
        wz = (R[..., 1, 0] - R[..., 0, 1]) / denom
        axis = torch.stack([wx, wy, wz], dim=-1)
        w_large = axis * theta[..., None]
        w = torch.where((~small)[..., None], w_large, w)
    return w


def random_rotation_matrix(batch: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Sample uniform random rotations using random unit quaternions."""
    u1 = torch.rand((batch,), device=device, dtype=dtype)
    u2 = torch.rand((batch,), device=device, dtype=dtype)
    u3 = torch.rand((batch,), device=device, dtype=dtype)
    q1 = torch.sqrt(1 - u1) * torch.sin(2 * math.pi * u2)
    q2 = torch.sqrt(1 - u1) * torch.cos(2 * math.pi * u2)
    q3 = torch.sqrt(u1) * torch.sin(2 * math.pi * u3)
    q4 = torch.sqrt(u1) * torch.cos(2 * math.pi * u3)
    # quaternion (x,y,z,w)
    x, y, z, w = q1, q2, q3, q4
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    R = torch.stack(
        [
            torch.stack([1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)], dim=-1),
            torch.stack([2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)], dim=-1),
            torch.stack([2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)], dim=-1),
        ],
        dim=-2,
    )
    return R


def rotate_points(R: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Apply rotation R to points x.

    R: [...,3,3], x: [...,3]
    """
    return torch.einsum('...ij,...j->...i', R, x)

def random_axis_angle(
    n: int | tuple[int, ...],
    device: torch.device | None = None,
    generator: torch.Generator | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Sample *approximately uniform* rotations in axis-angle representation.

    Returns:
        aa: (n, 3) axis-angle vectors, where direction is axis and norm is angle (radians).
    Notes:
        Uses Shoemake's method to sample a uniform random quaternion, then converts to axis-angle.
        This is suitable for initialization / corruption steps.
    """
    if device is None:
        device = torch.device("cpu")

    # Allow passing either an int (number of samples) or an explicit shape tuple.
    shape = (n,) if isinstance(n, int) else tuple(n)

    # torch.rand(...) does not accept generator=None in some PyTorch builds.
    def _rand(size: tuple[int, ...]) -> torch.Tensor:
        if generator is None:
            return torch.rand(size, device=device, dtype=dtype)
        return torch.rand(size, device=device, dtype=dtype, generator=generator)

    # u1,u2,u3 ~ U(0,1)
    u1 = _rand(shape)
    u2 = _rand(shape)
    u3 = _rand(shape)
    two_pi = 2.0 * math.pi

    # Quaternion (x,y,z,w)
    qx = torch.sqrt(1.0 - u1) * torch.sin(two_pi * u2)
    qy = torch.sqrt(1.0 - u1) * torch.cos(two_pi * u2)
    qz = torch.sqrt(u1) * torch.sin(two_pi * u3)
    qw = torch.sqrt(u1) * torch.cos(two_pi * u3)

    # Convert to axis-angle
    # theta = 2 * arccos(w)
    qw_clamped = torch.clamp(qw, -1.0, 1.0)
    theta = 2.0 * torch.acos(qw_clamped)
    sin_half = torch.sqrt(torch.clamp(1.0 - qw_clamped * qw_clamped, min=0.0))

    # axis = q_xyz / sin(theta/2); handle small angle
    eps = 1e-8
    inv = 1.0 / torch.clamp(sin_half, min=eps)
    axis = torch.stack([qx, qy, qz], dim=-1) * inv.unsqueeze(-1)
    aa = axis * theta.unsqueeze(-1)
    # For very small angles, return near-zero
    aa = torch.where((theta.unsqueeze(-1) < 1e-6), torch.zeros_like(aa), aa)
    return aa
