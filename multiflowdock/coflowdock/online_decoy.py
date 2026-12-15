from __future__ import annotations

"""Online CoFlow endpoint decoy construction.

The decoy state is a training corruption only: it uses v04 apo-to-holo sidecar
labels to create a current state and endpoint targets, but the model forward
receives only the current ligand/protein coordinates plus ordinary features.
"""

from dataclasses import dataclass
from typing import Any

import torch

from multiflowdock.geometry.so3_torch import matrix_to_axis_angle
from multiflowdock.geometry.protein_chi_torch import build_chi_from_sidecar, rebuild_flex_atom_pos_from_chi, wrap_angle_rad


@dataclass
class CoFlowOnlineDecoyBatch:
    lig_pos_t: torch.Tensor
    prot_res_pos_t: torch.Tensor
    # CoFlow protein-flex current state.  These are optional only for backward
    # compatibility with legacy caches; v05/P0 CoFlow training is expected to
    # provide them so the flex branch can emit preds.chi_dot.
    chi_t: torch.Tensor | None
    flex_atom_pos_t: torch.Tensor | None
    chi_enable_mask: torch.Tensor | None
    chi_core_mask: torch.Tensor | None
    chi_outer_mask: torch.Tensor | None
    chi_target: torch.Tensor | None
    chi_loss_weight: torch.Tensor | None
    t: torch.Tensor
    v_trans_target: torch.Tensor
    omega_target: torch.Tensor
    theta_target: torch.Tensor
    res_tr_target: torch.Tensor
    res_rot_target: torch.Tensor
    res_loss_weight: torch.Tensor | None
    region_type_by_res: torch.Tensor | None
    sample_mask: torch.Tensor
    lig_mask: torch.Tensor
    torsion_mask: torch.Tensor
    res_mask: torch.Tensor
    stable_res_mask: torch.Tensor
    atom_batch: torch.Tensor
    torsion_batch: torch.Tensor
    res_batch: torch.Tensor
    stats: dict[str, float]


def _to_device(v: Any, device: torch.device, dtype: torch.dtype | None = None) -> Any:
    if torch.is_tensor(v):
        if dtype is None:
            return v.to(device=device, non_blocking=True)
        return v.to(device=device, dtype=dtype, non_blocking=True)
    return v


def _tensor(batch: Any, name: str, device: torch.device, dtype: torch.dtype | None = None):
    if not hasattr(batch, name):
        return None
    v = getattr(batch, name)
    if v is None or not torch.is_tensor(v):
        return None
    return _to_device(v, device, dtype)


def _bool_field(batch: Any, name: str, device: torch.device, shape: tuple[int, ...], default: bool = False) -> torch.Tensor:
    v = _tensor(batch, name, device, None)
    if v is None or tuple(v.shape) != tuple(shape):
        return torch.full(shape, bool(default), device=device, dtype=torch.bool)
    return v.to(device=device).bool()


def _scatter_mean(x: torch.Tensor, index: torch.Tensor, dim_size: int, eps: float = 1e-8) -> torch.Tensor:
    if x.numel() == 0:
        return x.new_zeros((dim_size,) + x.shape[1:])
    out = x.new_zeros((dim_size,) + x.shape[1:])
    cnt = x.new_zeros((dim_size, 1))
    out.index_add_(0, index.long(), x)
    cnt.index_add_(0, index.long(), torch.ones((x.shape[0], 1), device=x.device, dtype=x.dtype))
    return out / cnt.clamp_min(eps)


def _pick_atom_pos(batch: Any, names: tuple[str, ...], device: torch.device, dtype: torch.dtype, fallback: torch.Tensor) -> torch.Tensor:
    for name in names:
        v = _tensor(batch, name, device, dtype)
        if v is not None and tuple(v.shape) == tuple(fallback.shape):
            return v
    return fallback


def _dihedral_from_quads(x: torch.Tensor, quads: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    T = int(quads.shape[0]) if torch.is_tensor(quads) else 0
    if T <= 0:
        return x.new_zeros((0,)), torch.zeros((0,), device=x.device, dtype=torch.bool)
    q = quads.to(device=x.device, dtype=torch.long).view(-1, 4)
    theta = x.new_zeros((int(q.shape[0]),))
    valid = (q >= 0).all(dim=1) & (q < int(x.shape[0])).all(dim=1)
    idx = torch.nonzero(valid, as_tuple=False).view(-1)
    out_valid = torch.zeros_like(valid)
    if int(idx.numel()) <= 0:
        return theta, out_valid
    qq = q[idx]
    p0, p1, p2, p3 = x[qq[:, 0]], x[qq[:, 1]], x[qq[:, 2]], x[qq[:, 3]]
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1_norm = b1.norm(dim=-1, keepdim=True)
    b1n = b1 / b1_norm.clamp_min(1e-8)
    v = b0 - (b0 * b1n).sum(dim=-1, keepdim=True) * b1n
    w = b2 - (b2 * b1n).sum(dim=-1, keepdim=True) * b1n
    nondeg = (
        (b1_norm.view(-1) > 1e-8)
        & (v.norm(dim=-1) > 1e-8)
        & (w.norm(dim=-1) > 1e-8)
        & torch.isfinite(v).all(dim=-1)
        & torch.isfinite(w).all(dim=-1)
    )
    if bool(nondeg.any()):
        xval = (v[nondeg] * w[nondeg]).sum(dim=-1)
        yval = (torch.cross(b1n[nondeg], v[nondeg], dim=-1) * w[nondeg]).sum(dim=-1)
        theta_valid = torch.atan2(yval, xval).to(dtype=theta.dtype)
        theta[idx[nondeg]] = theta_valid
        out_valid[idx[nondeg]] = True
    return theta, out_valid


def _sidecar_lig_torsion_target(
    batch: Any,
    *,
    torsion_batch: torch.Tensor,
    noise_level: torch.Tensor,
    endpoint_mode: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, bool, float]:
    theta_target = torch.zeros_like(torsion_batch, dtype=dtype, device=device)
    torsion_delta = _tensor(batch, "coflow_v05_target_lig_tor", device, dtype)
    source_v05 = 0.0
    if torsion_delta is not None and tuple(torsion_delta.shape) != tuple(theta_target.shape):
        torsion_delta = None
    if torsion_delta is not None and float(torsion_delta.detach().abs().sum().item()) <= 0.0:
        torsion_delta = None
    if torsion_delta is None:
        torsion_delta = _tensor(batch, "coflow_ligand_torsion_delta_unwrapped_deg", device, dtype)
    if torsion_delta is None or tuple(torsion_delta.shape) != tuple(theta_target.shape):
        torsion_delta = _tensor(batch, "coflow_ligand_torsion_delta_deg", device, dtype)
    if torsion_delta is None or tuple(torsion_delta.shape) != tuple(theta_target.shape):
        return theta_target, False, source_v05
    if hasattr(batch, "coflow_v05_target_lig_tor") and torch.is_tensor(getattr(batch, "coflow_v05_target_lig_tor")) and tuple(getattr(batch, "coflow_v05_target_lig_tor").shape) == tuple(theta_target.shape):
        theta_target = torsion_delta
        source_v05 = 1.0
    else:
        theta_target = torsion_delta * (3.141592653589793 / 180.0)
    if endpoint_mode and torsion_batch.numel() == theta_target.numel():
        B = int(noise_level.numel())
        theta_target = theta_target * noise_level[torsion_batch.clamp(min=0, max=max(B - 1, 0))].to(dtype=dtype)
    return theta_target, True, source_v05


def _masked_abs_mean(x: torch.Tensor, mask: torch.Tensor) -> float:
    try:
        m = mask.to(device=x.device, dtype=torch.bool)
        if not bool(m.any()):
            return 0.0
        return float(x.detach().to(torch.float32).abs()[m].mean().item())
    except Exception:
        return 0.0


def _masked_sign_agree(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> float:
    try:
        m = mask.to(device=a.device, dtype=torch.bool) & torch.isfinite(a) & torch.isfinite(b) & (a.abs() > eps) & (b.abs() > eps)
        if not bool(m.any()):
            return 0.0
        return float((torch.sign(a[m]) == torch.sign(b[m])).to(torch.float32).mean().item())
    except Exception:
        return 0.0


def _infer_chi_slot_from_res_index(chi_res_index: torch.Tensor) -> torch.Tensor:
    """Infer chi1/2/3/4 slot from the packed flex-topology ordering.

    The collated sidecar stores one row per flex chi and a residue index for each
    row.  Consecutive entries belonging to the same residue correspond to chi
    slots in order.  This mirrors the loss-side inference and avoids using
    chi_res_local_index, which is a residue-local id rather than a chi slot.
    """
    if chi_res_index.numel() == 0:
        return chi_res_index.new_zeros((0,), dtype=torch.long)
    chi_res = chi_res_index.long().view(-1)
    ar = torch.arange(int(chi_res.numel()), device=chi_res.device, dtype=torch.long)
    group_start_flag = torch.ones_like(chi_res, dtype=torch.bool)
    group_start_flag[1:] = chi_res[1:] != chi_res[:-1]
    group_start = torch.cummax(torch.where(group_start_flag, ar, torch.zeros_like(ar)), dim=0).values
    slot = ar - group_start
    return torch.where(chi_res >= 0, slot, torch.full_like(slot, -1))


def _build_coflow_chi_state(
    batch: Any,
    *,
    t: torch.Tensor,
    sample_mask: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    cfg: Any,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """Construct CoFlow chi_t/flex_atom_pos_t and chi supervision targets.

    Existing v04 sidecars store apo chi initialization and apo->holo chi deltas
    at residue-slot level.  For model.forward, however, the flex branch expects
    a current absolute chi angle for every packed flex-chi entry plus rebuilt
    flexible atom coordinates.  This function aligns the residue-slot target to
    the packed flex-chi entries and creates the current state.

    Time convention follows the existing ligand/residue CoFlow decoy:
      t -> 1 means close to holo endpoint;
      t -> 0 means close to apo/template source.
    Therefore chi_t = chi_apo + t * delta_apo_to_holo.  In velocity mode the
    target is the path velocity, delta_apo_to_holo; in endpoint mode the target
    is the one-step residual, chi_holo - chi_t.
    """
    z = torch.zeros((0,), device=device, dtype=dtype)
    zb = torch.zeros((0,), device=device, dtype=torch.bool)
    stats: dict[str, float] = {
        "chi_state_n": 0.0,
        "chi_state_valid_n": 0.0,
        "chi_state_flex_atom_ok": 0.0,
        "chi_state_target_abs": 0.0,
        "chi_state_target_source_v05": 0.0,
    }

    chi_init_deg = _tensor(batch, "chi_init_deg", device, dtype)
    chi_res_index = _tensor(batch, "chi_res_index", device, torch.long)
    chi_batch = _tensor(batch, "chi_batch", device, torch.long)
    chi_valid = _tensor(batch, "chi_valid", device, None)
    C = int(chi_init_deg.numel()) if torch.is_tensor(chi_init_deg) else 0
    v05_target = _tensor(batch, "coflow_v05_target_chi_by_flex_chi", device, dtype)
    v05_delta = _tensor(batch, "coflow_v05_chi_delta_by_flex_chi", device, dtype)
    v05_apo = _tensor(batch, "coflow_v05_chi_apo_by_flex_chi", device, dtype)
    v05_holo = _tensor(batch, "coflow_v05_chi_holo_by_flex_chi", device, dtype)
    v05_valid = _tensor(batch, "coflow_v05_chi_valid_by_flex_chi", device, None)
    v05_gate = _tensor(batch, "coflow_v05_chi_gate_by_flex_chi", device, None)
    v05_weight = _tensor(batch, "coflow_v05_chi_loss_weight_by_flex_chi", device, dtype)
    v05_ok = (
        C > 0
        and torch.is_tensor(v05_valid)
        and int(v05_valid.numel()) == C
        and int(v05_valid.bool().sum().item()) > 0
        and (
            (torch.is_tensor(v05_target) and int(v05_target.numel()) == C)
            or (torch.is_tensor(v05_delta) and int(v05_delta.numel()) == C)
        )
    )
    chi_delta_deg = _tensor(batch, "coflow_chi_delta_unwrapped_deg", device, dtype)
    if chi_delta_deg is None or chi_delta_deg.ndim != 2 or int(chi_delta_deg.shape[-1]) < 1:
        chi_delta_deg = _tensor(batch, "coflow_chi_delta_deg", device, dtype)
    if (
        chi_init_deg is None
        or chi_res_index is None
        or ((not v05_ok) and (chi_delta_deg is None or chi_delta_deg.ndim != 2))
        or int(chi_init_deg.numel()) == 0
        or int(chi_res_index.numel()) != int(chi_init_deg.numel())
    ):
        return z, None, zb, zb, zb, z, z, stats

    if v05_ok and torch.is_tensor(v05_apo) and int(v05_apo.numel()) == C:
        chi_apo = v05_apo.to(device=device, dtype=dtype).view(-1)
    else:
        chi_apo = build_chi_from_sidecar(chi_init_deg, dtype=dtype, device=device).view(-1)
    if int(chi_apo.numel()) != C:
        return z, None, zb, zb, zb, z, z, stats

    if v05_ok:
        if torch.is_tensor(v05_delta) and int(v05_delta.numel()) == C:
            delta = v05_delta.to(device=device, dtype=dtype).view(-1)
        else:
            delta = v05_target.to(device=device, dtype=dtype).view(-1)
        stats["chi_state_target_source_v05"] = 1.0
    else:
        slot = _infer_chi_slot_from_res_index(chi_res_index).clamp(min=0, max=max(int(chi_delta_deg.shape[1]) - 1, 0))
        res_idx = chi_res_index.long().clamp(min=0, max=max(int(chi_delta_deg.shape[0]) - 1, 0))
        delta = chi_delta_deg[res_idx, slot].to(dtype=dtype) * (3.141592653589793 / 180.0)
    clip_deg = float(getattr(cfg, "coflow_chi_target_clip_deg", 180.0))
    if clip_deg > 0:
        clip_rad = clip_deg * 3.141592653589793 / 180.0
        delta = delta.clamp(min=-clip_rad, max=clip_rad)

    if chi_batch is not None and int(chi_batch.numel()) == C and int(t.numel()) > 0:
        b = chi_batch.long().clamp(min=0, max=max(int(t.numel()) - 1, 0))
        tau = t[b].to(dtype=dtype)
        use_sample = sample_mask[b]
    else:
        tau = torch.full((C,), float(t.mean().item()) if int(t.numel()) > 0 else 1.0, device=device, dtype=dtype)
        use_sample = torch.ones((C,), device=device, dtype=torch.bool)

    chi_t = wrap_angle_rad(chi_apo + tau * delta)
    if v05_ok and torch.is_tensor(v05_holo) and int(v05_holo.numel()) == C:
        chi_holo = v05_holo.to(device=device, dtype=dtype).view(-1)
    else:
        chi_holo = wrap_angle_rad(chi_apo + delta)
    target_mode = str(getattr(cfg, "coflow_target_mode", "velocity") or "velocity").strip().lower()
    endpoint_mode = target_mode in {"endpoint", "residual", "one_step", "one-step"}
    if (not endpoint_mode) and v05_ok and torch.is_tensor(v05_target) and int(v05_target.numel()) == C:
        chi_target = v05_target.to(device=device, dtype=dtype).view(-1)
    else:
        chi_target = wrap_angle_rad(chi_holo - chi_t) if endpoint_mode else delta

    enable = torch.ones((C,), device=device, dtype=torch.bool)
    if chi_valid is not None and int(chi_valid.numel()) == C:
        enable = enable & chi_valid.to(device=device).bool().view(-1)
    if v05_ok:
        enable = enable & v05_valid.to(device=device).bool().view(-1)
        if torch.is_tensor(v05_gate) and int(v05_gate.numel()) == C:
            enable = enable & v05_gate.to(device=device).bool().view(-1)
    else:
        coflow_chi_valid = _tensor(batch, "coflow_chi_valid", device, None)
        if coflow_chi_valid is not None and tuple(coflow_chi_valid.shape) == tuple(chi_delta_deg.shape):
            enable = enable & coflow_chi_valid.to(device=device).bool()[res_idx, slot]
        coflow_chi_gate = _tensor(batch, "coflow_chi_gate_mask", device, None)
        if coflow_chi_gate is not None and int(coflow_chi_gate.numel()) == int(chi_delta_deg.shape[0]):
            enable = enable & coflow_chi_gate.to(device=device).bool()[res_idx]
    coflow_use_chi = _tensor(batch, "coflow_use_chi_loss", device, None)
    if coflow_use_chi is not None and chi_batch is not None and int(chi_batch.numel()) == C:
        enable = enable & coflow_use_chi.to(device=device).bool()[chi_batch.long().clamp(min=0, max=max(int(coflow_use_chi.numel()) - 1, 0))]
    enable = enable & use_sample
    min_abs_deg = float(getattr(cfg, "coflow_chi_min_abs_deg", 0.0))
    if min_abs_deg > 0:
        enable = enable & (delta.abs() >= (min_abs_deg * 3.141592653589793 / 180.0))
    if torch.is_tensor(v05_weight) and int(v05_weight.numel()) == C:
        chi_loss_weight = v05_weight.to(device=device, dtype=dtype).view(-1).clamp_min(0.0)
    else:
        chi_loss_weight = enable.to(dtype=dtype)

    flex_atom_pos_t = None
    flex_atom_pos_base = _tensor(batch, "flex_atom_pos_gt", device, dtype)
    chi_axis = _tensor(batch, "chi_axis_bond_index", device, torch.long)
    chi_atom_index = _tensor(batch, "chi_atom_index", device, torch.long)
    chi_atom_ptr = _tensor(batch, "chi_atom_ptr", device, torch.long)
    if (
        flex_atom_pos_base is not None
        and chi_axis is not None
        and chi_atom_index is not None
        and chi_atom_ptr is not None
        and int(flex_atom_pos_base.numel()) > 0
        and int(chi_axis.numel()) > 0
    ):
        try:
            flex_atom_pos_t = rebuild_flex_atom_pos_from_chi(
                flex_atom_pos_base=flex_atom_pos_base,
                chi_angles=chi_t,
                chi_init_deg=chi_init_deg,
                chi_axis_bond_index=chi_axis,
                chi_atom_index=chi_atom_index,
                chi_atom_ptr=chi_atom_ptr,
                chi_mask=enable,
            )
            stats["chi_state_flex_atom_ok"] = 1.0
        except Exception:
            # CoFlow chi loss can still train angle velocity without flex atom coords,
            # but the model flex branch needs coords to produce preds.chi_dot.  Keep
            # this as an explicit diagnostic rather than raising inside workers.
            flex_atom_pos_t = None

    n_valid = float(enable.to(torch.float32).sum().item())
    stats.update({
        "chi_state_n": float(C),
        "chi_state_valid_n": n_valid,
        "chi_state_target_abs": float(chi_target.detach().abs()[enable].mean().item()) if n_valid > 0 else 0.0,
        "coflow_target_mode_velocity": 0.0 if endpoint_mode else 1.0,
    })
    # For P0, use the same enabled set as core/outer so the strict current-pose
    # selector cannot silently drop all supervised CoFlow chi entries.
    return chi_t.detach(), flex_atom_pos_t.detach() if torch.is_tensor(flex_atom_pos_t) else None, enable.detach(), enable.detach(), enable.detach(), chi_target.detach(), chi_loss_weight.detach(), stats


def _kabsch_rotvec_per_complex(
    current: torch.Tensor,
    target: torch.Tensor,
    atom_batch: torch.Tensor,
    B: int,
    clip_deg: float,
) -> torch.Tensor:
    out = current.new_zeros((B, 3))
    clip_rad = float(clip_deg) * 3.141592653589793 / 180.0 if float(clip_deg) > 0 else 0.0
    for b in range(B):
        mask = atom_batch == int(b)
        if int(mask.sum().item()) < 3:
            continue
        x = current[mask].to(torch.float32)
        y = target[mask].to(torch.float32)
        x = x - x.mean(dim=0, keepdim=True)
        y = y - y.mean(dim=0, keepdim=True)
        h = x.t().matmul(y)
        try:
            u, _, vh = torch.linalg.svd(h)
            r = vh.transpose(-1, -2).matmul(u.transpose(-1, -2))
            if torch.linalg.det(r) < 0:
                vh = vh.clone()
                vh[-1, :] *= -1.0
                r = vh.transpose(-1, -2).matmul(u.transpose(-1, -2))
            rv = matrix_to_axis_angle(r.unsqueeze(0)).view(3).to(dtype=current.dtype)
        except Exception:
            rv = current.new_zeros((3,))
        if clip_rad > 0:
            n = rv.norm().clamp_min(1e-8)
            rv = rv * (min(float(n.item()), clip_rad) / float(n.item()))
        out[b] = rv
    return out


def build_coflow_online_decoy(batch: Any, cfg: Any, *, device: torch.device, dtype: torch.dtype) -> CoFlowOnlineDecoyBatch:
    """Build a local-refine CoFlow decoy batch from v04 sidecars."""

    atom_batch = _to_device(batch.atom_batch, device).long()
    res_batch = _to_device(batch.res_batch, device).long()
    torsion_batch = _to_device(batch.torsion_batch, device).long()
    B = int(_to_device(batch.n_atom, device).numel())

    sample_mask = _bool_field(batch, "coflow_qc_ok", device, (B,), False)
    sample_mask = sample_mask & _bool_field(batch, "coflow_use_coflow_loss", device, (B,), False)
    if not bool(getattr(cfg, "allow_v04_pt_fallback", True)):
        sample_mask = sample_mask & _bool_field(batch, "coflow_v05_present", device, (B,), False)
    lig_mask = sample_mask & _bool_field(batch, "coflow_use_ligand_endpoint_loss", device, (B,), False)
    res_sample_mask = sample_mask & _bool_field(batch, "coflow_use_protein_frame_loss", device, (B,), False)

    holo_fallback = _tensor(batch, "lig_atom_pos_crystal", device, dtype)
    if holo_fallback is None:
        holo_fallback = _tensor(batch, "lig_atom_pos_proj", device, dtype)
    if holo_fallback is None:
        holo_fallback = _tensor(batch, "lig_atom_pos_seed", device, dtype)
    if holo_fallback is None:
        raise ValueError("PackedBatch has no ligand coordinates usable for CoFlow decoy fallback")
    holo = _pick_atom_pos(batch, ("coflow_v05_target_lig_holo_pos_apo", "coflow_ligand_holo_pos_apo", "lig_atom_pos_crystal", "lig_atom_pos_proj"), device, dtype, holo_fallback)
    template = _pick_atom_pos(
        batch,
        (
            "coflow_ligand_online_decoy_template_pos",
            "coflow_ligand_projected_pos",
            "coflow_ligand_matched_seed_pos",
            "coflow_ligand_seed_pos",
            "lig_atom_pos_seed",
        ),
        device,
        dtype,
        holo,
    )

    t_lo = float(getattr(cfg, "coflow_decoy_t_lo", 0.45))
    t_hi = float(getattr(cfg, "coflow_decoy_t_hi", 0.90))
    if t_hi < t_lo:
        t_lo, t_hi = t_hi, t_lo
    t = torch.empty((B,), device=device, dtype=dtype).uniform_(t_lo, t_hi).clamp(1e-3, 0.999)
    noise_level = (1.0 - t).clamp(0.0, 1.0)
    target_mode = str(getattr(cfg, "coflow_target_mode", "velocity") or "velocity").strip().lower()
    endpoint_mode = target_mode in {"endpoint", "residual", "one_step", "one-step"}

    s_atom = noise_level[atom_batch].view(-1, 1)
    lig_pos_t = holo + s_atom * (template - holo)
    trans_std = float(getattr(cfg, "coflow_decoy_trans_std", 1.5))
    atom_std = float(getattr(cfg, "coflow_decoy_atom_noise_std", 0.15))
    if trans_std > 0:
        center_noise = torch.randn((B, 3), device=device, dtype=dtype) * (trans_std * noise_level).view(-1, 1)
        lig_pos_t = lig_pos_t + center_noise[atom_batch]
    if atom_std > 0:
        lig_pos_t = lig_pos_t + torch.randn_like(lig_pos_t) * (atom_std * s_atom)

    center_cur = _scatter_mean(lig_pos_t, atom_batch, B)
    center_holo = _scatter_mean(holo, atom_batch, B)
    trans_scale = float(getattr(cfg, "trans_scale", 10.0) or 10.0)
    center_residual = center_holo - center_cur
    if endpoint_mode:
        v_trans_target = center_residual / max(trans_scale, 1e-6)
    else:
        path_s = noise_level.view(-1, 1).clamp_min(1e-3)
        v_trans_target = center_residual / path_s / max(trans_scale, 1e-6)
    tr_clip = float(getattr(cfg, "coflow_lig_tr_target_clip", 5.0))
    if tr_clip > 0:
        n = v_trans_target.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        v_trans_target = v_trans_target * (torch.clamp(n, max=tr_clip) / n)

    omega_residual = _kabsch_rotvec_per_complex(
        lig_pos_t.detach(),
        holo.detach(),
        atom_batch,
        B,
        clip_deg=float(getattr(cfg, "coflow_lig_rot_target_clip_deg", 120.0)),
    )
    omega_target = omega_residual if endpoint_mode else omega_residual / noise_level.view(-1, 1).clamp_min(1e-3)
    rot_clip = float(getattr(cfg, "coflow_lig_rot_target_clip_deg", 120.0))
    if rot_clip > 0 and omega_target.numel() > 0:
        clip_rad = rot_clip * 3.141592653589793 / 180.0
        n = omega_target.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        omega_target = omega_target * (torch.clamp(n, max=clip_rad) / n)

    sidecar_theta_target, sidecar_target_available, sidecar_source_v05 = _sidecar_lig_torsion_target(
        batch,
        torsion_batch=torsion_batch,
        noise_level=noise_level,
        endpoint_mode=endpoint_mode,
        device=device,
        dtype=dtype,
    )
    theta_target = sidecar_theta_target.clone()
    target_source_mode = str(getattr(cfg, "coflow_lig_tor_target_mode", "current_geom") or "current_geom").strip().lower()
    if target_source_mode in {"geom", "current", "state", "state_consistent"}:
        target_source_mode = "current_geom"
    if target_source_mode not in {"current_geom", "sidecar"}:
        target_source_mode = "current_geom"

    quads = _tensor(batch, "torsion_dihedral_quads", device, torch.long)
    current_theta, current_theta_valid = _dihedral_from_quads(lig_pos_t, quads)
    holo_theta, holo_theta_valid = _dihedral_from_quads(holo, quads)
    geom_theta_target = torch.zeros_like(theta_target)
    geom_valid = torch.zeros_like(theta_target, dtype=torch.bool)
    if int(current_theta.numel()) == int(theta_target.numel()) and int(holo_theta.numel()) == int(theta_target.numel()):
        geom_valid = current_theta_valid & holo_theta_valid
        residual = wrap_angle_rad(holo_theta.to(torch.float32) - current_theta.to(torch.float32)).to(dtype=dtype)
        if endpoint_mode:
            geom_theta_target = residual
        elif torsion_batch.numel() == theta_target.numel():
            path_s = noise_level[torsion_batch.clamp(min=0, max=max(B - 1, 0))].to(dtype=dtype).clamp_min(1e-3)
            geom_theta_target = residual / path_s
        else:
            geom_valid = torch.zeros_like(geom_valid)
        geom_theta_target = torch.where(geom_valid, geom_theta_target, torch.zeros_like(geom_theta_target))

    if target_source_mode == "current_geom":
        theta_target = geom_theta_target

    tor_clip = float(getattr(cfg, "coflow_lig_torsion_target_clip_deg", 180.0))
    if tor_clip > 0:
        tor_clip_rad = tor_clip * 3.141592653589793 / 180.0
        theta_target = theta_target.clamp(min=-tor_clip_rad, max=tor_clip_rad)
        sidecar_theta_target = sidecar_theta_target.clamp(min=-tor_clip_rad, max=tor_clip_rad)
        geom_theta_target = geom_theta_target.clamp(min=-tor_clip_rad, max=tor_clip_rad)
    torsion_mask = torch.zeros_like(theta_target, dtype=torch.bool)
    torsion_valid = _tensor(batch, "coflow_ligand_torsion_valid", device, None)
    sidecar_valid = torch.zeros_like(theta_target, dtype=torch.bool)
    sidecar_valid_present = torsion_valid is not None and tuple(torsion_valid.shape) == tuple(theta_target.shape)
    if sidecar_valid_present:
        sidecar_valid = torsion_valid.bool()
    if target_source_mode == "current_geom":
        torsion_mask = geom_valid.clone()
        if sidecar_valid_present:
            torsion_mask = torsion_mask & sidecar_valid
    elif sidecar_valid_present:
        torsion_mask = sidecar_valid.clone()
    if torsion_batch.numel() == theta_target.numel():
        torsion_mask = torsion_mask & lig_mask[torsion_batch.clamp(min=0, max=max(B - 1, 0))]
    sidecar_geom_compare_mask = geom_valid & sidecar_valid if sidecar_valid_present else geom_valid
    sidecar_geom_compare_mask = sidecar_geom_compare_mask & torch.isfinite(sidecar_theta_target) & torch.isfinite(geom_theta_target)
    sidecar_geom_diff = wrap_angle_rad(sidecar_theta_target.to(torch.float32) - geom_theta_target.to(torch.float32))
    lig_tor_target_stats = {
        "lig_tor_target_mode_current_geom": 1.0 if target_source_mode == "current_geom" else 0.0,
        "lig_tor_target_mode_sidecar": 1.0 if target_source_mode == "sidecar" else 0.0,
        "lig_tor_target_sidecar_available": 1.0 if sidecar_target_available else 0.0,
        "lig_tor_target_sidecar_source_v05": float(sidecar_source_v05),
        "lig_tor_target_geom_valid_n": float(geom_valid.to(torch.float32).sum().item()),
        "lig_tor_target_sidecar_valid_n": float(sidecar_valid.to(torch.float32).sum().item()) if sidecar_valid_present else 0.0,
        "lig_tor_target_mask_n": float(torsion_mask.to(torch.float32).sum().item()),
        "lig_tor_target_current_geom_abs": _masked_abs_mean(geom_theta_target, geom_valid),
        "lig_tor_target_sidecar_abs": _masked_abs_mean(sidecar_theta_target, sidecar_valid if sidecar_valid_present else geom_valid),
        "lig_tor_target_sidecar_geom_mae": _masked_abs_mean(sidecar_geom_diff, sidecar_geom_compare_mask),
        "lig_tor_target_sidecar_geom_sign_agree": _masked_sign_agree(sidecar_theta_target.to(torch.float32), geom_theta_target.to(torch.float32), sidecar_geom_compare_mask),
    }

    prot_apo = _tensor(batch, "prot_res_pos", device, dtype)
    if prot_apo is None:
        prot_apo = torch.zeros((0, 3), device=device, dtype=dtype)
    holo_res = _tensor(batch, "coflow_holo_res_pos", device, dtype)
    if holo_res is None or tuple(holo_res.shape) != tuple(prot_apo.shape):
        holo_res = prot_apo
    v05_res_tr_pre = _tensor(batch, "coflow_v05_target_res_tr_by_res", device, dtype)
    if (
        v05_res_tr_pre is not None
        and tuple(v05_res_tr_pre.shape) == tuple(prot_apo.shape)
        and float((holo_res - prot_apo).detach().abs().sum().item()) <= 0.0
        and float(v05_res_tr_pre.detach().abs().sum().item()) > 0.0
    ):
        holo_res = prot_apo + v05_res_tr_pre
    res_valid = _bool_field(batch, "coflow_holo_res_valid", device, (prot_apo.shape[0],), False)
    frame_valid = _bool_field(batch, "coflow_v05_target_res_frame_valid_mask", device, (prot_apo.shape[0],), False)
    if int(frame_valid.to(torch.long).sum().item()) <= 0:
        frame_valid = _bool_field(batch, "coflow_res_frame_valid", device, (prot_apo.shape[0],), False)
    else:
        res_valid = res_valid | frame_valid
    moving_mask = _bool_field(batch, "coflow_moving_res_mask", device, (prot_apo.shape[0],), True)
    pocket_mask = _bool_field(batch, "coflow_pocket_mask", device, (prot_apo.shape[0],), True)
    gate_mask = _bool_field(batch, "coflow_gate_mask", device, (prot_apo.shape[0],), False)
    stable_res_mask = _bool_field(batch, "coflow_stable_core_mask", device, (prot_apo.shape[0],), False) & res_valid
    res_mask = res_valid & frame_valid & (moving_mask | pocket_mask | gate_mask)
    if res_batch.numel() == res_mask.numel():
        res_mask = res_mask & res_sample_mask[res_batch.clamp(min=0, max=max(B - 1, 0))]
        stable_res_mask = stable_res_mask & res_sample_mask[res_batch.clamp(min=0, max=max(B - 1, 0))]

    s_res = noise_level[res_batch.clamp(min=0, max=max(B - 1, 0))].view(-1, 1) if res_batch.numel() == prot_apo.shape[0] else 0.0
    prot_res_pos_t = torch.where(res_valid.view(-1, 1), holo_res + s_res * (prot_apo - holo_res), prot_apo)
    res_noise_std = float(getattr(cfg, "coflow_decoy_res_noise_std", 0.05))
    if res_noise_std > 0 and prot_res_pos_t.numel() > 0:
        prot_res_pos_t = prot_res_pos_t + torch.randn_like(prot_res_pos_t) * (res_noise_std * (s_res if torch.is_tensor(s_res) else 1.0))

    cb_stats = {
        "cb_coflow_bridge_enabled": 0.0,
        "cb_coflow_bridge_path_available": 0.0,
        "cb_coflow_bridge_res_n": 0.0,
        "cb_coflow_bridge_near_frac": 0.0,
        "cb_coflow_bridge_alpha": 0.0,
        "cb_coflow_bridge_p_mean": 0.0,
        "cb_coflow_bridge_shift_abs": 0.0,
    }
    if bool(getattr(cfg, "enable_cb_coflow_bridge", True)) and int(prot_res_pos_t.numel()) > 0:
        path = _tensor(batch, "coflow_protein_res_pos_B0_to_B5", device, dtype)
        path_valid = _tensor(batch, "coflow_path_valid_mask_B0_to_B5", device, None)
        if (
            path is not None
            and tuple(path.shape) == (int(prot_res_pos_t.shape[0]), 6, 3)
            and float(path.detach().abs().sum().item()) > 0.0
            and res_batch.numel() == prot_res_pos_t.shape[0]
        ):
            p_min = float(getattr(cfg, "coldbridge_sample_p_min", 0.0))
            p_max = float(getattr(cfg, "coldbridge_sample_p_max", 1.0))
            if p_max < p_min:
                p_min, p_max = p_max, p_min
            p_min = max(0.0, min(1.0, p_min))
            p_max = max(0.0, min(1.0, p_max))
            p_res = t[res_batch.clamp(min=0, max=max(B - 1, 0))].to(dtype=dtype).clamp(
                min=p_min,
                max=p_max,
            )
            path_pos = (p_res * 5.0).clamp(0.0, 5.0)
            lo = torch.floor(path_pos).to(torch.long).clamp(0, 4)
            hi = (lo + 1).clamp(0, 5)
            a = (path_pos - lo.to(dtype=dtype)).view(-1, 1)
            row = torch.arange(int(path.shape[0]), device=device, dtype=torch.long)
            cb_pos = path[row, lo] * (1.0 - a) + path[row, hi] * a
            if path_valid is not None and tuple(path_valid.shape) == (B, 6):
                pv = path_valid.to(device=device).bool()
                cb_valid = pv[res_batch.clamp(min=0, max=max(B - 1, 0)), lo] & pv[res_batch.clamp(min=0, max=max(B - 1, 0)), hi]
            else:
                cb_valid = torch.ones((int(path.shape[0]),), device=device, dtype=torch.bool)
            near_mask = moving_mask | pocket_mask | gate_mask
            if not bool(getattr(cfg, "cb_coflow_near_pocket_only", True)):
                near_mask = torch.ones_like(near_mask, dtype=torch.bool)
            cb_mask = cb_valid & res_valid & frame_valid & res_sample_mask[res_batch.clamp(min=0, max=max(B - 1, 0))] & near_mask
            alpha = float(getattr(cfg, "cb_coflow_fusion_alpha", 1.0))
            alpha = max(0.0, min(1.0, alpha))
            if bool(cb_mask.any()) and alpha > 0.0:
                old_pos = prot_res_pos_t
                fused = old_pos * (1.0 - alpha) + cb_pos.to(dtype=old_pos.dtype) * alpha
                prot_res_pos_t = torch.where(cb_mask.view(-1, 1), fused, old_pos)
                shift = (prot_res_pos_t - old_pos).detach().to(torch.float32).norm(dim=-1)
                cb_stats.update({
                    "cb_coflow_bridge_enabled": 1.0,
                    "cb_coflow_bridge_path_available": 1.0,
                    "cb_coflow_bridge_res_n": float(cb_mask.to(torch.float32).sum().item()),
                    "cb_coflow_bridge_near_frac": float((cb_mask & near_mask).to(torch.float32).sum().item() / max(1.0, cb_mask.to(torch.float32).sum().item())),
                    "cb_coflow_bridge_alpha": float(alpha),
                    "cb_coflow_bridge_p_mean": float(p_res.detach()[cb_mask].to(torch.float32).mean().item()),
                    "cb_coflow_bridge_shift_abs": float(shift[cb_mask].mean().item()),
                })
            else:
                cb_stats.update({
                    "cb_coflow_bridge_enabled": 1.0,
                    "cb_coflow_bridge_path_available": 1.0,
                    "cb_coflow_bridge_alpha": float(alpha),
                })

    v05_res_tr = _tensor(batch, "coflow_v05_target_res_tr_by_res", device, dtype)
    v05_has_res_tr = v05_res_tr is not None and tuple(v05_res_tr.shape) == tuple(prot_res_pos_t.shape) and float(v05_res_tr.detach().abs().sum().item()) > 0.0
    res_tr_residual = holo_res - prot_res_pos_t
    res_tr_target_mode = str(getattr(cfg, "coflow_res_tr_target_mode", "current_geom") or "current_geom").strip().lower()
    if res_tr_target_mode in {"geom", "current", "state", "state_consistent"}:
        res_tr_target_mode = "current_geom"
    if res_tr_target_mode not in {"current_geom", "sidecar"}:
        res_tr_target_mode = "current_geom"
    if v05_has_res_tr and not endpoint_mode and res_tr_target_mode == "sidecar":
        res_tr_target = v05_res_tr
    elif endpoint_mode:
        res_tr_target = res_tr_residual
    else:
        res_path_s = s_res.clamp_min(1e-3) if torch.is_tensor(s_res) else 1.0
        res_tr_target = res_tr_residual / res_path_s
    res_tr_clip = float(getattr(cfg, "coflow_res_tr_target_clip", 3.0))
    if res_tr_clip > 0 and res_tr_target.numel() > 0:
        n = res_tr_target.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        res_tr_target = res_tr_target * (torch.clamp(n, max=res_tr_clip) / n)

    res_rot_delta = _tensor(batch, "coflow_v05_target_res_rot_by_res", device, dtype)
    if res_rot_delta is not None and tuple(res_rot_delta.shape) == tuple(res_tr_target.shape) and float(res_rot_delta.detach().abs().sum().item()) <= 0.0:
        res_rot_delta = None
    if res_rot_delta is None:
        res_rot_delta = _tensor(batch, "coflow_res_frame_rotvec_delta", device, dtype)
    if res_rot_delta is None or tuple(res_rot_delta.shape) != tuple(res_tr_target.shape):
        res_rot_delta = torch.zeros_like(res_tr_target)
    if endpoint_mode and res_batch.numel() == res_rot_delta.shape[0]:
        res_rot_target = res_rot_delta * noise_level[res_batch.clamp(min=0, max=max(B - 1, 0))].view(-1, 1).to(dtype=dtype)
    else:
        res_rot_target = res_rot_delta
    res_rot_clip = float(getattr(cfg, "coflow_res_rot_target_clip_deg", 25.0))
    if res_rot_clip > 0 and res_rot_target.numel() > 0:
        clip_rad = res_rot_clip * 3.141592653589793 / 180.0
        n = res_rot_target.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        res_rot_target = res_rot_target * (torch.clamp(n, max=clip_rad) / n)

    res_loss_weight = _tensor(batch, "coflow_v05_res_loss_weight", device, dtype)
    if res_loss_weight is None or int(res_loss_weight.numel()) != int(res_mask.numel()):
        res_loss_weight = res_mask.to(dtype=dtype)
    region_type_by_res = _tensor(batch, "coflow_region_type_by_res", device, torch.long)
    if region_type_by_res is None or int(region_type_by_res.numel()) != int(res_mask.numel()):
        region_type_by_res = None

    chi_t, flex_atom_pos_t, chi_enable_mask, chi_core_mask, chi_outer_mask, chi_target, chi_loss_weight, chi_stats = _build_coflow_chi_state(
        batch,
        t=t,
        sample_mask=sample_mask,
        device=device,
        dtype=dtype,
        cfg=cfg,
    )

    stats = {
        "n_sample": float(B),
        "n_coflow": float(sample_mask.to(torch.float32).sum().item()),
        "n_lig": float(lig_mask.to(torch.float32).sum().item()),
        "n_torsion": float(torsion_mask.to(torch.float32).sum().item()),
        "n_res": float(res_mask.to(torch.float32).sum().item()),
        "n_stable_res": float(stable_res_mask.to(torch.float32).sum().item()),
        "t_mean": float(t.mean().item()) if t.numel() else 0.0,
        "coflow_target_mode_velocity": 0.0 if endpoint_mode else 1.0,
        "coflow_res_tr_target_mode_current_geom": 1.0 if res_tr_target_mode == "current_geom" else 0.0,
        "coflow_res_tr_target_mode_sidecar": 1.0 if res_tr_target_mode == "sidecar" else 0.0,
    }
    stats.update(cb_stats)
    stats.update(lig_tor_target_stats)
    stats.update(chi_stats)
    return CoFlowOnlineDecoyBatch(
        lig_pos_t=lig_pos_t.detach(),
        prot_res_pos_t=prot_res_pos_t.detach(),
        chi_t=chi_t.detach() if torch.is_tensor(chi_t) else None,
        flex_atom_pos_t=flex_atom_pos_t.detach() if torch.is_tensor(flex_atom_pos_t) else None,
        chi_enable_mask=chi_enable_mask.detach() if torch.is_tensor(chi_enable_mask) else None,
        chi_core_mask=chi_core_mask.detach() if torch.is_tensor(chi_core_mask) else None,
        chi_outer_mask=chi_outer_mask.detach() if torch.is_tensor(chi_outer_mask) else None,
        chi_target=chi_target.detach() if torch.is_tensor(chi_target) else None,
        chi_loss_weight=chi_loss_weight.detach() if torch.is_tensor(chi_loss_weight) else None,
        t=t.detach(),
        v_trans_target=v_trans_target.detach(),
        omega_target=omega_target.detach(),
        theta_target=theta_target.detach(),
        res_tr_target=res_tr_target.detach(),
        res_rot_target=res_rot_target.detach(),
        res_loss_weight=res_loss_weight.detach() if torch.is_tensor(res_loss_weight) else None,
        region_type_by_res=region_type_by_res.detach() if torch.is_tensor(region_type_by_res) else None,
        sample_mask=sample_mask.detach(),
        lig_mask=lig_mask.detach(),
        torsion_mask=torsion_mask.detach(),
        res_mask=res_mask.detach(),
        stable_res_mask=stable_res_mask.detach(),
        atom_batch=atom_batch.detach(),
        torsion_batch=torsion_batch.detach(),
        res_batch=res_batch.detach(),
        stats=stats,
    )
