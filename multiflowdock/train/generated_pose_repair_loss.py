from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from multiflowdock.fm.se3torsion_fm import SE3TorsionFMBatch
from multiflowdock.geometry.so3_torch import matrix_to_axis_angle
from multiflowdock.geometry.torsion_torch import wrap_angle_rad


def _scatter_sum(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    if src.dim() == 1:
        src_ = src.unsqueeze(-1)
        squeeze = True
    else:
        src_ = src
        squeeze = False
    out = torch.zeros((dim_size, src_.shape[-1]), device=src.device, dtype=torch.float32)
    out.index_add_(0, index.long(), src_.float())
    out = out.to(dtype=src.dtype)
    return out.squeeze(-1) if squeeze else out


def _scatter_mean(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = _scatter_sum(src, index, dim_size)
    cnt = torch.zeros((dim_size,), device=src.device, dtype=torch.float32)
    cnt.index_add_(0, index.long(), torch.ones_like(index, dtype=torch.float32))
    return out / cnt.clamp_min(1.0).to(dtype=out.dtype).unsqueeze(-1)


def _kabsch_self_to_gt(x_self: torch.Tensor, x_gt: torch.Tensor) -> torch.Tensor:
    """Return rotation matrix R that maps centered x_self toward centered x_gt."""
    X = x_self.float()
    Y = x_gt.float()
    H = X.transpose(0, 1) @ Y
    U, _S, Vh = torch.linalg.svd(H)
    V = Vh.transpose(-2, -1)
    R = V @ U.transpose(-2, -1)
    if torch.det(R) < 0:
        V = V.clone()
        V[:, -1] *= -1.0
        R = V @ U.transpose(-2, -1)
    return R.transpose(0, 1).to(dtype=x_self.dtype)


def _dihedral_from_quads(x: torch.Tensor, quads: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    T = int(quads.shape[0]) if quads is not None else 0
    if T == 0:
        return x.new_zeros((0,)), torch.zeros((0,), device=x.device, dtype=torch.bool)
    q = quads.to(device=x.device, dtype=torch.long).view(-1, 4)
    valid = (q >= 0).all(dim=1) & (q < int(x.shape[0])).all(dim=1)
    theta = x.new_zeros((q.shape[0],))
    if not bool(valid.any()):
        return theta, valid
    qq = q[valid]
    p0, p1, p2, p3 = x[qq[:, 0]], x[qq[:, 1]], x[qq[:, 2]], x[qq[:, 3]]
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1n = b1 / b1.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    v = b0 - (b0 * b1n).sum(dim=-1, keepdim=True) * b1n
    w = b2 - (b2 * b1n).sum(dim=-1, keepdim=True) * b1n
    xval = (v * w).sum(dim=-1)
    yval = (torch.cross(b1n, v, dim=-1) * w).sum(dim=-1)
    theta_valid = torch.atan2(yval, xval)
    theta[valid] = theta_valid.to(dtype=theta.dtype)
    return theta, valid


def _clip_vec_norm(x: torch.Tensor, max_norm: float) -> torch.Tensor:
    if max_norm <= 0.0 or x.numel() == 0:
        return x
    n = x.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = torch.clamp(max_norm / n, max=1.0)
    return x * scale


def _smooth_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None, *, kind: str, beta: float, cap: float) -> torch.Tensor:
    if pred is None or target is None or pred.numel() == 0 or target.numel() == 0:
        ref = pred if torch.is_tensor(pred) else target
        return ref.new_tensor(0.0)
    if mask is not None:
        if int(mask.numel()) == 0 or not bool(mask.any()):
            return pred.new_tensor(0.0)
        pred = pred[mask]
        target = target[mask]
    if pred.numel() == 0:
        return pred.new_tensor(0.0)
    if str(kind).lower() == "mse":
        loss = F.mse_loss(pred.float(), target.float())
    else:
        loss = F.smooth_l1_loss(pred.float(), target.float(), beta=float(beta))
    if float(cap) > 0.0:
        loss = loss.clamp(max=float(cap))
    return loss


def _row_float(row: Dict[str, Any] | None, key: str) -> float:
    if not isinstance(row, dict):
        return math.nan
    try:
        v = row.get(key + "_float", row.get(key, math.nan))
        if v is None or v == "":
            return math.nan
        return float(v)
    except Exception:
        return math.nan


def select_generated_pose_repair_targets(
    batch: Any,
    lig_pos_gt_default: torch.Tensor,
    complex_mask: torch.Tensor,
    rows_by_batch: List[Optional[Dict[str, Any]]] | None,
    cfg: Any,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, int]]:
    device = lig_pos_gt_default.device
    dtype = lig_pos_gt_default.dtype
    atom_batch = batch.atom_batch.to(device=device, dtype=torch.long)
    B = int(getattr(batch, "n_atom").numel())
    cm = complex_mask.to(device=device, dtype=torch.bool).clone()
    lig_pos_target = lig_pos_gt_default.detach().clone().to(device=device, dtype=dtype)
    proj = getattr(batch, "lig_atom_pos_proj", None)
    proj_rmsd = getattr(batch, "proj_rmsd", None)
    stats = {
        "target_proj_used": 0,
        "target_risky_count": 0,
        "target_unreachable_skipped": 0,
        "target_valid_proj_count": 0,
    }
    mode = str(getattr(cfg, "generated_pose_repair_target_mode", "auto_proj_if_risky") or "auto_proj_if_risky").strip().lower()
    if (not torch.is_tensor(proj)) or int(proj.shape[0]) != int(lig_pos_target.shape[0]):
        proj = None
    if (proj_rmsd is None) or (not torch.is_tensor(proj_rmsd)) or (int(proj_rmsd.numel()) != B):
        valid_proj = torch.zeros((B,), device=device, dtype=torch.bool)
    else:
        proj_rmsd = proj_rmsd.to(device=device, dtype=torch.float32).view(B)
        max_r = float(getattr(cfg, "proj_rmsd_max", -1.0))
        valid_proj = torch.isfinite(proj_rmsd)
        if max_r > 0.0:
            valid_proj = valid_proj & (proj_rmsd <= max_r)
        if max_r <= 0.0 and bool((proj_rmsd < 0).all()):
            valid_proj = torch.ones((B,), device=device, dtype=torch.bool)
    stats["target_valid_proj_count"] = int(valid_proj.to(torch.int64).sum().item())

    risk_internal = float(getattr(cfg, "generated_pose_repair_proj_internal_conf_rmsd", 2.5))
    risk_bond = float(getattr(cfg, "generated_pose_repair_proj_bond_len_mae", 0.04))
    risk_clash = float(getattr(cfg, "generated_pose_repair_proj_severe_clash_pairs", 8.0))
    skip_unreachable = bool(getattr(cfg, "generated_pose_repair_skip_if_unreachable", True))
    rows = rows_by_batch or []
    for b in range(B):
        if not bool(cm[b].item()):
            continue
        row = rows[b] if b < len(rows) else None
        if row is None:
            continue
        use_proj = False
        if mode in ("selected_gt", "gt", "default_gt", "crystal"):
            use_proj = False
        elif mode in ("proj_if_valid", "proj"):
            use_proj = bool(valid_proj[b].item())
        else:
            internal_conf = _row_float(row, "internal_conf_rmsd")
            bond_mae = _row_float(row, "bond_len_mae")
            severe_clash = _row_float(row, "severe_clash_pairs")
            risky = (
                (math.isfinite(internal_conf) and internal_conf >= risk_internal)
                or (math.isfinite(bond_mae) and bond_mae >= risk_bond)
                or (math.isfinite(severe_clash) and severe_clash >= risk_clash)
            )
            if risky:
                stats["target_risky_count"] += 1
                if bool(valid_proj[b].item()):
                    use_proj = True
                elif skip_unreachable:
                    cm[b] = False
                    stats["target_unreachable_skipped"] += 1
                    continue
        if use_proj and proj is not None:
            lig_pos_target[atom_batch == b] = proj[atom_batch == b].to(device=device, dtype=dtype)
            stats["target_proj_used"] += 1
    return lig_pos_target, cm, stats


def build_generated_pose_repair_fm_batch(
    batch: Any,
    lig_pos_self: torch.Tensor,
    lig_pos_gt: torch.Tensor,
    complex_mask: torch.Tensor,
    cfg: Any,
    base_fm_b: Optional[SE3TorsionFMBatch] = None,
) -> SE3TorsionFMBatch:
    device = lig_pos_gt.device
    dtype = lig_pos_gt.dtype
    B = int(getattr(batch, "n_atom").numel())
    t_lo = float(getattr(cfg, "generated_pose_repair_t_lo", 0.65))
    t_hi = float(getattr(cfg, "generated_pose_repair_t_hi", 0.90))
    if t_hi < t_lo:
        t_lo, t_hi = t_hi, t_lo
    t = t_lo + torch.rand((B,), device=device, dtype=torch.float32) * max(t_hi - t_lo, 1e-6)
    t = t.clamp(float(getattr(cfg, "t_eps", 1e-3)), 1.0 - float(getattr(cfg, "t_eps", 1e-3)))
    s = (1.0 - t).clamp_min(1e-6).to(dtype=dtype)
    atom_batch = batch.atom_batch.to(device=device, dtype=torch.long)
    c_self = _scatter_mean(lig_pos_self.to(dtype=dtype), atom_batch, B)
    c_gt = _scatter_mean(lig_pos_gt.to(dtype=dtype), atom_batch, B)
    v_trans = (c_gt - c_self) / (s.unsqueeze(-1) * float(getattr(cfg, "trans_scale", 10.0)))

    rot_clip_deg = float(getattr(cfg, "generated_pose_repair_rot_target_clip_deg", 180.0))
    rot_clip_rad = (math.pi / 180.0) * rot_clip_deg if rot_clip_deg > 0.0 else -1.0
    w_rot = torch.zeros((B, 3), device=device, dtype=dtype)
    for b in range(B):
        if not bool(complex_mask[b].item()):
            continue
        m = atom_batch == b
        if int(m.sum().item()) < 3:
            continue
        xs = lig_pos_self[m].to(dtype=dtype) - c_self[b]
        xg = lig_pos_gt[m].to(dtype=dtype) - c_gt[b]
        try:
            R = _kabsch_self_to_gt(xs, xg)
            omega = matrix_to_axis_angle(R.unsqueeze(0)).view(3).to(dtype=dtype) / s[b]
            w_rot[b] = _clip_vec_norm(omega.unsqueeze(0), rot_clip_rad).view(3)
        except Exception:
            w_rot[b].zero_()

    theta_dot = torch.zeros_like(getattr(batch, "torsion_batch", torch.zeros((0,), device=device)).to(device=device, dtype=dtype))
    torsion_valid = torch.zeros_like(theta_dot, dtype=torch.bool)
    quads = getattr(batch, "torsion_dihedral_quads", None)
    torsion_batch = getattr(batch, "torsion_batch", None)
    torsion_clip_deg = float(getattr(cfg, "generated_pose_repair_torsion_target_clip_deg", 180.0))
    torsion_clip_rad = (math.pi / 180.0) * torsion_clip_deg if torsion_clip_deg > 0.0 else -1.0
    if torch.is_tensor(quads) and torch.is_tensor(torsion_batch) and int(quads.numel()) > 0:
        th_self, valid_s = _dihedral_from_quads(lig_pos_self.to(dtype=dtype), quads)
        th_gt, valid_g = _dihedral_from_quads(lig_pos_gt.to(dtype=dtype), quads)
        tb = torsion_batch.to(device=device, dtype=torch.long)
        cm = complex_mask.to(device=device, dtype=torch.bool)
        torsion_valid = valid_s & valid_g & cm[tb]
        delta = wrap_angle_rad(th_gt - th_self)
        theta_dot = delta / s[tb]
        if torsion_clip_rad > 0.0:
            theta_dot = theta_dot.clamp(min=-torsion_clip_rad, max=torsion_clip_rad)
        theta_dot = torch.where(torsion_valid, theta_dot, torch.zeros_like(theta_dot))

    fm_b = SE3TorsionFMBatch(
        lig_pos_t=lig_pos_self.to(device=device, dtype=dtype),
        t=t,
        refine_mask=complex_mask.to(device=device, dtype=torch.bool),
        v_trans=v_trans,
        w_rot=w_rot,
        theta_dot=theta_dot,
    )
    setattr(fm_b, "torsion_valid_mask", torsion_valid)

    # Inline generated-repair should be a unified FM state source, not an
    # incomplete ligand-only batch.  In lite/inherit/full context modes we
    # inherit the normal FM protein-flex state so the single model forward can
    # still construct local residue/interaction/energy context.  The trainer
    # may then temporarily shrink model.cfg caps for the genrep-lite forward.
    context_mode = str(getattr(cfg, "generated_pose_repair_context_mode", "lite") or "lite").strip().lower()
    setattr(fm_b, "generated_pose_repair_inline_active", True)
    setattr(fm_b, "generated_pose_repair_context_mode", context_mode)
    setattr(fm_b, "generated_pose_repair_complex_mask", complex_mask.to(device=device, dtype=torch.bool))
    if base_fm_b is not None and context_mode in ("inherit", "lite", "full"):
        for _name in (
            "chi_t",
            "chi_dot_target",
            "flex_atom_pos_t",
            "chi_enable_mask",
            "chi_core_mask",
            "chi_outer_mask",
            "chi_batch",
            "res_batch",
        ):
            _v = getattr(base_fm_b, _name, None)
            if _v is not None:
                setattr(fm_b, _name, _v)
    return fm_b


def generated_pose_repair_loss(preds: Any, fm_b: SE3TorsionFMBatch, complex_mask: torch.Tensor, batch: Any, cfg: Any) -> Dict[str, torch.Tensor]:
    cm = complex_mask.to(device=preds.v_trans.device, dtype=torch.bool).view(-1)
    loss_t = _smooth_loss(
        preds.v_trans,
        fm_b.v_trans,
        cm,
        kind=str(getattr(cfg, "trans_loss_kind", "huber")),
        beta=float(getattr(cfg, "trans_loss_huber_beta", 2.0)),
        cap=float(getattr(cfg, "trans_loss_cap", 50.0)),
    )
    loss_r = _smooth_loss(
        preds.omega,
        fm_b.w_rot,
        cm,
        kind=str(getattr(cfg, "rot_loss_kind", "huber")),
        beta=float(getattr(cfg, "rot_loss_huber_beta", 1.0)),
        cap=float(getattr(cfg, "rot_loss_cap", 50.0)),
    )
    torsion_batch = getattr(batch, "torsion_batch", None)
    torsion_valid_mask = getattr(fm_b, "torsion_valid_mask", None)
    if torch.is_tensor(torsion_batch) and preds.theta_dot is not None and preds.theta_dot.numel() > 0:
        tb = torsion_batch.to(device=preds.theta_dot.device, dtype=torch.long)
        tm = cm[tb]
        if torch.is_tensor(torsion_valid_mask) and int(torsion_valid_mask.numel()) == int(preds.theta_dot.numel()):
            tm = tm & torsion_valid_mask.to(device=preds.theta_dot.device, dtype=torch.bool)
        loss_th = _smooth_loss(
            preds.theta_dot,
            fm_b.theta_dot,
            tm,
            kind=str(getattr(cfg, "torsion_loss_kind", "huber")),
            beta=float(getattr(cfg, "torsion_loss_huber_beta", 1.0)),
            cap=float(getattr(cfg, "torsion_loss_cap", 40.0)),
        )
    else:
        loss_th = preds.v_trans.new_tensor(0.0)
    loss = (
        float(getattr(cfg, "generated_pose_repair_w_trans", 0.05)) * loss_t
        + float(getattr(cfg, "generated_pose_repair_w_rot", 1.0)) * loss_r
        + float(getattr(cfg, "generated_pose_repair_w_torsion", 1.5)) * loss_th
    )
    return {"loss": loss, "t": loss_t, "r": loss_r, "th": loss_th}
