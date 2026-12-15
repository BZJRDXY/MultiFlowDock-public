from __future__ import annotations

"""CoFlow auxiliary losses for online local-refine decoys."""

from typing import Any

import torch
import torch.nn.functional as F

from multiflowdock.geometry.torsion_torch import wrap_angle_rad
from multiflowdock.coflowdock.online_decoy import CoFlowOnlineDecoyBatch


def _zero(device: torch.device) -> torch.Tensor:
    return torch.zeros((), device=device, dtype=torch.float32)


def _masked_mean(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8, weight: torch.Tensor | None = None) -> torch.Tensor:
    if x.numel() == 0:
        return _zero(mask.device if torch.is_tensor(mask) else x.device)
    m = mask.to(device=x.device, dtype=x.dtype)
    if weight is not None and torch.is_tensor(weight):
        w = weight.to(device=x.device, dtype=x.dtype)
        if w.ndim < x.ndim:
            w = w.view(w.shape + (1,) * (x.ndim - w.ndim))
        m = m * w.clamp_min(0.0)
    if m.ndim < x.ndim:
        m = m.view(m.shape + (1,) * (x.ndim - m.ndim))
    return (x * m).sum() / m.sum().clamp_min(eps)


def _vector_huber(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, beta: float = 1.0, weight: torch.Tensor | None = None) -> torch.Tensor:
    if pred.numel() == 0 or target.numel() == 0:
        return _zero(pred.device)
    elem = F.smooth_l1_loss(pred.to(torch.float32), target.to(torch.float32), beta=float(beta), reduction="none")
    per = elem.mean(dim=-1) if elem.ndim > 1 else elem
    return _masked_mean(per, mask, weight=weight)


def _periodic_huber(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, beta: float = 1.0, weight: torch.Tensor | None = None) -> torch.Tensor:
    if pred.numel() == 0 or target.numel() == 0:
        return _zero(pred.device)
    diff = wrap_angle_rad(pred.to(torch.float32) - target.to(torch.float32))
    loss = F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=float(beta), reduction="none")
    return _masked_mean(loss, mask, weight=weight)


def _torsion_amp_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, min_abs_rad: float, beta: float) -> torch.Tensor:
    if pred.numel() == 0 or target.numel() == 0:
        return _zero(pred.device)
    p = pred.to(torch.float32)
    t = target.to(torch.float32)
    m = mask.to(device=p.device, dtype=torch.bool) & (t.abs() >= float(min_abs_rad))
    if not bool(m.any()):
        return _zero(p.device)
    loss = F.smooth_l1_loss(p.abs(), t.abs(), beta=float(beta), reduction="none")
    return loss[m].mean()


def _torsion_sign_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, min_abs_rad: float, margin_rad: float) -> torch.Tensor:
    if pred.numel() == 0 or target.numel() == 0:
        return _zero(pred.device)
    p = pred.to(torch.float32)
    t = target.to(torch.float32)
    m = mask.to(device=p.device, dtype=torch.bool) & (t.abs() >= float(min_abs_rad))
    if not bool(m.any()):
        return _zero(p.device)
    signed_pred = p * torch.sign(t)
    return F.relu(float(margin_rad) - signed_pred[m]).pow(2).mean()


def _torsion_underamp_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    min_abs_rad: float,
    min_ratio: float,
    beta: float,
) -> torch.Tensor:
    if pred.numel() == 0 or target.numel() == 0:
        return _zero(pred.device)
    p = pred.to(torch.float32)
    t = target.to(torch.float32)
    m = mask.to(device=p.device, dtype=torch.bool) & (t.abs() >= float(min_abs_rad))
    if not bool(m.any()):
        return _zero(p.device)
    min_ratio = float(max(0.0, min_ratio))
    desired = t.abs() * min_ratio
    deficit = F.relu(desired - p.abs())
    rel_deficit = deficit / t.abs().clamp_min(1e-4)
    loss = F.smooth_l1_loss(rel_deficit, torch.zeros_like(rel_deficit), beta=float(beta), reduction="none")
    return loss[m].mean()


def _gate_open_loss(gate: torch.Tensor | None, mask: torch.Tensor, target: float) -> torch.Tensor:
    if gate is None or gate.numel() == 0 or mask.numel() == 0:
        return _zero(mask.device)
    target = float(max(0.0, min(1.0, target)))
    g = gate.to(device=mask.device, dtype=torch.float32)
    m = mask.to(device=g.device, dtype=torch.bool)
    if not bool(m.any()):
        return _zero(g.device)
    # Only penalize active chi entries whose response gate is below the target.
    # This prevents the legacy raw decoder from being permanently suppressed by
    # chi_dot = raw * gate while still letting the model close the gate elsewhere.
    return F.relu(target - g[m]).pow(2).mean()


def _safe_attr_tensor(obj: Any, name: str, device: torch.device, dtype: torch.dtype | None = None):
    if obj is None or not hasattr(obj, name):
        return None
    v = getattr(obj, name)
    if not torch.is_tensor(v):
        return None
    if dtype is None:
        return v.to(device=device, non_blocking=True)
    return v.to(device=device, dtype=dtype, non_blocking=True)


def _masked_abs_mean(x: torch.Tensor, m: torch.Tensor) -> float:
    if x.numel() == 0 or not bool(m.any()):
        return 0.0
    return float(x.detach().abs()[m.to(device=x.device, dtype=torch.bool)].mean().item())


def _masked_abs_max(x: torch.Tensor, m: torch.Tensor) -> float:
    if x.numel() == 0 or not bool(m.any()):
        return 0.0
    return float(x.detach().abs()[m.to(device=x.device, dtype=torch.bool)].max().item())


def _all_abs_mean(x: torch.Tensor) -> float:
    return float(x.detach().abs().mean().item()) if x.numel() > 0 else 0.0


def _infer_chi_slot_from_res_index(chi_res_index: torch.Tensor) -> torch.Tensor:
    chi_res_index = chi_res_index.long().view(-1)
    if chi_res_index.numel() == 0:
        return chi_res_index
    ar = torch.arange(int(chi_res_index.numel()), device=chi_res_index.device, dtype=torch.long)
    group_start_flag = torch.ones_like(chi_res_index, dtype=torch.bool)
    group_start_flag[1:] = chi_res_index[1:] != chi_res_index[:-1]
    group_start = torch.cummax(torch.where(group_start_flag, ar, torch.zeros_like(ar)), dim=0).values
    slot = ar - group_start
    return torch.where(chi_res_index >= 0, slot, torch.full_like(slot, -1))


def _weighted_topk_mask(score: torch.Tensor, valid: torch.Tensor, topk: int) -> torch.Tensor:
    valid = valid.to(device=score.device, dtype=torch.bool)
    topk = int(topk or 0)
    if topk <= 0 or int(valid.to(torch.long).sum().item()) <= topk:
        return valid
    masked_score = torch.where(valid, score.to(torch.float32), torch.full_like(score.to(torch.float32), -1.0e30))
    idx = torch.topk(masked_score, k=topk, largest=True, sorted=False).indices
    out = torch.zeros_like(valid)
    out[idx] = True
    return out & valid


def _allres_chi_endpoint_loss(preds: Any, batch: Any, decoy: CoFlowOnlineDecoyBatch, cfg: Any) -> tuple[torch.Tensor, dict[str, float]]:
    device = decoy.lig_pos_t.device
    pred_all = getattr(preds, "res_chi_update_all", None)
    if not torch.is_tensor(pred_all) or pred_all.ndim != 2 or pred_all.numel() == 0:
        return _zero(device), {"n": 0.0, "reason_no_pred": 1.0}
    pred_all = pred_all.to(device=device, dtype=torch.float32)
    R, K = int(pred_all.shape[0]), int(pred_all.shape[1])
    chi_res_index = _safe_attr_tensor(batch, "chi_res_index", device, torch.long)
    decoy_target = getattr(decoy, "chi_target", None)
    if (
        chi_res_index is None
        or not torch.is_tensor(decoy_target)
        or int(decoy_target.numel()) != int(chi_res_index.numel())
        or int(chi_res_index.numel()) <= 0
    ):
        return _zero(device), {"n": 0.0, "reason_no_target": 1.0}

    chi_res_index = chi_res_index.view(-1)
    slot = _infer_chi_slot_from_res_index(chi_res_index)
    valid = (chi_res_index >= 0) & (chi_res_index < R) & (slot >= 0) & (slot < K)
    chi_valid = _safe_attr_tensor(batch, "chi_valid", device, None)
    if chi_valid is not None and int(chi_valid.numel()) == int(valid.numel()):
        valid = valid & chi_valid.bool().view(-1)
    decoy_chi_enable = getattr(decoy, "chi_enable_mask", None)
    if torch.is_tensor(decoy_chi_enable) and int(decoy_chi_enable.numel()) == int(valid.numel()):
        valid = valid & decoy_chi_enable.to(device=device).bool().view(-1)
    if decoy.res_batch.numel() == R and R > 0:
        res_to_batch = decoy.res_batch[chi_res_index.clamp(min=0, max=max(R - 1, 0))].clamp(min=0, max=max(int(decoy.sample_mask.numel()) - 1, 0))
        valid = valid & decoy.sample_mask.to(device=device).bool()[res_to_batch]
    if not bool(valid.any()):
        return _zero(device), {"n": 0.0, "reason_empty_mask": 1.0}

    res_idx = chi_res_index.clamp(min=0, max=max(R - 1, 0))
    slot_idx = slot.clamp(min=0, max=max(K - 1, 0))
    pred = pred_all[res_idx, slot_idx]
    target = decoy_target.to(device=device, dtype=torch.float32).view(-1)
    weight = getattr(decoy, "chi_loss_weight", None)
    if torch.is_tensor(weight) and int(weight.numel()) == int(valid.numel()):
        weight = weight.to(device=device, dtype=torch.float32).view(-1).clamp_min(0.0)
    else:
        weight = None
    score = target.detach().abs()
    if torch.is_tensor(weight):
        score = score * weight.detach()
    active = _weighted_topk_mask(score, valid, int(getattr(cfg, "fullres_chi_active_topk", 128) or 0))
    beta = float(getattr(cfg, "fullres_chi_huber_beta", getattr(cfg, "coflow_chi_huber_beta", 0.5)))
    loss = _periodic_huber(pred, target, active, beta=beta, weight=weight)
    n = float(active.to(torch.float32).sum().item())
    gate_all = getattr(preds, "res_chi_gate_all", None)
    gate_vals = None
    if torch.is_tensor(gate_all) and tuple(gate_all.shape) == tuple(pred_all.shape):
        gate_vals = gate_all.to(device=device, dtype=torch.float32)[res_idx, slot_idx]
    return loss, {
        "n": n,
        "candidate_n": float(valid.to(torch.float32).sum().item()),
        "pred_abs": _masked_abs_mean(pred, active),
        "pred_abs_all": _all_abs_mean(pred_all),
        "target_abs": _masked_abs_mean(target, active),
        "target_abs_max": _masked_abs_max(target, active),
        "gate_mean": float(gate_vals.detach()[active].mean().item()) if gate_vals is not None and n > 0 else 0.0,
        "gate_available": 1.0 if gate_vals is not None else 0.0,
        "weight_mean": float(weight.detach()[active].mean().item()) if torch.is_tensor(weight) and n > 0 else 0.0,
        "base_loss": float(loss.detach().item()) if torch.is_tensor(loss) else 0.0,
    }


def _chi_endpoint_loss(preds: Any, aux: Any, batch: Any, decoy: CoFlowOnlineDecoyBatch, cfg: Any) -> tuple[torch.Tensor, dict[str, float]]:
    device = decoy.lig_pos_t.device
    if preds is None or aux is None or not torch.is_tensor(getattr(preds, "chi_dot", None)) or preds.chi_dot.numel() == 0:
        return _zero(device), {"n_chi": 0.0, "pred_abs": 0.0, "target_abs": 0.0, "local_n": 0.0, "reason_no_pred": 1.0}
    local_chi_index = aux.get("local_chi_index", None) if isinstance(aux, dict) else None
    if not torch.is_tensor(local_chi_index) or local_chi_index.numel() != preds.chi_dot.numel():
        return _zero(device), {"n_chi": 0.0, "pred_abs": 0.0, "target_abs": 0.0, "local_n": 0.0, "reason_no_local_index": 1.0}

    chi_res_index = _safe_attr_tensor(batch, "chi_res_index", device, torch.long)
    chi_valid = _safe_attr_tensor(batch, "chi_valid", device, None)
    chi_delta_deg = _safe_attr_tensor(batch, "coflow_chi_delta_unwrapped_deg", device, torch.float32)
    coflow_chi_valid = _safe_attr_tensor(batch, "coflow_chi_valid", device, None)
    coflow_chi_gate = _safe_attr_tensor(batch, "coflow_chi_gate_mask", device, None)
    coflow_qc_ok = _safe_attr_tensor(batch, "coflow_qc_ok", device, None)
    coflow_use = _safe_attr_tensor(batch, "coflow_use_coflow_loss", device, None)
    coflow_use_chi = _safe_attr_tensor(batch, "coflow_use_chi_loss", device, None)
    if (
        chi_res_index is None
        or chi_delta_deg is None
        or chi_delta_deg.ndim != 2
        or chi_delta_deg.shape[-1] < 1
    ):
        return _zero(device), {"n_chi": 0.0, "pred_abs": 0.0, "target_abs": 0.0, "local_n": float(local_chi_index.numel()), "reason_no_target": 1.0}

    idx = local_chi_index.to(device=device, dtype=torch.long)
    idx = idx[(idx >= 0) & (idx < chi_res_index.shape[0])]
    if idx.numel() == 0:
        return _zero(device), {"n_chi": 0.0, "pred_abs": 0.0, "target_abs": 0.0, "local_n": float(local_chi_index.numel()), "reason_bad_local_index": 1.0}
    pred = preds.chi_dot.to(torch.float32)
    if pred.numel() != local_chi_index.numel():
        return _zero(device), {"n_chi": 0.0, "pred_abs": 0.0, "target_abs": 0.0, "local_n": float(local_chi_index.numel()), "reason_pred_size_mismatch": 1.0}
    keep = (local_chi_index.to(device=device, dtype=torch.long) >= 0) & (local_chi_index.to(device=device, dtype=torch.long) < chi_res_index.shape[0])
    pred = pred[keep]
    idx = local_chi_index.to(device=device, dtype=torch.long)[keep]

    eps_nz = float(getattr(cfg, "coflow_chi_nonzero_eps", 1e-8))

    def _masked_abs_mean(x: torch.Tensor, m: torch.Tensor) -> float:
        if x.numel() == 0 or not bool(m.any()):
            return 0.0
        return float(x.detach().abs()[m].mean().item())

    def _masked_abs_max(x: torch.Tensor, m: torch.Tensor) -> float:
        if x.numel() == 0 or not bool(m.any()):
            return 0.0
        return float(x.detach().abs()[m].max().item())

    def _masked_nonzero_frac(x: torch.Tensor, m: torch.Tensor) -> float:
        if x.numel() == 0 or not bool(m.any()):
            return 0.0
        return float((x.detach().abs()[m] > eps_nz).to(torch.float32).mean().item())

    def _all_abs_mean(x: torch.Tensor) -> float:
        return float(x.detach().abs().mean().item()) if x.numel() > 0 else 0.0

    def _all_abs_max(x: torch.Tensor) -> float:
        return float(x.detach().abs().max().item()) if x.numel() > 0 else 0.0

    def _all_nonzero_frac(x: torch.Tensor) -> float:
        return float((x.detach().abs() > eps_nz).to(torch.float32).mean().item()) if x.numel() > 0 else 0.0

    def _aux_tensor(name: str) -> torch.Tensor | None:
        if not isinstance(aux, dict):
            return None
        v = aux.get(name, None)
        if not torch.is_tensor(v) or int(v.numel()) != int(local_chi_index.numel()):
            return None
        return v.to(device=device, dtype=torch.float32)[keep]

    def _step_tuple_stats(obj: Any, m: torch.Tensor | None = None) -> dict[str, float]:
        if not isinstance(obj, (tuple, list)) or len(obj) == 0:
            return {"mean": 0.0, "max": 0.0, "nonzero_frac": 0.0, "n_steps": 0.0}
        vals = []
        vals_masked = []
        for sd in obj:
            if not torch.is_tensor(sd) or int(sd.numel()) != int(local_chi_index.numel()):
                continue
            x = sd.to(device=device, dtype=torch.float32)[keep]
            vals.append(x.reshape(-1))
            vals_masked.append(x[m].reshape(-1) if m is not None and bool(m.any()) else x.new_zeros((0,)))
        if not vals:
            return {"mean": 0.0, "max": 0.0, "nonzero_frac": 0.0, "n_steps": 0.0}
        cat_all = torch.cat(vals, dim=0)
        cat_masked = torch.cat(vals_masked, dim=0) if vals_masked else cat_all.new_zeros((0,))
        src = cat_masked if cat_masked.numel() > 0 else cat_all
        return {
            "mean": _all_abs_mean(src),
            "max": _all_abs_max(src),
            "nonzero_frac": _all_nonzero_frac(src),
            "n_steps": float(len(vals)),
        }

    res_idx = chi_res_index[idx].clamp(min=0, max=max(int(chi_delta_deg.shape[0]) - 1, 0))
    # batch.chi_res_local_index is the residue-local index, not the chi1/2/3/4 slot.
    # Infer the slot from the consecutive chi entries for each residue in the flex
    # topology sidecar, which is the same ordering used by chi_dot/local_chi_index.
    chi_res_full = chi_res_index.to(device=device, dtype=torch.long).view(-1)
    ar = torch.arange(int(chi_res_full.numel()), device=device, dtype=torch.long)
    if chi_res_full.numel() > 0:
        group_start_flag = torch.ones_like(chi_res_full, dtype=torch.bool)
        group_start_flag[1:] = chi_res_full[1:] != chi_res_full[:-1]
        group_start = torch.cummax(torch.where(group_start_flag, ar, torch.zeros_like(ar)), dim=0).values
        slot_full = ar - group_start
        slot_full = torch.where(chi_res_full >= 0, slot_full, torch.full_like(slot_full, -1))
    else:
        slot_full = chi_res_full
    slot = slot_full[idx].clamp(min=0, max=max(int(chi_delta_deg.shape[1]) - 1, 0))
    decoy_chi_target = getattr(decoy, "chi_target", None)
    target_source_decoy = False
    if torch.is_tensor(decoy_chi_target) and int(decoy_chi_target.numel()) == int(chi_res_index.numel()):
        # Preferred P0 path: the OnlineDecoySampler already built the current
        # state chi_t and the matching target for each packed flex-chi entry.
        # The target obeys cfg.coflow_target_mode, so supervision stays
        # consistent with the actual x_t shown to model.forward.
        target = decoy_chi_target.to(device=device, dtype=torch.float32)[idx]
        target_source_decoy = True
    else:
        # Backward-compatible fallback for older decoy objects.
        target = chi_delta_deg[res_idx, slot] * (3.141592653589793 / 180.0)
        clip_deg = float(getattr(cfg, "coflow_chi_target_clip_deg", 180.0))
        if clip_deg > 0:
            clip_rad = clip_deg * 3.141592653589793 / 180.0
            target = target.clamp(min=-clip_rad, max=clip_rad)
    mask = torch.ones_like(target, dtype=torch.bool, device=device)
    if chi_valid is not None and chi_valid.numel() == chi_res_index.numel():
        mask = mask & chi_valid.to(device=device).bool()[idx]
    decoy_chi_enable = getattr(decoy, "chi_enable_mask", None)
    if torch.is_tensor(decoy_chi_enable) and int(decoy_chi_enable.numel()) == int(chi_res_index.numel()):
        mask = mask & decoy_chi_enable.to(device=device).bool()[idx]
    if coflow_chi_valid is not None and coflow_chi_valid.shape == chi_delta_deg.shape:
        mask = mask & coflow_chi_valid.to(device=device).bool()[res_idx, slot]
    if coflow_chi_gate is not None and coflow_chi_gate.numel() == chi_delta_deg.shape[0]:
        mask = mask & coflow_chi_gate.to(device=device).bool()[res_idx]
    if decoy.res_batch.numel() > 0 and int(res_idx.max().item()) < decoy.res_batch.numel():
        res_to_batch = decoy.res_batch[res_idx].clamp(min=0)
        B = int(decoy.sample_mask.numel())
        res_to_batch = res_to_batch.clamp(max=max(B - 1, 0))
        sample_mask = decoy.sample_mask
        if coflow_qc_ok is not None and coflow_qc_ok.numel() == B:
            sample_mask = sample_mask & coflow_qc_ok.to(device=device).bool()
        if coflow_use is not None and coflow_use.numel() == B:
            sample_mask = sample_mask & coflow_use.to(device=device).bool()
        if coflow_use_chi is not None and coflow_use_chi.numel() == B:
            sample_mask = sample_mask & coflow_use_chi.to(device=device).bool()
        else:
            sample_mask = sample_mask & torch.zeros_like(sample_mask, dtype=torch.bool)
        mask = mask & sample_mask[res_to_batch]
    decoy_chi_weight = getattr(decoy, "chi_loss_weight", None)
    chi_weight = None
    if torch.is_tensor(decoy_chi_weight) and int(decoy_chi_weight.numel()) == int(chi_res_index.numel()):
        chi_weight = decoy_chi_weight.to(device=device, dtype=torch.float32)[idx].clamp_min(0.0)
    beta = float(getattr(cfg, "coflow_chi_huber_beta", 0.5))
    loss = _periodic_huber(pred, target, mask, beta=beta, weight=chi_weight)
    n = float(mask.to(torch.float32).sum().item())
    mask_bool = mask.to(torch.bool)
    raw_pred = _aux_tensor("chi_dot_raw")
    direct_pred = _aux_tensor("chi_dot_direct")
    residual_pred = _aux_tensor("chi_dot_residual")
    gate = _aux_tensor("chi_response_gate")

    legacy_direct_loss = _zero(device)
    legacy_raw_loss = _zero(device)
    legacy_step_loss = _zero(device)
    legacy_gate_loss = _zero(device)
    if direct_pred is not None and float(getattr(cfg, "w_coflow_chi_legacy_direct", 0.0)) > 0.0:
        legacy_direct_loss = _periodic_huber(direct_pred, target, mask, beta=beta, weight=chi_weight)
    if raw_pred is not None and float(getattr(cfg, "w_coflow_chi_legacy_raw", 0.0)) > 0.0:
        legacy_raw_loss = _periodic_huber(raw_pred, target, mask, beta=beta, weight=chi_weight)
    if float(getattr(cfg, "w_coflow_chi_legacy_step", 0.0)) > 0.0 and isinstance(aux, dict):
        raw_steps = aux.get("chi_step_dots_raw", tuple())
        step_losses: list[torch.Tensor] = []
        if isinstance(raw_steps, (tuple, list)):
            for sd in raw_steps:
                if torch.is_tensor(sd) and int(sd.numel()) == int(local_chi_index.numel()):
                    sd_keep = sd.to(device=device, dtype=torch.float32)[keep]
                    step_losses.append(_periodic_huber(sd_keep, target, mask, beta=beta, weight=chi_weight))
        if step_losses:
            legacy_step_loss = torch.stack(step_losses).mean()
    gating_enabled = bool(aux.get("protein_dof_gating_enabled", True)) if isinstance(aux, dict) else True
    if gating_enabled and gate is not None and float(getattr(cfg, "w_coflow_chi_gate_open", 0.0)) > 0.0:
        legacy_gate_loss = _gate_open_loss(
            gate,
            mask_bool,
            target=float(getattr(cfg, "coflow_chi_gate_open_target", 0.35)),
        )
    step_stats = _step_tuple_stats(getattr(preds, "chi_step_dots", tuple()), mask_bool)
    raw_step_stats = _step_tuple_stats(aux.get("chi_step_dots_raw", tuple()) if isinstance(aux, dict) else tuple(), mask_bool)
    total_loss = (
        loss
        + float(getattr(cfg, "w_coflow_chi_legacy_direct", 0.0)) * legacy_direct_loss
        + float(getattr(cfg, "w_coflow_chi_legacy_raw", 0.0)) * legacy_raw_loss
        + float(getattr(cfg, "w_coflow_chi_legacy_step", 0.0)) * legacy_step_loss
        + float(getattr(cfg, "w_coflow_chi_gate_open", 0.0)) * legacy_gate_loss
    )
    return total_loss, {
        "n_chi": n,
        "local_n": float(local_chi_index.numel()),
        "candidate_n": float(target.numel()),
        "pred_abs": _masked_abs_mean(pred, mask_bool),
        "pred_abs_max": _masked_abs_max(pred, mask_bool),
        "pred_abs_all": _all_abs_mean(pred),
        "pred_abs_max_all": _all_abs_max(pred),
        "pred_nonzero_frac": _masked_nonzero_frac(pred, mask_bool),
        "pred_nonzero_frac_all": _all_nonzero_frac(pred),
        "raw_pred_abs": _masked_abs_mean(raw_pred, mask_bool) if raw_pred is not None else 0.0,
        "raw_pred_abs_max": _masked_abs_max(raw_pred, mask_bool) if raw_pred is not None else 0.0,
        "raw_pred_abs_all": _all_abs_mean(raw_pred) if raw_pred is not None else 0.0,
        "raw_pred_abs_max_all": _all_abs_max(raw_pred) if raw_pred is not None else 0.0,
        "raw_pred_nonzero_frac": _masked_nonzero_frac(raw_pred, mask_bool) if raw_pred is not None else 0.0,
        "raw_pred_available": 1.0 if raw_pred is not None else 0.0,
        "direct_pred_abs": _masked_abs_mean(direct_pred, mask_bool) if direct_pred is not None else 0.0,
        "direct_pred_abs_max": _masked_abs_max(direct_pred, mask_bool) if direct_pred is not None else 0.0,
        "direct_pred_abs_all": _all_abs_mean(direct_pred) if direct_pred is not None else 0.0,
        "direct_pred_abs_max_all": _all_abs_max(direct_pred) if direct_pred is not None else 0.0,
        "direct_pred_nonzero_frac": _masked_nonzero_frac(direct_pred, mask_bool) if direct_pred is not None else 0.0,
        "direct_pred_available": 1.0 if direct_pred is not None else 0.0,
        "residual_pred_abs": _masked_abs_mean(residual_pred, mask_bool) if residual_pred is not None else 0.0,
        "residual_pred_abs_max": _masked_abs_max(residual_pred, mask_bool) if residual_pred is not None else 0.0,
        "residual_pred_abs_all": _all_abs_mean(residual_pred) if residual_pred is not None else 0.0,
        "residual_pred_abs_max_all": _all_abs_max(residual_pred) if residual_pred is not None else 0.0,
        "residual_pred_nonzero_frac": _masked_nonzero_frac(residual_pred, mask_bool) if residual_pred is not None else 0.0,
        "residual_pred_available": 1.0 if residual_pred is not None else 0.0,
        "gate_mean": float(gate.detach()[mask_bool].mean().item()) if gate is not None and n > 0 else 0.0,
        "gate_min": float(gate.detach()[mask_bool].min().item()) if gate is not None and n > 0 else 0.0,
        "gate_max": float(gate.detach()[mask_bool].max().item()) if gate is not None and n > 0 else 0.0,
        "gate_mean_all": float(gate.detach().mean().item()) if gate is not None and gate.numel() > 0 else 0.0,
        "gate_available": 1.0 if gate is not None else 0.0,
        "step_pred_abs": step_stats["mean"],
        "step_pred_abs_max": step_stats["max"],
        "step_pred_nonzero_frac": step_stats["nonzero_frac"],
        "step_pred_n_steps": step_stats["n_steps"],
        "raw_step_pred_abs": raw_step_stats["mean"],
        "raw_step_pred_abs_max": raw_step_stats["max"],
        "raw_step_pred_nonzero_frac": raw_step_stats["nonzero_frac"],
        "target_abs": _masked_abs_mean(target, mask_bool),
        "target_abs_max": _masked_abs_max(target, mask_bool),
        "weight_mean": float(chi_weight.detach()[mask_bool].mean().item()) if torch.is_tensor(chi_weight) and n > 0 else 0.0,
        "target_source_decoy": 1.0 if target_source_decoy else 0.0,
        "base_loss": float(loss.detach().item()) if torch.is_tensor(loss) else 0.0,
        "legacy_direct_loss": float(legacy_direct_loss.detach().item()) if torch.is_tensor(legacy_direct_loss) else 0.0,
        "legacy_raw_loss": float(legacy_raw_loss.detach().item()) if torch.is_tensor(legacy_raw_loss) else 0.0,
        "legacy_step_loss": float(legacy_step_loss.detach().item()) if torch.is_tensor(legacy_step_loss) else 0.0,
        "legacy_gate_loss": float(legacy_gate_loss.detach().item()) if torch.is_tensor(legacy_gate_loss) else 0.0,
    }


def coflow_endpoint_loss(preds: Any, aux: Any, batch: Any, decoy: CoFlowOnlineDecoyBatch, cfg: Any) -> dict[str, Any]:
    device = decoy.lig_pos_t.device
    z = _zero(device)

    loss_lig_tr = _vector_huber(
        preds.v_trans,
        decoy.v_trans_target.to(device=preds.v_trans.device, dtype=preds.v_trans.dtype),
        decoy.lig_mask,
        beta=float(getattr(cfg, "coflow_lig_tr_huber_beta", 0.5)),
    )
    loss_lig_rot = _vector_huber(
        preds.omega,
        decoy.omega_target.to(device=preds.omega.device, dtype=preds.omega.dtype),
        decoy.lig_mask,
        beta=float(getattr(cfg, "coflow_lig_rot_huber_beta", 0.5)),
    )
    if torch.is_tensor(getattr(preds, "theta_dot", None)) and preds.theta_dot.numel() == decoy.theta_target.numel():
        target_th = decoy.theta_target.to(device=preds.theta_dot.device, dtype=preds.theta_dot.dtype)
        loss_lig_tor = _periodic_huber(
            preds.theta_dot,
            target_th,
            decoy.torsion_mask,
            beta=float(getattr(cfg, "coflow_lig_torsion_huber_beta", 0.5)),
        )
        tor_min_abs_rad = float(getattr(cfg, "coflow_lig_tor_aux_min_abs_deg", 5.0)) * 3.141592653589793 / 180.0
        tor_sign_margin_rad = float(getattr(cfg, "coflow_lig_tor_sign_margin_deg", 5.0)) * 3.141592653589793 / 180.0
        loss_lig_tor_amp = _torsion_amp_loss(
            preds.theta_dot,
            target_th,
            decoy.torsion_mask,
            min_abs_rad=tor_min_abs_rad,
            beta=float(getattr(cfg, "coflow_lig_torsion_amp_huber_beta", 0.5)),
        )
        loss_lig_tor_sign = _torsion_sign_loss(
            preds.theta_dot,
            target_th,
            decoy.torsion_mask,
            min_abs_rad=tor_min_abs_rad,
            margin_rad=tor_sign_margin_rad,
        )
        tor_min_ratio = float(getattr(cfg, "coflow_lig_tor_min_amp_ratio", 0.75))
        loss_lig_tor_underamp = _torsion_underamp_loss(
            preds.theta_dot,
            target_th,
            decoy.torsion_mask,
            min_abs_rad=tor_min_abs_rad,
            min_ratio=tor_min_ratio,
            beta=float(getattr(cfg, "coflow_lig_torsion_amp_huber_beta", 0.5)),
        )
        tor_mask_f = decoy.torsion_mask.to(device=preds.theta_dot.device)
        if bool(tor_mask_f.any()):
            diff = wrap_angle_rad(preds.theta_dot.to(torch.float32) - target_th.to(torch.float32))
            sign_acc = ((torch.sign(preds.theta_dot.to(torch.float32)) == torch.sign(target_th.to(torch.float32))) | (target_th.abs() < 1e-4))
            amp = preds.theta_dot.detach().abs() / target_th.detach().abs().clamp_min(1e-4)
            hard_mask = tor_mask_f & (target_th.detach().abs() >= tor_min_abs_rad)
            underamp = hard_mask & (preds.theta_dot.detach().abs() < target_th.detach().abs() * tor_min_ratio)
            torsion_stats = {
                "torsion_n": float(tor_mask_f.to(torch.float32).sum().item()),
                "torsion_hard_n": float(hard_mask.to(torch.float32).sum().item()),
                "torsion_pred_abs": float(preds.theta_dot.detach().abs()[tor_mask_f].mean().item()),
                "torsion_target_abs": float(target_th.detach().abs()[tor_mask_f].mean().item()),
                "torsion_amp_ratio": float(amp[tor_mask_f].clamp(max=10.0).mean().item()),
                "torsion_amp_ratio_hard": float(amp[hard_mask].clamp(max=10.0).mean().item()) if bool(hard_mask.any()) else 0.0,
                "torsion_sign_acc": float(sign_acc[tor_mask_f].to(torch.float32).mean().item()),
                "torsion_wrapped_mae": float(diff.detach().abs()[tor_mask_f].mean().item()),
                "torsion_amp_loss": float(loss_lig_tor_amp.detach().item()),
                "torsion_sign_loss": float(loss_lig_tor_sign.detach().item()),
                "torsion_underamp_loss": float(loss_lig_tor_underamp.detach().item()),
                "torsion_underamp_frac": float(underamp.to(torch.float32).sum().item() / max(1.0, hard_mask.to(torch.float32).sum().item())),
                "torsion_underamp_valid_mask_source": "decoy_torsion_mask_only",
                "torsion_underamp_valid_mask_source_id": 1.0,
            }
        else:
            torsion_stats = {
                "torsion_n": 0.0,
                "torsion_hard_n": 0.0,
                "torsion_pred_abs": 0.0,
                "torsion_target_abs": 0.0,
                "torsion_amp_ratio": 0.0,
                "torsion_amp_ratio_hard": 0.0,
                "torsion_sign_acc": 0.0,
                "torsion_wrapped_mae": 0.0,
                "torsion_amp_loss": 0.0,
                "torsion_sign_loss": 0.0,
                "torsion_underamp_loss": 0.0,
                "torsion_underamp_frac": 0.0,
                "torsion_underamp_valid_mask_source": "decoy_torsion_mask_only",
                "torsion_underamp_valid_mask_source_id": 1.0,
            }
    else:
        loss_lig_tor = z
        loss_lig_tor_amp = z
        loss_lig_tor_sign = z
        loss_lig_tor_underamp = z
        torsion_stats = {
            "torsion_n": 0.0,
            "torsion_hard_n": 0.0,
            "torsion_pred_abs": 0.0,
            "torsion_target_abs": 0.0,
            "torsion_amp_ratio": 0.0,
            "torsion_amp_ratio_hard": 0.0,
            "torsion_sign_acc": 0.0,
            "torsion_wrapped_mae": 0.0,
            "torsion_amp_loss": 0.0,
            "torsion_sign_loss": 0.0,
            "torsion_underamp_loss": 0.0,
            "torsion_underamp_frac": 0.0,
            "torsion_underamp_valid_mask_source": "decoy_torsion_mask_only",
            "torsion_underamp_valid_mask_source_id": 1.0,
        }

    res_tr_pred = getattr(preds, "res_tr_update", None)
    res_rot_pred = getattr(preds, "res_rot_update", None)
    if torch.is_tensor(res_tr_pred) and res_tr_pred.numel() == decoy.res_tr_target.numel():
        res_weight = getattr(decoy, "res_loss_weight", None)
        if not (torch.is_tensor(res_weight) and int(res_weight.numel()) == int(decoy.res_mask.numel())):
            res_weight = None
        loss_res_tr = _vector_huber(
            res_tr_pred,
            decoy.res_tr_target.to(device=res_tr_pred.device, dtype=res_tr_pred.dtype),
            decoy.res_mask,
            beta=float(getattr(cfg, "coflow_res_tr_huber_beta", 0.5)),
            weight=res_weight,
        )
        loss_stable_tr = _vector_huber(
            res_tr_pred,
            torch.zeros_like(res_tr_pred),
            decoy.stable_res_mask,
            beta=float(getattr(cfg, "coflow_stable_core_huber_beta", 0.2)),
        )
    else:
        loss_res_tr = z
        loss_stable_tr = z
    if torch.is_tensor(res_rot_pred) and res_rot_pred.numel() == decoy.res_rot_target.numel():
        res_weight = getattr(decoy, "res_loss_weight", None)
        if not (torch.is_tensor(res_weight) and int(res_weight.numel()) == int(decoy.res_mask.numel())):
            res_weight = None
        loss_res_rot = _vector_huber(
            res_rot_pred,
            decoy.res_rot_target.to(device=res_rot_pred.device, dtype=res_rot_pred.dtype),
            decoy.res_mask,
            beta=float(getattr(cfg, "coflow_res_rot_huber_beta", 0.25)),
            weight=res_weight,
        )
        loss_stable_rot = _vector_huber(
            res_rot_pred,
            torch.zeros_like(res_rot_pred),
            decoy.stable_res_mask,
            beta=float(getattr(cfg, "coflow_stable_core_huber_beta", 0.2)),
        )
    else:
        loss_res_rot = z
        loss_stable_rot = z

    loss_chi, chi_stats = _chi_endpoint_loss(preds, aux, batch, decoy, cfg)
    loss_allres_chi, allres_chi_stats = _allres_chi_endpoint_loss(preds, batch, decoy, cfg)
    loss_stable = loss_stable_tr + loss_stable_rot
    loss = (
        float(getattr(cfg, "w_coflow_lig_tr", 0.10)) * loss_lig_tr
        + float(getattr(cfg, "w_coflow_lig_rot", 0.10)) * loss_lig_rot
        + float(getattr(cfg, "w_coflow_lig_tor", 0.25)) * loss_lig_tor
        + float(getattr(cfg, "w_coflow_lig_tor_amp", 0.25)) * loss_lig_tor_amp
        + float(getattr(cfg, "w_coflow_lig_tor_sign", 0.10)) * loss_lig_tor_sign
        + float(getattr(cfg, "w_coflow_lig_tor_underamp", 1.00)) * loss_lig_tor_underamp
        + float(getattr(cfg, "w_coflow_res_tr", 0.05)) * loss_res_tr
        + float(getattr(cfg, "w_coflow_res_rot", 0.05)) * loss_res_rot
        + float(getattr(cfg, "w_coflow_chi", 0.05)) * loss_chi
        + float(getattr(cfg, "w_fullres_chi", 0.0)) * loss_allres_chi
        + float(getattr(cfg, "w_coflow_stable_core", 0.02)) * loss_stable
    )

    stats = dict(decoy.stats)
    stats.update(torsion_stats)
    stats.update({
        "chi_n": chi_stats.get("n_chi", 0.0),
        "chi_local_n": chi_stats.get("local_n", 0.0),
        "chi_candidate_n": chi_stats.get("candidate_n", 0.0),
        "chi_pred_abs": chi_stats.get("pred_abs", 0.0),
        "chi_pred_abs_max": chi_stats.get("pred_abs_max", 0.0),
        "chi_pred_abs_all": chi_stats.get("pred_abs_all", 0.0),
        "chi_pred_abs_max_all": chi_stats.get("pred_abs_max_all", 0.0),
        "chi_pred_nonzero_frac": chi_stats.get("pred_nonzero_frac", 0.0),
        "chi_pred_nonzero_frac_all": chi_stats.get("pred_nonzero_frac_all", 0.0),
        "chi_raw_pred_abs": chi_stats.get("raw_pred_abs", 0.0),
        "chi_raw_pred_abs_max": chi_stats.get("raw_pred_abs_max", 0.0),
        "chi_raw_pred_abs_all": chi_stats.get("raw_pred_abs_all", 0.0),
        "chi_raw_pred_abs_max_all": chi_stats.get("raw_pred_abs_max_all", 0.0),
        "chi_raw_pred_nonzero_frac": chi_stats.get("raw_pred_nonzero_frac", 0.0),
        "chi_raw_pred_available": chi_stats.get("raw_pred_available", 0.0),
        "chi_direct_pred_abs": chi_stats.get("direct_pred_abs", 0.0),
        "chi_direct_pred_abs_max": chi_stats.get("direct_pred_abs_max", 0.0),
        "chi_direct_pred_abs_all": chi_stats.get("direct_pred_abs_all", 0.0),
        "chi_direct_pred_abs_max_all": chi_stats.get("direct_pred_abs_max_all", 0.0),
        "chi_direct_pred_nonzero_frac": chi_stats.get("direct_pred_nonzero_frac", 0.0),
        "chi_direct_pred_available": chi_stats.get("direct_pred_available", 0.0),
        "chi_residual_pred_abs": chi_stats.get("residual_pred_abs", 0.0),
        "chi_residual_pred_abs_max": chi_stats.get("residual_pred_abs_max", 0.0),
        "chi_residual_pred_abs_all": chi_stats.get("residual_pred_abs_all", 0.0),
        "chi_residual_pred_abs_max_all": chi_stats.get("residual_pred_abs_max_all", 0.0),
        "chi_residual_pred_nonzero_frac": chi_stats.get("residual_pred_nonzero_frac", 0.0),
        "chi_residual_pred_available": chi_stats.get("residual_pred_available", 0.0),
        "chi_gate_mean": chi_stats.get("gate_mean", 0.0),
        "chi_gate_min": chi_stats.get("gate_min", 0.0),
        "chi_gate_max": chi_stats.get("gate_max", 0.0),
        "chi_gate_mean_all": chi_stats.get("gate_mean_all", 0.0),
        "chi_gate_available": chi_stats.get("gate_available", 0.0),
        "chi_step_pred_abs": chi_stats.get("step_pred_abs", 0.0),
        "chi_step_pred_abs_max": chi_stats.get("step_pred_abs_max", 0.0),
        "chi_step_pred_nonzero_frac": chi_stats.get("step_pred_nonzero_frac", 0.0),
        "chi_step_pred_n_steps": chi_stats.get("step_pred_n_steps", 0.0),
        "chi_raw_step_pred_abs": chi_stats.get("raw_step_pred_abs", 0.0),
        "chi_raw_step_pred_abs_max": chi_stats.get("raw_step_pred_abs_max", 0.0),
        "chi_raw_step_pred_nonzero_frac": chi_stats.get("raw_step_pred_nonzero_frac", 0.0),
        "chi_target_abs": chi_stats.get("target_abs", 0.0),
        "chi_target_abs_max": chi_stats.get("target_abs_max", 0.0),
        "chi_weight_mean": chi_stats.get("weight_mean", 0.0),
        "chi_base_loss": chi_stats.get("base_loss", 0.0),
        "chi_legacy_direct_loss": chi_stats.get("legacy_direct_loss", 0.0),
        "chi_legacy_raw_loss": chi_stats.get("legacy_raw_loss", 0.0),
        "chi_legacy_step_loss": chi_stats.get("legacy_step_loss", 0.0),
        "chi_legacy_gate_loss": chi_stats.get("legacy_gate_loss", 0.0),
        "chi_reason_no_pred": chi_stats.get("reason_no_pred", 0.0),
        "chi_reason_no_local_index": chi_stats.get("reason_no_local_index", 0.0),
        "chi_reason_no_target": chi_stats.get("reason_no_target", 0.0),
        "chi_reason_bad_local_index": chi_stats.get("reason_bad_local_index", 0.0),
        "chi_reason_pred_size_mismatch": chi_stats.get("reason_pred_size_mismatch", 0.0),
        "chi_target_source_decoy": chi_stats.get("target_source_decoy", 0.0),
        "allres_chi_n": allres_chi_stats.get("n", 0.0),
        "allres_chi_candidate_n": allres_chi_stats.get("candidate_n", 0.0),
        "allres_chi_pred_abs": allres_chi_stats.get("pred_abs", 0.0),
        "allres_chi_pred_abs_all": allres_chi_stats.get("pred_abs_all", 0.0),
        "allres_chi_target_abs": allres_chi_stats.get("target_abs", 0.0),
        "allres_chi_target_abs_max": allres_chi_stats.get("target_abs_max", 0.0),
        "allres_chi_gate_mean": allres_chi_stats.get("gate_mean", 0.0),
        "allres_chi_gate_available": allres_chi_stats.get("gate_available", 0.0),
        "allres_chi_weight_mean": allres_chi_stats.get("weight_mean", 0.0),
        "allres_chi_base_loss": allres_chi_stats.get("base_loss", 0.0),
        "res_tr_pred_norm": float(res_tr_pred.detach().norm(dim=-1)[decoy.res_mask].mean().item()) if torch.is_tensor(res_tr_pred) and bool(decoy.res_mask.any()) else 0.0,
        "res_rot_pred_norm": float(res_rot_pred.detach().norm(dim=-1)[decoy.res_mask].mean().item()) if torch.is_tensor(res_rot_pred) and bool(decoy.res_mask.any()) else 0.0,
        "coflow_res_tr_target_abs": float(decoy.res_tr_target.detach().to(torch.float32).norm(dim=-1)[decoy.res_mask].mean().item()) if torch.is_tensor(getattr(decoy, "res_tr_target", None)) and bool(decoy.res_mask.any()) else 0.0,
        "coflow_res_rot_target_abs": float(decoy.res_rot_target.detach().to(torch.float32).norm(dim=-1)[decoy.res_mask].mean().item()) if torch.is_tensor(getattr(decoy, "res_rot_target", None)) and bool(decoy.res_mask.any()) else 0.0,
        "res_tr_pred_abs": float(res_tr_pred.detach().to(torch.float32).norm(dim=-1)[decoy.res_mask].mean().item()) if torch.is_tensor(res_tr_pred) and bool(decoy.res_mask.any()) else 0.0,
        "res_rot_pred_abs": float(res_rot_pred.detach().to(torch.float32).norm(dim=-1)[decoy.res_mask].mean().item()) if torch.is_tensor(res_rot_pred) and bool(decoy.res_mask.any()) else 0.0,
    })
    try:
        gate = getattr(preds, "res_frame_gate", None)
        if torch.is_tensor(gate) and int(gate.numel()) == int(decoy.res_mask.numel()):
            g = gate.detach().to(torch.float32).view(-1).clamp(0.0, 1.0)
            m = decoy.res_mask.to(device=g.device, dtype=torch.bool).view(-1)
            gm = g[m] if bool(m.any()) else g
            if int(gm.numel()) > 0:
                stats.update({
                    "res_frame_gate_mean": float(gm.mean().item()),
                    "res_frame_gate_p95": float(torch.quantile(gm, 0.95).item()) if int(gm.numel()) > 1 else float(gm.max().item()),
                    "res_frame_gate_active_frac": float((gm > 0.5).to(torch.float32).mean().item()),
                })
            else:
                stats.update({"res_frame_gate_mean": 0.0, "res_frame_gate_p95": 0.0, "res_frame_gate_active_frac": 0.0})
        else:
            stats.update({"res_frame_gate_mean": 0.0, "res_frame_gate_p95": 0.0, "res_frame_gate_active_frac": 0.0})
    except Exception:
        stats.update({"res_frame_gate_mean": 0.0, "res_frame_gate_p95": 0.0, "res_frame_gate_active_frac": 0.0})
    return {
        "loss": loss,
        "lig_tr": loss_lig_tr,
        "lig_rot": loss_lig_rot,
        "lig_tor": loss_lig_tor,
        "lig_tor_amp": loss_lig_tor_amp,
        "lig_tor_sign": loss_lig_tor_sign,
        "lig_tor_underamp": loss_lig_tor_underamp,
        "res_tr": loss_res_tr,
        "res_rot": loss_res_rot,
        "chi": loss_chi,
        "allres_chi": loss_allres_chi,
        "stable": loss_stable,
        "stats": stats,
    }
