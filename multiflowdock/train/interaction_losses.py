from __future__ import annotations

import torch
import torch.nn.functional as F


_INTER_TYPE_CLASS_WEIGHT = torch.tensor([
    1.00, 1.75, 1.75, 1.60, 1.60, 1.35, 1.35, 1.45, 1.45, 1.45, 1.45, 1.15, 1.15, 1.75
], dtype=torch.float32)


def _class_weights(device: torch.device, n_type: int) -> torch.Tensor:
    base = _INTER_TYPE_CLASS_WEIGHT.to(device=device)
    if int(n_type) <= int(base.numel()):
        return base[:n_type]
    pad = torch.ones((int(n_type) - int(base.numel()),), device=device, dtype=base.dtype)
    return torch.cat([base, pad], dim=0)


def pair_multilabel_focal_loss(
    logits: torch.Tensor,
    target_mask: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
    gamma_pos: float = 2.0,
    gamma_neg: float = 1.0,
    class_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    if logits is None or target_mask is None:
        z = logits if torch.is_tensor(logits) else target_mask
        if torch.is_tensor(z):
            return z.new_zeros(())
        return torch.tensor(0.0)
    if logits.numel() == 0 or target_mask.numel() == 0:
        return logits.new_zeros(())
    if target_mask.ndim == 1:
        target_mask = target_mask.view(-1, 1)
    nt = min(int(logits.shape[-1]), int(target_mask.shape[-1]))
    if nt <= 0:
        return logits.new_zeros(())
    logits = logits[..., :nt].float()
    target = target_mask[..., :nt].float().to(logits.device)
    prob = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    pt = prob * target + (1.0 - prob) * (1.0 - target)
    gamma = target * float(gamma_pos) + (1.0 - target) * float(gamma_neg)
    mod = (1.0 - pt).clamp_min(1e-6).pow(gamma)
    loss = ce * mod
    if class_weight is None:
        cw = _class_weights(logits.device, nt)
    else:
        cw = class_weight.to(logits.device, dtype=logits.dtype)
        if int(cw.numel()) < nt:
            pad = torch.ones((nt - int(cw.numel()),), device=logits.device, dtype=logits.dtype)
            cw = torch.cat([cw, pad], dim=0)
        cw = cw[:nt]
    loss = loss * cw.view(1, -1)
    if sample_weight is not None and torch.is_tensor(sample_weight) and sample_weight.numel() == logits.shape[0]:
        w = sample_weight.to(logits.device, dtype=logits.dtype).clamp_min(0.0).view(-1, 1)
        loss = loss * w
        denom = (w.expand_as(loss)).sum().clamp_min(1.0)
    else:
        denom = torch.tensor(float(loss.numel()), device=loss.device, dtype=loss.dtype).clamp_min(1.0)
    return loss.sum() / denom


def pair_distance_loss(
    pred_dist: torch.Tensor,
    target_dist: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    if pred_dist is None or target_dist is None:
        z = pred_dist if torch.is_tensor(pred_dist) else target_dist
        if torch.is_tensor(z):
            return z.new_zeros(())
        return torch.tensor(0.0)
    if pred_dist.numel() == 0 or target_dist.numel() == 0:
        return pred_dist.new_zeros(())

    n = min(int(pred_dist.numel()), int(target_dist.numel()))
    pred = pred_dist.view(-1)[:n].float()
    tgt = target_dist.view(-1)[:n].float().to(pred.device)
    finite = torch.isfinite(tgt)
    if not bool(finite.any()):
        return pred.new_zeros(())
    pred = pred[finite]
    tgt = tgt[finite]
    loss = F.smooth_l1_loss(pred, tgt, reduction='none')
    if sample_weight is not None and torch.is_tensor(sample_weight) and sample_weight.numel() >= n:
        w = sample_weight.view(-1)[:n].to(pred.device, dtype=pred.dtype)[finite].clamp_min(0.0)
        denom = w.sum().clamp_min(1.0)
        return (loss * w).sum() / denom
    return loss.mean() if loss.numel() > 0 else pred.new_zeros(())


def interaction_geometry_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    if pred is None or target is None or valid_mask is None:
        z = pred if torch.is_tensor(pred) else target
        if torch.is_tensor(z):
            return z.new_zeros(())
        return torch.tensor(0.0)
    if pred.numel() == 0 or target.numel() == 0 or valid_mask.numel() == 0:
        return pred.new_zeros(())
    n = min(int(pred.numel()), int(target.numel()), int(valid_mask.numel()))
    pred = pred.view(-1)[:n].float()
    tgt = target.view(-1)[:n].float().to(pred.device)
    mask = valid_mask.view(-1)[:n].to(pred.device).bool() & torch.isfinite(tgt)
    if not bool(mask.any()):
        return pred.new_zeros(())
    loss = F.smooth_l1_loss(pred[mask], tgt[mask], reduction='none')
    if sample_weight is not None and torch.is_tensor(sample_weight) and sample_weight.numel() >= n:
        w = sample_weight.view(-1)[:n].to(pred.device, dtype=pred.dtype)[mask].clamp_min(0.0)
        return (loss * w).sum() / w.sum().clamp_min(1.0)
    return loss.mean() if loss.numel() > 0 else pred.new_zeros(())


def interaction_geom_valid_masks(type_id: torch.Tensor) -> dict[str, torch.Tensor]:
    tid = type_id.long()
    dist = torch.isfinite(tid.to(torch.float32))
    ang = torch.zeros_like(dist, dtype=torch.bool)
    ang2 = torch.zeros_like(dist, dtype=torch.bool)
    off = torch.zeros_like(dist, dtype=torch.bool)
    # hbond / halogen / waterbridge
    ang |= (tid == 1) | (tid == 2) | (tid == 9) | (tid == 10) | (tid == 11) | (tid == 12)
    # waterbridge often stores a second angle in PLIP
    ang2 |= (tid == 11) | (tid == 12)
    # pi interactions
    ang |= (tid == 5) | (tid == 6)
    off |= (tid == 5) | (tid == 6) | (tid == 7) | (tid == 8)
    return {"dist": dist, "angle": ang, "angle2": ang2, "offset": off}
