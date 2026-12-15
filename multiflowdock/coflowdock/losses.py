from __future__ import annotations

"""Small CoFlowDock loss helpers.

These are intentionally framework-light and can be imported by the trainer when
wiring the next supervised apo-to-holo stages.  They operate on already-collated
PackedBatch tensors added in ``multiflowdock.data.collate``.
"""

import torch
import torch.nn.functional as F


def periodic_angle_loss_deg(pred_deg: torch.Tensor, target_deg: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Periodic angle loss, 1 - cos(delta), with degree inputs."""
    if pred_deg.numel() == 0:
        return pred_deg.new_tensor(0.0)
    delta = (pred_deg.float() - target_deg.float()) * torch.pi / 180.0
    loss = 1.0 - torch.cos(delta)
    if mask is not None:
        m = mask.to(loss.device).bool().view(-1)
        loss = loss.view(-1)
        if m.numel() != loss.numel() or not bool(m.any()):
            return loss.new_tensor(0.0)
        return loss[m].mean()
    return loss.mean()


def residue_frame_endpoint_loss(
    pred_holo_res_pos: torch.Tensor,
    target_holo_res_pos: torch.Tensor,
    valid_mask: torch.Tensor,
    stable_core_mask: torch.Tensor | None = None,
    stable_core_weight: float = 0.1,
) -> torch.Tensor:
    """Endpoint loss for residue-frame flow targets.

    ``pred_holo_res_pos`` is a predicted holo-like residue position tensor;
    ``target_holo_res_pos`` should be `batch.coflow_holo_res_pos`.
    Stable-core residues can be down-weighted rather than ignored so the model is
    discouraged from drifting the protein core.
    """
    if pred_holo_res_pos.numel() == 0 or target_holo_res_pos.numel() == 0:
        return pred_holo_res_pos.new_tensor(0.0)
    err = F.smooth_l1_loss(pred_holo_res_pos.float(), target_holo_res_pos.float(), reduction="none").sum(dim=-1)
    valid = valid_mask.to(err.device).bool().view(-1)
    if valid.numel() != err.numel() or not bool(valid.any()):
        return err.new_tensor(0.0)
    w = torch.ones_like(err)
    if stable_core_mask is not None and stable_core_mask.numel() == err.numel():
        w = torch.where(stable_core_mask.to(err.device).bool().view(-1), w * float(stable_core_weight), w)
    return (err[valid] * w[valid]).sum() / w[valid].sum().clamp_min(1e-8)


def bridge_center_loss(
    pred_centers: torch.Tensor,
    target_centers_b0_to_b5: torch.Tensor,
    state_index: int | torch.Tensor,
) -> torch.Tensor:
    """Loss against B0-B5 ligand-center semantic anchors.

    This is not a coordinate morph loss. It only constrains ligand-center progress
    at selected bridge states; full ligand internal repair remains handled by SE(3)
    and torsion losses.
    """
    if pred_centers.numel() == 0 or target_centers_b0_to_b5.numel() == 0:
        return pred_centers.new_tensor(0.0)
    if isinstance(state_index, int):
        target = target_centers_b0_to_b5[:, int(state_index)].to(pred_centers.device)
    else:
        idx = state_index.to(pred_centers.device).long().clamp(0, 5)
        target = target_centers_b0_to_b5.to(pred_centers.device)[torch.arange(pred_centers.shape[0], device=pred_centers.device), idx]
    return F.smooth_l1_loss(pred_centers.float(), target.float())


def coldbridge_distance_glidepath_loss(
    pred_pair_dist_path: torch.Tensor,
    target_pair_dist_path: torch.Tensor,
    pair_weight: torch.Tensor | None = None,
    pair_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """ColdBridge atom-pair distance glidepath loss.

    Inspired by cold-inbetweening, the target is not raw coordinate morphing but
    a smooth path of selected atom-pair distances between apo/start and holo/end
    states. Inputs are shaped ``[n_pair, n_path]``.
    """
    if pred_pair_dist_path.numel() == 0 or target_pair_dist_path.numel() == 0:
        return pred_pair_dist_path.new_tensor(0.0)
    pred = pred_pair_dist_path.float()
    target = target_pair_dist_path.to(pred.device).float()
    if pred.shape != target.shape:
        return pred.new_tensor(0.0)
    loss = F.smooth_l1_loss(pred, target, reduction="none")
    if pair_weight is not None and pair_weight.numel() == pred.shape[0]:
        w = pair_weight.to(pred.device).float().view(-1, 1)
        loss = loss * w
        denom = w.sum().clamp_min(1e-8) * pred.shape[1]
    else:
        denom = torch.tensor(float(loss.numel()), device=pred.device, dtype=pred.dtype).clamp_min(1.0)
    if pair_mask is not None and pair_mask.numel() == pred.shape[0]:
        m = pair_mask.to(pred.device).bool().view(-1, 1)
        loss = torch.where(m, loss, torch.zeros_like(loss))
        denom = m.float().sum().clamp_min(1.0) * pred.shape[1]
    return loss.sum() / denom


def coldbridge_path_smoothness_loss(path_values: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Penalize abrupt changes along a dense ColdBridge p-grid."""
    if path_values.numel() == 0 or path_values.shape[-2] < 2:
        return path_values.new_tensor(0.0)
    # Supports [..., P, D] or [..., P].
    diff = path_values.float().diff(dim=-2 if path_values.ndim >= 2 else 0)
    loss = diff.pow(2)
    if valid_mask is not None and valid_mask.numel() > 0:
        # valid mask can be [B,P] or [P]; use adjacent validity.
        vm = valid_mask.to(path_values.device).bool()
        if vm.ndim >= 1 and vm.shape[-1] == path_values.shape[-2]:
            vm2 = torch.logical_and(vm[..., 1:], vm[..., :-1]).float()
            while vm2.ndim < loss.ndim:
                vm2 = vm2.unsqueeze(-1)
            loss = loss * vm2
            return loss.sum() / vm2.sum().clamp_min(1.0)
    return loss.mean()


def torsion_unwrapped_amplitude_loss_deg(
    pred_delta_deg: torch.Tensor,
    target_delta_unwrapped_deg: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Calibrate torsion amplitude against unwrapped ColdBridge target."""
    if pred_delta_deg.numel() == 0 or target_delta_unwrapped_deg.numel() == 0:
        return pred_delta_deg.new_tensor(0.0)
    pred = pred_delta_deg.float().view(-1)
    target = target_delta_unwrapped_deg.to(pred.device).float().view(-1)
    n = min(pred.numel(), target.numel())
    if n <= 0:
        return pred.new_tensor(0.0)
    pred = pred[:n]
    target = target[:n]
    loss = F.smooth_l1_loss(pred, target, reduction="none")
    if valid_mask is not None:
        m = valid_mask.to(pred.device).bool().view(-1)[:n]
        if bool(m.any()):
            return loss[m].mean()
        return loss.new_tensor(0.0)
    return loss.mean()
