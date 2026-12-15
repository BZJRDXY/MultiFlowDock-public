from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch

from .contracts import DynamicV2Output, DynamicV2Targets, DynamicV2State


@dataclass(frozen=True)
class DynamicV2LossConfig:
    lig_translation: float = 1.0
    lig_rotation: float = 1.0
    lig_torsion: float = 1.0
    prot_frame_translation: float = 1.0
    prot_frame_rotation: float = 1.0
    prot_chi: float = 1.0
    # Disabled for the corrected constrained path until the auxiliary itself
    # is defined by the same multi-step dynamics. Six-DOF FM remains active.
    coordinate_aux: float = 0.0
    peptide_aux: float = 0.0


def _masked_mse(pred: torch.Tensor, target: torch.Tensor,
                mask: torch.Tensor | None = None,
                weight: torch.Tensor | None = None,
                sample_index: torch.Tensor | None = None,
                sample_n: int = 1) -> torch.Tensor:
    error = (pred - target).square()
    if error.ndim > 1:
        error = error.mean(dim=tuple(range(1, error.ndim)))
    keep = torch.ones_like(error, dtype=torch.bool) if mask is None else mask.bool()
    if not bool(keep.any()):
        return pred.sum() * 0
    error = error[keep]
    if sample_index is not None:
        ids = sample_index[keep].long()
        w = torch.ones_like(error) if weight is None else weight.to(error)[keep].clamp_min(0)
        numerator = error.new_zeros(sample_n).index_add(0, ids, error * w)
        denominator = error.new_zeros(sample_n).index_add(0, ids, w)
        # Samples without a valid DOF contribute zero, not a different batch weight.
        return (numerator / denominator.clamp_min(1e-8)).mean()
    if weight is None:
        return error.mean()
    w = weight.to(error)[keep].clamp_min(0)
    return (error * w).sum() / w.sum().clamp_min(1e-8)


def dynamic_v2_flow_loss(pred: DynamicV2Output, target: DynamicV2Targets,
                         batch_targets: Mapping[str, object],
                         cfg: DynamicV2LossConfig = DynamicV2LossConfig(), *,
                         inputs: Mapping[str, object], state: DynamicV2State) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Six independent FM velocity losses; target-only masks stay loss-only."""

    if cfg.peptide_aux != 0:
        raise ValueError("DYNAMIC_V2_AUXILIARY_LOSS_NOT_IMPLEMENTED")
    if cfg.coordinate_aux != 0:
        raise ValueError("DYNAMIC_V2_COORDINATE_AUX_REQUIRES_CONSTRAINED_ROLLOUT")

    sample_n = state.t.numel()
    tor_ptr = inputs["lig_torsion_ptr"]
    tor_batch = torch.repeat_interleave(torch.arange(sample_n, device=state.t.device), tor_ptr[1:] - tor_ptr[:-1])
    def mse(p, y, mask=None, weight=None, ids=None):
        return _masked_mse(p, y, mask, weight, ids, sample_n)

    def tensor(key: str) -> torch.Tensor:
        value = batch_targets.get(key)
        if not torch.is_tensor(value):
            raise KeyError(f"DYNAMIC_V2_TARGET_FIELD_MISSING:{key}")
        return value

    terms = {
        "lig_translation": mse(pred.lig_translation_velocity, target.lig_translation_velocity),
        "lig_rotation": mse(pred.lig_rotation_velocity, target.lig_rotation_velocity, target.lig_rotation_mask,
                            ids=torch.arange(sample_n, device=state.t.device)),
        "lig_torsion": mse(pred.lig_torsion_velocity, target.lig_torsion_velocity, target.lig_torsion_mask, ids=tor_batch),
        "prot_frame_translation": mse(
            pred.prot_frame_translation_velocity, target.prot_frame_translation_velocity,
            target.prot_frame_mask, tensor("target_res_frame_loss_weight"), inputs["res_batch"]),
        "prot_frame_rotation": mse(
            pred.prot_frame_rotation_velocity, target.prot_frame_rotation_velocity,
            target.prot_frame_mask, tensor("target_res_frame_loss_weight"), inputs["res_batch"]),
        "prot_chi": mse(
            pred.prot_chi_velocity, target.prot_chi_velocity,
            target.prot_chi_mask, tensor("target_chi_loss_weight"), inputs["chi_batch"]),
    }
    total = sum(terms[name] * float(getattr(cfg, name)) for name in terms)
    terms["coordinate_aux_weight"] = total.new_tensor(cfg.coordinate_aux)
    terms["peptide_aux_weight"] = total.new_tensor(cfg.peptide_aux)
    return total, terms
