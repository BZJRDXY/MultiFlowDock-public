"""Opt-in V2 torsion corruption target and loss-mask contract."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
import torch

from multiflowdock.chemistry.torsion_v2.schema import TorsionTopology
from multiflowdock.chemistry.torsion_v2.validator import validate_conformer_geometry
from multiflowdock.geometry.torsion_v2 import apply_torsion_v2_numpy, apply_torsion_v2_torch


@dataclass(frozen=True)
class TorsionV2CorruptionResult:
    corrupted_xyz: Any
    theta_dot_target: Any
    topology_valid_mask: Any
    target_geometry_valid_mask: Any
    applied_action_mask: Any
    loss_valid_mask: Any
    counters: dict[str, int]

    def metadata(self) -> dict[str, Any]:
        return {
            "topology_valid_mask": self.topology_valid_mask.tolist(),
            "target_geometry_valid_mask": self.target_geometry_valid_mask.tolist(),
            "applied_action_mask": self.applied_action_mask.tolist(),
            "loss_valid_mask": self.loss_valid_mask.tolist(),
            "counters": dict(self.counters),
        }


def combine_torsion_v2_loss_mask(
    topology_mask: Any,
    geometry_mask: Any,
    applied_mask: Any,
    external_target_mask: Any | None = None,
) -> Any:
    """The target is valid only when topology, geometry and actual action agree."""
    if torch.is_tensor(topology_mask) or torch.is_tensor(geometry_mask) or torch.is_tensor(applied_mask):
        ref = next(x for x in (topology_mask, geometry_mask, applied_mask, external_target_mask) if torch.is_tensor(x))
        result = torch.as_tensor(topology_mask, dtype=torch.bool, device=ref.device)
        result &= torch.as_tensor(geometry_mask, dtype=torch.bool, device=ref.device)
        result &= torch.as_tensor(applied_mask, dtype=torch.bool, device=ref.device)
        if external_target_mask is not None:
            result &= torch.as_tensor(external_target_mask, dtype=torch.bool, device=ref.device)
        return result
    result = np.asarray(topology_mask, dtype=bool) & np.asarray(geometry_mask, dtype=bool) & np.asarray(applied_mask, dtype=bool)
    if external_target_mask is not None:
        result &= np.asarray(external_target_mask, dtype=bool)
    return result


def build_torsion_v2_corruption_numpy(
    target_xyz: np.ndarray,
    topology: TorsionTopology,
    corruption_delta_rad: Sequence[float],
    *,
    centroid_policy: str = "preserve_heavy_centroid",
    external_target_mask: Sequence[bool] | None = None,
) -> TorsionV2CorruptionResult:
    geom = validate_conformer_geometry(target_xyz, topology)
    corrupted, report = apply_torsion_v2_numpy(
        target_xyz, topology, corruption_delta_rad, centroid_policy=centroid_policy, strict=False
    )
    top = np.asarray(topology.action_valid_mask, dtype=bool)
    geo = np.asarray(geom.geometry_valid_mask, dtype=bool)
    app = np.asarray(report.action_applied_mask, dtype=bool)
    ext = None if external_target_mask is None else np.asarray(external_target_mask, dtype=bool)
    mask = combine_torsion_v2_loss_mask(top, geo, app, ext)
    delta = np.asarray(corruption_delta_rad, dtype=np.float64).reshape(-1)
    target = -delta
    target = np.where(mask, target, 0.0)
    counters = {
        "action_count": len(top),
        "loss_valid_count": int(mask.sum()),
        "loss_invalid_count": int((~mask).sum()),
        "requested_nonzero_count": report.requested_nonzero_count,
        "applied_nonzero_count": report.applied_nonzero_count,
        "requested_but_noop_count": report.silent_noop_count,
    }
    return TorsionV2CorruptionResult(corrupted, target, top, geo, app, mask, counters)


def build_torsion_v2_corruption_torch(
    target_xyz: torch.Tensor,
    topology: TorsionTopology,
    corruption_delta_rad: torch.Tensor,
    *,
    centroid_policy: str = "preserve_heavy_centroid",
    external_target_mask: torch.Tensor | None = None,
) -> TorsionV2CorruptionResult:
    geom = validate_conformer_geometry(target_xyz.detach().cpu().numpy(), topology)
    corrupted, report = apply_torsion_v2_torch(
        target_xyz, topology, corruption_delta_rad, centroid_policy=centroid_policy, strict=False
    )
    top = torch.as_tensor(topology.action_valid_mask, dtype=torch.bool, device=target_xyz.device)
    geo = torch.as_tensor(geom.geometry_valid_mask, dtype=torch.bool, device=target_xyz.device)
    app = torch.as_tensor(report.action_applied_mask, dtype=torch.bool, device=target_xyz.device)
    mask = combine_torsion_v2_loss_mask(top, geo, app, external_target_mask)
    target = -corruption_delta_rad.reshape(-1)
    target = torch.where(mask, target, torch.zeros_like(target))
    counters = {
        "action_count": int(top.numel()),
        "loss_valid_count": int(mask.sum().item()),
        "loss_invalid_count": int((~mask).sum().item()),
        "requested_nonzero_count": report.requested_nonzero_count,
        "applied_nonzero_count": report.applied_nonzero_count,
        "requested_but_noop_count": report.silent_noop_count,
    }
    return TorsionV2CorruptionResult(corrupted, target, top, geo, app, mask, counters)

