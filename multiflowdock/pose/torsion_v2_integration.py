"""Explicit opt-in ligand torsion V2 inference integration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from multiflowdock.chemistry.torsion_v2.schema import TorsionTopology
from multiflowdock.geometry.torsion_v2 import TorsionApplyReport, apply_torsion_v2_numpy, apply_torsion_v2_torch


@dataclass(frozen=True)
class TorsionV2IntegrationResult:
    xyz: object
    report: TorsionApplyReport
    dt: float
    requested_velocity_nonzero_count: int


def integrate_ligand_torsion_v2_numpy(
    xyz: np.ndarray,
    topology: TorsionTopology,
    theta_dot: Sequence[float],
    dt: float,
    *,
    centroid_policy: str = "preserve_heavy_centroid",
    strict: bool = True,
) -> TorsionV2IntegrationResult:
    velocity = np.asarray(theta_dot, dtype=np.float64).reshape(-1)
    angles = velocity * float(dt)
    updated, report = apply_torsion_v2_numpy(
        xyz, topology, angles, centroid_policy=centroid_policy, strict=strict
    )
    return TorsionV2IntegrationResult(updated, report, float(dt), int(np.count_nonzero(np.abs(velocity) > 1e-12)))


def integrate_ligand_torsion_v2_torch(
    xyz: torch.Tensor,
    topology: TorsionTopology,
    theta_dot: torch.Tensor,
    dt: float,
    *,
    centroid_policy: str = "preserve_heavy_centroid",
    strict: bool = True,
) -> TorsionV2IntegrationResult:
    velocity = theta_dot.reshape(-1)
    angles = velocity * float(dt)
    updated, report = apply_torsion_v2_torch(
        xyz, topology, angles, centroid_policy=centroid_policy, strict=strict
    )
    requested = int((torch.abs(velocity) > 1e-12).sum().item())
    return TorsionV2IntegrationResult(updated, report, float(dt), requested)

