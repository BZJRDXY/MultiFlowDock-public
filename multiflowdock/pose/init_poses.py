from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch

from multiflowdock.geometry.so3_torch import axis_angle_to_matrix, random_axis_angle
from multiflowdock.geometry.torsion_torch import apply_torsions_inplace


@dataclass
class InitPoseConfig:
    # K seed conformers (if you already have them); otherwise use RDKit to build them.
    n_seed_conformers: int = 12
    n_init_poses: int = 32
    # location
    p_anchor: float = 0.8
    anchor_jitter: float = 2.0
    # torsion init (degrees)
    p_torsion_local: float = 0.8
    torsion_local_max_deg: float = 60.0
    # for global explore
    bbox_padding: float = 3.0


def _sample_bbox_points(bmin: torch.Tensor, bmax: torch.Tensor, n: int, device: torch.device) -> torch.Tensor:
    u = torch.rand((n, 3), device=device)
    return bmin[None] + (bmax - bmin)[None] * u


def sample_initial_poses(
    seed_conformers: List[np.ndarray],
    anchor_pos: np.ndarray,
    protein_bbox_min: np.ndarray,
    protein_bbox_max: np.ndarray,
    rotatable_bonds: Optional[np.ndarray] = None,
    torsion_groups: Optional[List[List[int]]] = None,
    cfg: Optional[InitPoseConfig] = None,
    device: str | torch.device = "cpu",
    seed: int = 0,
) -> List[np.ndarray]:
    """Sample N_init initial poses from a set of conformer seeds.

    This is used for inference/sampling (multi-start). For training, we use
    SE3TorsionFlowMatching.

    Args:
        seed_conformers: list of (A,3) arrays.
        anchor_pos: (K,3) array.
        protein_bbox_min/max: (3,) arrays.
        rotatable_bonds: (T,2) atom indices (0-based, matching conformer atoms).
        torsion_groups: list length T, each list atom indices to rotate.
    """
    if cfg is None:
        cfg = InitPoseConfig()
    device = torch.device(device)
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))

    anchors = torch.as_tensor(anchor_pos, dtype=torch.float32, device=device)
    bmin = torch.as_tensor(protein_bbox_min, dtype=torch.float32, device=device) - cfg.bbox_padding
    bmax = torch.as_tensor(protein_bbox_max, dtype=torch.float32, device=device) + cfg.bbox_padding

    has_torsion = rotatable_bonds is not None and torsion_groups is not None and len(torsion_groups) > 0
    if has_torsion:
        rb = torch.as_tensor(rotatable_bonds, dtype=torch.long, device=device)
        # build flat membership arrays
        gids = []
        tids = []
        for tid, group in enumerate(torsion_groups):
            for a in group:
                gids.append(int(a))
                tids.append(int(tid))
        torsion_group_index = torch.tensor(gids, dtype=torch.long, device=device)
        torsion_group_tid = torch.tensor(tids, dtype=torch.long, device=device)
    else:
        rb = torch.zeros((0, 2), dtype=torch.long, device=device)
        torsion_group_index = torch.zeros((0,), dtype=torch.long, device=device)
        torsion_group_tid = torch.zeros((0,), dtype=torch.long, device=device)

    out: List[np.ndarray] = []
    for _ in range(int(cfg.n_init_poses)):
        seed_idx = int(torch.randint(0, len(seed_conformers), (1,), generator=g).item())
        x = torch.as_tensor(seed_conformers[seed_idx], dtype=torch.float32, device=device).clone()

        # torsion init
        if has_torsion:
            T = int(rb.shape[0])
            local = torch.rand((T,), generator=g) < cfg.p_torsion_local
            local_delta = (torch.rand((T,), generator=g) * 2 - 1) * (cfg.torsion_local_max_deg * math.pi / 180.0)
            global_delta = (torch.rand((T,), generator=g) * 2 - 1) * math.pi
            delta = torch.where(local.to(x.device), local_delta.to(x.device), global_delta.to(x.device))
            apply_torsions_inplace(x, rb, torsion_group_tid, torsion_group_index, delta)

        # rotation
        aa = random_axis_angle(1, device="cpu", generator=g).to(x.device)[0]
        R = axis_angle_to_matrix(aa[None])[0]
        c = x.mean(dim=0, keepdim=True)
        x = (x - c) @ R.T + c

        # translation
        if anchors.numel() == 0:
            loc = _sample_bbox_points(bmin, bmax, 1, device=x.device)[0]
        else:
            if float(torch.rand((), generator=g).item()) < cfg.p_anchor:
                k = int(torch.randint(0, anchors.shape[0], (1,), generator=g).item())
                loc = anchors[k] + torch.randn((3,), generator=g, device="cpu") .to(x.device) * cfg.anchor_jitter
            else:
                loc = _sample_bbox_points(bmin, bmax, 1, device=x.device)[0]
        x = x + (loc - x.mean(dim=0))

        out.append(x.detach().cpu().numpy())

    return out
