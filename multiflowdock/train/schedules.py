from __future__ import annotations
import torch


def sigma_linear(t: torch.Tensor, sigma_min: float, sigma_max: float) -> torch.Tensor:
    """Linear noise schedule: sigma(t)=sigma_min + t*(sigma_max-sigma_min). t in [0,1]."""
    return sigma_min + t * (sigma_max - sigma_min)


def expand_per_atom(sigma: torch.Tensor, atom_batch: torch.Tensor) -> torch.Tensor:
    """sigma: [B] -> [A] by atom_batch."""
    return sigma[atom_batch]
