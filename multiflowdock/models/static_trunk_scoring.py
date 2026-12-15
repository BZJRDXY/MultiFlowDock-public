from __future__ import annotations

"""Parameter-free score transforms shared by Static forward and training."""

import torch


def gaussian_distance_proximity_kernel(
    bin_centers: torch.Tensor,
    *,
    sigma: float,
) -> torch.Tensor:
    """Return the frozen Gaussian kernel used by Static routing/selection."""

    sigma = float(sigma)
    if not sigma > 0.0:
        raise ValueError("Static distance-proximity sigma must be positive.")
    centers = bin_centers.to(torch.float32).view(-1)
    if centers.numel() == 0 or not bool(torch.isfinite(centers).all()):
        raise ValueError("Static distance-proximity bin centers must be finite and non-empty.")
    return torch.exp(-0.5 * (centers / sigma).square())


def pair_proximity_from_distogram(
    logits: torch.Tensor,
    *,
    kernel: torch.Tensor,
) -> torch.Tensor:
    """Map distogram logits to the exact probability used by Sparse selection."""

    if logits.numel() == 0:
        return logits.new_zeros(logits.shape[:-1], dtype=torch.float32)
    if logits.ndim < 1:
        raise ValueError("Static distogram logits require a bin dimension.")
    kernel = kernel.to(device=logits.device, dtype=torch.float32).view(-1)
    if int(logits.shape[-1]) != int(kernel.numel()):
        raise ValueError(
            "Static distogram/kernel bin mismatch: "
            f"logits={int(logits.shape[-1])} kernel={int(kernel.numel())}."
        )
    probability = torch.softmax(logits.to(torch.float32), dim=-1)
    return (
        probability
        * kernel.view(*([1] * (probability.ndim - 1)), -1)
    ).sum(dim=-1).clamp(1e-6, 1.0 - 1e-6)


def selector_score_for_topk(
    proximity: torch.Tensor,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return the exact logit score/dtype consumed by Sparse ``topk``."""

    return torch.logit(proximity.clamp(1e-6, 1.0 - 1e-6)).to(dtype=dtype)
