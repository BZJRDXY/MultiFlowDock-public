#!/usr/bin/env python
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from multiflowdock.geometry.torsion_geometry import wrap_to_pi
from multiflowdock.train.trainer_se3torsion_fm import _torsion_v3_aux_losses


def main() -> None:
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    phi = torch.tensor([0.4, -1.1], dtype=torch.float32)
    target = torch.tensor([1.2, -0.8], dtype=torch.float32)
    pred = target.clone().requires_grad_(True)
    time_t = torch.tensor([0.99], dtype=torch.float32)
    torsion_batch = torch.zeros((2,), dtype=torch.long)
    s_min = 0.05
    remaining = torch.full_like(target, s_min)
    endpoint = wrap_to_pi(phi + remaining * target).detach().clone().requires_grad_(True)
    endpoint_velocity = target.detach().clone().requires_grad_(True)
    aux = {
        "torsion_phi_current": phi,
        "torsion_endpoint_phase": endpoint,
        "torsion_endpoint_velocity": endpoint_velocity,
        "torsion_quad_valid": torch.ones((2,), dtype=torch.bool),
        "torsion_direct_residual": torch.tensor([-0.3, 0.5]),
        "torsion_fragment_moving_count": torch.tensor([3.0, 2.0]),
        "torsion_fragment_fixed_count": torch.tensor([4.0, 5.0]),
    }
    loss_phase, loss_phase_velocity, loss_amp, loss_sign, stats = _torsion_v3_aux_losses(
        pred=pred,
        target=target,
        aux=aux,
        torsion_batch=torsion_batch,
        time_t=time_t,
        valid_mask=torch.ones((2,), dtype=torch.bool),
        min_abs_rad=0.01,
        s_min=s_min,
    )
    if float(loss_phase.item()) > 1e-7:
        raise AssertionError(f"late-time endpoint phase target is inconsistent: {float(loss_phase.item())}")
    if float(loss_phase_velocity.item()) > 1e-7:
        raise AssertionError(f"late-time endpoint velocity target is inconsistent: {float(loss_phase_velocity.item())}")
    if float(loss_amp.item()) > 1e-7:
        raise AssertionError(f"exact velocity prediction has nonzero log-amplitude loss: {float(loss_amp.item())}")
    if not bool(torch.isfinite(loss_sign)):
        raise AssertionError("sign loss is nonfinite")
    if abs(float(stats["direct_residual_abs"]) - 0.4) > 1e-6:
        raise AssertionError(f"direct residual diagnostic must be absolute mean, got {stats['direct_residual_abs']}")

    total = loss_phase + loss_phase_velocity + loss_amp + loss_sign
    total.backward()
    if pred.grad is None or not bool(torch.isfinite(pred.grad).all()):
        raise AssertionError("V3 auxiliary loss did not backpropagate finite gradients")

    print(
        "[TORSION_V3_LOSS_CONTRACT_OK] "
        f"phase={float(loss_phase.item()):.3e} phase_velocity={float(loss_phase_velocity.item()):.3e} "
        f"amp={float(loss_amp.item()):.3e} direct_abs={float(stats['direct_residual_abs']):.3f}"
    )


if __name__ == "__main__":
    main()

