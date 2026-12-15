#!/usr/bin/env python
from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from multiflowdock.geometry.torsion_torch import apply_torsions_inplace
from multiflowdock.models.torsion_stateflow_v3 import TorsionStateFlowV3


def _rotation_axis_angle(axis: tuple[float, float, float], angle: float, *, device: torch.device) -> torch.Tensor:
    k = torch.tensor(axis, device=device, dtype=torch.float32)
    k = k / k.norm().clamp_min(1e-8)
    kx, ky, kz = [float(x) for x in k.tolist()]
    c = math.cos(angle)
    s = math.sin(angle)
    one = 1.0 - c
    return torch.tensor(
        [
            [c + kx * kx * one, kx * ky * one - kz * s, kx * kz * one + ky * s],
            [ky * kx * one + kz * s, c + ky * ky * one, ky * kz * one - kx * s],
            [kz * kx * one - ky * s, kz * ky * one + kx * s, c + kz * kz * one],
        ],
        device=device,
        dtype=torch.float32,
    )


def _last_linear(module: torch.nn.Module) -> torch.nn.Linear:
    linears = [m for m in module.modules() if isinstance(m, torch.nn.Linear)]
    if not linears:
        raise AssertionError("expected at least one Linear module")
    return linears[-1]


def _expect_runtime_error(fn: Callable[[], object], contains: str) -> None:
    try:
        fn()
    except RuntimeError as exc:
        if contains not in str(exc):
            raise AssertionError(f"expected RuntimeError containing {contains!r}, got: {exc}") from exc
    else:
        raise AssertionError(f"expected RuntimeError containing {contains!r}")


def _circular_max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.atan2(torch.sin(a - b), torch.cos(a - b)).abs().max().item())


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    torch.manual_seed(7)
    hidden = 32
    pos_seed = torch.tensor(
        [
            [-2.0, 0.4, 0.3],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.6, 0.2],
            [2.0, 0.2, 1.0],
            [2.8, 1.0, 1.4],
        ],
        device=device,
    )
    bonds = torch.tensor([[1, 2], [2, 3]], device=device, dtype=torch.long)
    quads = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], device=device, dtype=torch.long)
    group_tid = torch.tensor([0, 0, 0, 1, 1], device=device, dtype=torch.long)
    group_index = torch.tensor([3, 4, 5, 4, 5], device=device, dtype=torch.long)
    torsion_batch = torch.zeros((2,), device=device, dtype=torch.long)
    atom_batch = torch.zeros((6,), device=device, dtype=torch.long)
    pos_current = pos_seed.clone()
    apply_torsions_inplace(
        pos_current,
        bonds,
        group_tid,
        group_index,
        torch.tensor([0.35, -0.20], device=device),
    )

    kwargs = dict(
        h_l=torch.randn((6, hidden), device=device),
        v_lig=torch.randn((6, 2, 3), device=device),
        atom_batch=atom_batch,
        rotatable_bonds=bonds,
        torsion_dihedral_quads=quads,
        torsion_group_tid=group_tid,
        torsion_group_index=group_index,
        torsion_batch=torsion_batch,
        h_pool=torch.randn((1, hidden), device=device),
        g_ctx=torch.randn((1, hidden), device=device),
        lig_atom_force=torch.randn((6, 3), device=device),
        static_torsion_prior=torch.zeros((2,), device=device),
        time_t=torch.tensor([0.4], device=device),
    )

    # 1) Checkpoint-compatible zero-last initialization contract.
    zero_model = TorsionStateFlowV3(
        atom_hidden=hidden,
        torsion_hidden=64,
        graph_blocks=2,
        message_hidden=96,
        strict_inputs=True,
    ).to(device).eval()
    zero_out = zero_model(pos_t=pos_current, pos_seed=pos_seed, **kwargs)
    if not bool(zero_out.quad_valid.all()):
        raise AssertionError("valid synthetic torsions failed the quad/fragment contract")
    if not bool((zero_out.fragment_moving_count > 0).all() and (zero_out.fragment_fixed_count > 0).all()):
        raise AssertionError("moving/fixed fragment membership is empty")
    if zero_out.pair_edge_count != 2:
        raise AssertionError(f"expected two directed coupling edges, got {zero_out.pair_edge_count}")
    if float(zero_out.theta_dot.abs().max().item()) > 1e-7:
        raise AssertionError("zero-last V3 initialization produced a nonzero torsion velocity")

    # 2) Current signed phase must respond to a real torsion perturbation.
    perturbed = pos_current.clone()
    apply_torsions_inplace(
        perturbed,
        bonds,
        group_tid,
        group_index,
        torch.tensor([0.12, 0.0], device=device),
    )
    zero_perturbed = zero_model(pos_t=perturbed, pos_seed=pos_seed, **kwargs)
    phase_response = torch.atan2(
        torch.sin(zero_perturbed.phi_current - zero_out.phi_current),
        torch.cos(zero_perturbed.phi_current - zero_out.phi_current),
    ).abs()
    if float(phase_response[0].item()) < 0.05:
        raise AssertionError("current signed phase is insensitive to a real torsion perturbation")

    # 3) A nonzero readout is required to expose hidden non-invariant features.
    # The former test only compared identically-zero outputs and therefore could
    # not detect componentwise vector/axis products.
    torch.manual_seed(19)
    live_model = TorsionStateFlowV3(
        atom_hidden=hidden,
        torsion_hidden=64,
        graph_blocks=2,
        message_hidden=96,
        strict_inputs=True,
    ).to(device).eval()
    with torch.no_grad():
        for head in (live_model.endpoint_head, live_model.direct_head):
            last = _last_linear(head)
            torch.nn.init.normal_(last.weight, std=0.05)
            if last.bias is not None:
                torch.nn.init.normal_(last.bias, std=0.02)

    live_out = live_model(pos_t=pos_current, pos_seed=pos_seed, **kwargs)
    if not bool(torch.isfinite(live_out.theta_dot).all()):
        raise AssertionError("nonzero V3 readout produced nonfinite output")
    live_perturbed = live_model(pos_t=perturbed, pos_seed=pos_seed, **kwargs)
    state_response = float((live_perturbed.theta_dot - live_out.theta_dot).abs().max().item())
    if state_response <= 1e-7:
        raise AssertionError("nonzero V3 readout is insensitive to the current torsion state")

    rigid_phase_err = 0.0
    rigid_endpoint_err = 0.0
    rigid_velocity_err = 0.0
    rigid_endpoint_velocity_err = 0.0
    rigid_direct_err = 0.0
    rigid_cases = [
        ((0.0, 0.0, 1.0), 0.73, (4.0, -2.0, 1.5)),
        ((1.0, 2.0, 3.0), -1.17, (-3.0, 0.5, 2.2)),
        ((-2.0, 1.0, 0.5), 2.01, (0.2, 5.0, -1.0)),
    ]
    for axis_spec, angle, translation_spec in rigid_cases:
        rotation = _rotation_axis_angle(axis_spec, angle, device=device)
        translation = torch.tensor(translation_spec, device=device)
        rigid_current = pos_current @ rotation.T + translation
        rigid_seed = pos_seed @ rotation.T + translation
        rigid_kwargs = dict(kwargs)
        rigid_kwargs["lig_atom_force"] = kwargs["lig_atom_force"] @ rotation.T
        rigid_kwargs["v_lig"] = kwargs["v_lig"] @ rotation.T
        rigid_out = live_model(pos_t=rigid_current, pos_seed=rigid_seed, **rigid_kwargs)

        rigid_phase_err = max(rigid_phase_err, _circular_max_abs(rigid_out.phi_current, live_out.phi_current))
        rigid_endpoint_err = max(rigid_endpoint_err, _circular_max_abs(rigid_out.endpoint_phase, live_out.endpoint_phase))
        rigid_velocity_err = max(rigid_velocity_err, float((rigid_out.theta_dot - live_out.theta_dot).abs().max().item()))
        rigid_endpoint_velocity_err = max(
            rigid_endpoint_velocity_err,
            float((rigid_out.endpoint_velocity - live_out.endpoint_velocity).abs().max().item()),
        )
        rigid_direct_err = max(rigid_direct_err, float((rigid_out.direct_residual - live_out.direct_residual).abs().max().item()))

    if rigid_phase_err > 2e-5:
        raise AssertionError(f"signed phase changed under rigid transform: {rigid_phase_err}")
    if rigid_endpoint_err > 2e-5:
        raise AssertionError(f"endpoint phase changed under rigid transform: {rigid_endpoint_err}")
    if rigid_velocity_err > 2e-5 or rigid_endpoint_velocity_err > 2e-5 or rigid_direct_err > 2e-5:
        raise AssertionError(
            "V3 nonzero outputs are not rigid-transform invariant: "
            f"theta={rigid_velocity_err:.3e} endpoint_v={rigid_endpoint_velocity_err:.3e} direct={rigid_direct_err:.3e}"
        )

    # 4) Gradients must reach the new state/coupling branch.
    live_model.train()
    grad_out = live_model(pos_t=pos_current, pos_seed=pos_seed, **kwargs)
    grad_loss = grad_out.theta_dot.square().mean() + 0.1 * grad_out.endpoint_velocity.square().mean()
    grad_loss.backward()
    grad_total = 0.0
    for parameter in live_model.state_encoder.parameters():
        if parameter.grad is not None:
            grad_total += float(parameter.grad.detach().abs().sum().item())
    if not math.isfinite(grad_total) or grad_total <= 0.0:
        raise AssertionError("V3 output loss did not backpropagate into the state encoder")

    # 5) Strict mode must fail fast instead of silently degrading to legacy input.
    _expect_runtime_error(
        lambda: zero_model(pos_t=pos_current, pos_seed=None, **kwargs),
        "requires lig_atom_pos_seed",
    )
    bad_group_kwargs = dict(kwargs)
    bad_group_kwargs["torsion_group_index"] = torch.tensor([3, 4, 99, 4, 5], device=device)
    _expect_runtime_error(
        lambda: zero_model(pos_t=pos_current, pos_seed=pos_seed, **bad_group_kwargs),
        "invalid torsion group membership",
    )
    bad_quad_kwargs = dict(kwargs)
    bad_quad_kwargs["torsion_dihedral_quads"] = quads[:, [3, 2, 1, 0]]
    _expect_runtime_error(
        lambda: zero_model(pos_t=pos_current, pos_seed=pos_seed, **bad_quad_kwargs),
        "strict bond/quad schema failure",
    )
    bad_force_kwargs = dict(kwargs)
    bad_force_kwargs["lig_atom_force"] = torch.zeros((5, 3), device=device)
    _expect_runtime_error(
        lambda: zero_model(pos_t=pos_current, pos_seed=pos_seed, **bad_force_kwargs),
        "requires lig_atom_force",
    )

    params = sum(parameter.numel() for parameter in live_model.parameters())
    print(
        "[TORSION_V3_CONTRACT_OK] "
        f"device={device.type} params={params / 1e6:.3f}M pair_edges={live_out.pair_edge_count} "
        f"phase_response={float(phase_response[0].item()):.6f} state_response={state_response:.3e} "
        f"rigid_phase_err={rigid_phase_err:.3e} rigid_endpoint_err={rigid_endpoint_err:.3e} "
        f"rigid_theta_err={rigid_velocity_err:.3e} grad_sum={grad_total:.3e}"
    )


if __name__ == "__main__":
    main()
