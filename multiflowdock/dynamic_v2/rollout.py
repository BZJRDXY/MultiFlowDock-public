from __future__ import annotations

from typing import Callable, Mapping

import torch

from .contracts import DynamicV2State, StaticDynamicContext
from .state import build_inference_state, integrate_state


@torch.no_grad()
def rollout_dynamic_v2_from_state(
    model,
    batch: Mapping[str, object],
    pocket_res_mask: torch.Tensor,
    initial_state: DynamicV2State,
    *,
    steps: int = 16,
    static_context: StaticDynamicContext | None = None,
    local_context_res_mask: torch.Tensor | None = None,
    role_res_mask: torch.Tensor | None = None,
    autocast_bf16: bool = False,
    step_callback: Callable[[int, DynamicV2State], None] | None = None,
) -> DynamicV2State:
    """Run the canonical Lie-Euler integrator from an already-built q0.

    This thin entry exists for raw/PT parity and controlled replay. It does not
    define a second integrator, alter local selection, or change any checkpoint
    input. To keep old inference semantics exact, the supplied state must be q0
    (all sample times equal zero); each step remains dt=1/steps.
    """

    if steps <= 0:
        raise ValueError("DYNAMIC_V2_ROLLOUT_STEPS_MUST_BE_POSITIVE")
    if initial_state.t.ndim != 1 or not bool(torch.isfinite(initial_state.t).all()):
        raise ValueError("DYNAMIC_V2_INITIAL_STATE_TIME_INVALID")
    if not bool(torch.equal(initial_state.t, torch.zeros_like(initial_state.t))):
        raise ValueError("DYNAMIC_V2_FROM_STATE_REQUIRES_T0")
    state = initial_state
    if step_callback is not None:
        step_callback(0, state)
    dt = 1.0 / float(steps)
    was_training = model.training
    model.eval()
    try:
        for step_index in range(steps):
            with torch.autocast(
                device_type=state.lig_atom_pos.device.type,
                dtype=torch.bfloat16,
                enabled=autocast_bf16,
            ):
                if local_context_res_mask is None and role_res_mask is None:
                    velocity = model(
                        batch, state, pocket_res_mask, static_context=static_context,
                    )
                else:
                    velocity = model(
                        batch, state, pocket_res_mask, static_context=static_context,
                        local_context_res_mask=local_context_res_mask,
                        role_res_mask=role_res_mask,
                    )
            state = integrate_state(batch, state, velocity, dt)
            if step_callback is not None:
                step_callback(step_index + 1, state)
    finally:
        model.train(was_training)
    return state


@torch.no_grad()
def rollout_dynamic_v2(
    model,
    batch: Mapping[str, object],
    pocket_res_mask: torch.Tensor,
    *,
    steps: int = 16,
    static_context: StaticDynamicContext | None = None,
    local_context_res_mask: torch.Tensor | None = None,
    role_res_mask: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    initial_center: torch.Tensor | None = None,
    autocast_bf16: bool = False,
    step_callback: Callable[[int, DynamicV2State], None] | None = None,
) -> DynamicV2State:
    """Lie-Euler inference from the fixed seed/apo state; no pocket search."""

    if steps <= 0:
        raise ValueError("DYNAMIC_V2_ROLLOUT_STEPS_MUST_BE_POSITIVE")
    state = build_inference_state(
        batch,
        pocket_res_mask,
        generator=generator,
        initial_center=initial_center,
    )
    return rollout_dynamic_v2_from_state(
        model,
        batch,
        pocket_res_mask,
        state,
        steps=steps,
        static_context=static_context,
        local_context_res_mask=local_context_res_mask,
        role_res_mask=role_res_mask,
        autocast_bf16=autocast_bf16,
        step_callback=step_callback,
    )
