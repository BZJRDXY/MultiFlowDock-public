"""Pocket-conditioned Dynamic V2 joint Flow-Matching denoiser.

This package is intentionally separate from the historical Dynamic stack.  It
uses the PT V2 canonical index spaces and can run with or without a frozen
Static Trunk context.
"""

from .contracts import (
    DynamicV2Config,
    DynamicV2Output,
    DynamicV2State,
    DynamicV2Targets,
    StaticDynamicContext,
    pocket_mask_from_trunk_output,
    static_context_from_trunk_output,
)
from .state import (
    build_fm_training_state,
    build_inference_state,
    build_true_pocket_training_mask,
    decode_state_coordinates,
    integrate_state,
)

__all__ = [
    "DynamicV2Config",
    "DynamicV2Output",
    "DynamicV2State",
    "DynamicV2Targets",
    "StaticDynamicContext",
    "pocket_mask_from_trunk_output",
    "static_context_from_trunk_output",
    "build_fm_training_state",
    "build_inference_state",
    "build_true_pocket_training_mask",
    "decode_state_coordinates",
    "integrate_state",
]
