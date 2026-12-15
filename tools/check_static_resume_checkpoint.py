#!/usr/bin/env python3
from __future__ import annotations

"""Inspect a checkpoint before a Static Trunk migration resume.

This is deliberately a structural preflight.  The subsequent one-step trainer
smoke test remains the authoritative shape-safe load check because it
materializes cache-dependent lazy input projections.
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch


def _state_dict(payload):
    if isinstance(payload, dict) and isinstance(payload.get("model"), dict):
        return payload["model"]
    if isinstance(payload, dict):
        return payload
    raise TypeError("checkpoint does not contain a model state dictionary")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--expect-static", type=int, default=0, choices=[0, 1])
    args = parser.parse_args()
    path = Path(args.checkpoint)
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # PyTorch < 2.6
        payload = torch.load(path, map_location="cpu")
    state = _state_dict(payload)
    counts = {
        "backbone": sum(1 for k in state if k.startswith("backbone.")),
        "strict_se3_decoder": sum(1 for k in state if k.startswith("strict_se3_decoder.")),
        "static_trunk": sum(1 for k in state if k.startswith("static_trunk.")),
        "static_fusion": sum(1 for k in state if k.startswith("static_fusion.")),
    }
    if counts["backbone"] <= 0 or counts["strict_se3_decoder"] <= 0:
        raise AssertionError(f"not a usable strict BRSE3 checkpoint: {counts}")
    static_present = counts["static_trunk"] + counts["static_fusion"]
    if bool(args.expect_static) != bool(static_present):
        raise AssertionError(
            f"static checkpoint expectation mismatch: expect_static={args.expect_static} counts={counts}"
        )
    has_global_distogram = any(
        key.startswith("static_trunk.global_lig_bin_proj.")
        or key.startswith("static_trunk.global_res_bin_proj.")
        for key in state
    )
    if static_present and has_global_distogram:
        mode = "same-architecture global-distogram continuation"
    elif static_present:
        mode = "legacy-static-to-global-distogram migration"
    else:
        mode = "strict-to-global-distogram migration"
    print(f"[STATIC_RESUME_PREFLIGHT_OK] mode={mode} tensors={counts}", flush=True)
    if not has_global_distogram:
        print(
            "[STATIC_RESUME_REQUIRED_FLAGS] --resume_shape_safe 1 "
            "--resume_load_optimizer 0 --resume_load_scaler 0 "
            "--resume_reset_optimizer_if_partial 1",
            flush=True,
        )
    print(
        "[STATIC_RESUME_DOWNSTREAM_PRESERVED] backbone.* strict_se3_decoder.* "
        "static_fusion.* and standalone scorer tensors retain their public shapes",
        flush=True,
    )


if __name__ == "__main__":
    main()
