#!/usr/bin/env python
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from multiflowdock.train.checkpoint_components import (  # noqa: E402
    validate_component_checkpoint_root_layout,
    write_component_checkpoint_bundle,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Split one complete CoFlowDock checkpoint into disjoint Static-Trunk "
            "and denoiser weights-only component checkpoints."
        )
    )
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--stem",
        default="",
        help="Optional output stem. Defaults to the source checkpoint stem.",
    )
    parser.add_argument(
        "--run-name",
        default="",
        help="Direct-child run name below trunk/ and denoiser/; defaults to source parent name.",
    )
    parser.add_argument(
        "--expected-source-sha256",
        default="",
        help="Optional fail-closed source SHA256.",
    )
    parser.add_argument(
        "--refuse-existing",
        type=int,
        choices=(0, 1),
        default=1,
        help="Refuse to overwrite any expected component output (default: 1).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    checkpoint = args.checkpoint.expanduser().resolve()
    output_dir = validate_component_checkpoint_root_layout(args.output_dir)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"source checkpoint not found: {checkpoint}")
    stem = str(args.stem or checkpoint.stem)
    run_name = str(args.run_name or checkpoint.parent.name)
    if not stem or stem in {".", ".."} or Path(stem).name != stem:
        raise ValueError(f"INVALID_COMPONENT_CHECKPOINT_STEM:{stem!r}")
    if not run_name or run_name in {".", ".."} or Path(run_name).name != run_name:
        raise ValueError(f"INVALID_COMPONENT_CHECKPOINT_RUN_NAME:{run_name!r}")
    expected_outputs = (
        output_dir / "trunk" / run_name / f"trunk__legacy-split__{stem}.pt",
        output_dir / "trunk" / run_name / f"trunk__legacy-split__{stem}.manifest.json",
        output_dir / "denoiser" / run_name / f"denoiser__legacy-split__{stem}.pt",
        output_dir / "denoiser" / run_name / f"denoiser__legacy-split__{stem}.manifest.json",
    )
    if bool(args.refuse_existing):
        existing = [str(path) for path in expected_outputs if path.exists()]
        if existing:
            raise FileExistsError("COMPONENT_OUTPUT_ALREADY_EXISTS:" + ",".join(existing))

    from multiflowdock.train.checkpoint_components import sha256_file

    source_sha256 = sha256_file(checkpoint)
    expected_sha256 = str(args.expected_source_sha256 or "").strip().lower()
    if expected_sha256 and source_sha256.lower() != expected_sha256:
        raise RuntimeError(
            "SOURCE_CHECKPOINT_SHA256_MISMATCH:"
            f"expected={expected_sha256}:observed={source_sha256}"
        )

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), dict):
        raise ValueError("SOURCE_CHECKPOINT_HAS_NO_MODEL_STATE_DICT")
    # The split products are weights-only. Release large optimizer/EMA/RNG
    # payloads after the trusted source has been decoded to keep peak resident
    # memory bounded during component reload verification.
    for key in (
        "opt",
        "scaler",
        "model_ema",
        "torch_rng_state",
        "cuda_rng_state_all",
        "numpy_rng_state",
        "python_rng_state",
    ):
        payload.pop(key, None)
    gc.collect()

    try:
        manifest = write_component_checkpoint_bundle(
            payload,
            source_checkpoint_path=checkpoint,
            output_dir=output_dir,
            stem=stem,
            run_name=run_name,
            checkpoint_scope="legacy-split",
        )
    except BaseException:
        # With refuse-existing=1 all expected paths belong to this failed
        # invocation, so remove only those exact partial products. Never touch
        # the source or any unrelated run/component path.
        if bool(args.refuse_existing):
            for path in expected_outputs:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            for path in (
                output_dir / "trunk" / run_name,
                output_dir / "denoiser" / run_name,
            ):
                try:
                    path.rmdir()
                except OSError:
                    pass
        raise
    print(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False))
    print(f"[STATIC_TRUNK] {manifest['components']['static_trunk']['path']}")
    print(f"[DENOISER] {manifest['components']['denoiser']['path']}")
    print(f"[TRUNK_MANIFEST] {manifest['manifest_paths']['static_trunk']}")
    print(f"[DENOISER_MANIFEST] {manifest['manifest_paths']['denoiser']}")
    print(
        "[RELOAD_VERIFY_PASS] "
        f"tensors={manifest['reload_verification']['tensor_count']} "
        "bitwise_equal=1 union_equals_source=1"
    )
    print("[CHECKPOINT_COMPONENT_SPLIT_PASS]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
