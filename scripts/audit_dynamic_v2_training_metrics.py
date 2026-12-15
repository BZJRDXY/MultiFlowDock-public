from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
from typing import Any, Iterable


SIX_DOF = (
    "lig_translation",
    "lig_rotation",
    "lig_torsion",
    "prot_frame_translation",
    "prot_frame_rotation",
    "prot_chi",
)


def _finite_number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _numbers(rows: Iterable[dict[str, Any]], key: str) -> list[float]:
    values = (_finite_number(row.get(key)) for row in rows)
    return [value for value in values if value is not None]


def _summary(values: Iterable[float]) -> dict[str, float | int | None]:
    usable = [float(value) for value in values if math.isfinite(float(value))]
    if not usable:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "n": len(usable),
        "mean": statistics.fmean(usable),
        "median": statistics.median(usable),
        "min": min(usable),
        "max": max(usable),
    }


def _window_change(rows: list[dict[str, Any]], key: str, window: int) -> dict[str, Any]:
    first = _numbers(rows[:window], key)
    last = _numbers(rows[-window:], key)
    first_mean = statistics.fmean(first) if first else None
    last_mean = statistics.fmean(last) if last else None
    return {
        "first_window_mean": first_mean,
        "last_window_mean": last_mean,
        "last_over_first": (
            last_mean / first_mean if first_mean is not None and first_mean != 0 and last_mean is not None
            else None
        ),
    }


def _nested_window(
    rows: list[dict[str, Any]], path: tuple[str, ...], window: int,
) -> dict[str, Any]:
    def get(row: dict[str, Any]) -> float | None:
        value: Any = row
        for key in path:
            if not isinstance(value, dict):
                return None
            value = value.get(key)
        return _finite_number(value)

    first = [value for row in rows[:window] if (value := get(row)) is not None]
    last = [value for row in rows[-window:] if (value := get(row)) is not None]
    return {
        "first_window_mean": statistics.fmean(first) if first else None,
        "last_window_mean": statistics.fmean(last) if last else None,
    }


def _load_rows(path: Path) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    invalid = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                invalid += 1
                continue
            if isinstance(row, dict) and isinstance(row.get("step"), int):
                rows.append(row)
            else:
                invalid += 1
    return rows, invalid


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only health summary for Dynamic V2 structured training metrics."
    )
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-final-step", type=int, default=0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--window", type=int, default=20, help="Logged rows per edge window.")
    args = parser.parse_args()
    if args.expected_final_step < 0 or args.grad_clip <= 0 or args.window <= 0:
        raise ValueError("DYNAMIC_V2_METRICS_AUDIT_ARGUMENT_INVALID")

    metrics_path = Path(args.metrics).resolve()
    output_path = Path(args.output).resolve()
    if not metrics_path.is_file():
        raise FileNotFoundError(metrics_path)
    rows, invalid_line_n = _load_rows(metrics_path)
    if not rows:
        raise RuntimeError("DYNAMIC_V2_METRICS_AUDIT_NO_ROWS")
    rows.sort(key=lambda row: row["step"])
    steps = [int(row["step"]) for row in rows]
    duplicates = len(steps) - len(set(steps))
    nonfinite_paths: list[str] = []

    def check_finite(value: Any, path: str) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                check_finite(item, f"{path}.{key}")
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                check_finite(item, f"{path}[{index}]")
        elif isinstance(value, float) and not math.isfinite(value):
            nonfinite_paths.append(path)

    for index, row in enumerate(rows):
        check_finite(row, f"row[{index}]")

    head_names = sorted({
        name for row in rows for field in ("head_grad_norm", "head_update_norm")
        for name in (row.get(field) or {})
    })
    head_health = {}
    for name in head_names:
        gradients = [
            value for row in rows
            if (value := _finite_number((row.get("head_grad_norm") or {}).get(name))) is not None
        ]
        updates = [
            value for row in rows
            if (value := _finite_number((row.get("head_update_norm") or {}).get(name))) is not None
        ]
        head_health[name] = {
            "gradient": _summary(gradients),
            "update": _summary(updates),
            "nonzero_gradient_fraction": (
                sum(value > 0 for value in gradients) / len(gradients) if gradients else None
            ),
            "nonzero_update_fraction": (
                sum(value > 0 for value in updates) / len(updates) if updates else None
            ),
        }

    velocity = {}
    for term in SIX_DOF:
        velocity[term] = {
            "prediction_rms": _nested_window(
                rows, ("velocity_amplitude_alignment", term, "prediction_rms"), args.window
            ),
            "target_rms": _nested_window(
                rows, ("velocity_amplitude_alignment", term, "target_rms"), args.window
            ),
            "cosine": _nested_window(
                rows, ("velocity_amplitude_alignment", term, "cosine"), args.window
            ),
            "scalar_sign_agreement": _nested_window(
                rows, ("velocity_amplitude_alignment", term, "scalar_sign_agreement"), args.window
            ),
        }

    losses = {
        key: {
            "distribution": _summary(_numbers(rows, key)),
            "trend": _window_change(rows, key, args.window),
        }
        for key in ("loss", *SIX_DOF)
    }
    grad_norms = _numbers(rows, "grad_norm")
    clip_fraction = sum(value > args.grad_clip for value in grad_norms) / len(grad_norms) if grad_norms else None
    final_buckets = rows[-1].get("time_bucket_counts_rank0_cumulative") or {}
    bucket_total = sum(int(value) for value in final_buckets.values()) if final_buckets else 0

    warnings = []
    missing = []
    for key in ("loss", *SIX_DOF, "grad_norm"):
        if len(_numbers(rows, key)) != len(rows):
            missing.append(key)
    for term in SIX_DOF:
        name = term + "_head"
        health = head_health.get(name)
        if not health or not health["gradient"]["n"] or not health["update"]["n"]:
            missing.append(name)
    if missing:
        warnings.append("insufficient_metric_evidence:" + ",".join(missing))
    if invalid_line_n:
        warnings.append("invalid_or_non_step_metric_rows")
    if duplicates:
        warnings.append("duplicate_logged_steps")
    if nonfinite_paths:
        warnings.append("nonfinite_metric_values")
    if args.expected_final_step and steps[-1] != args.expected_final_step:
        warnings.append("expected_final_step_not_reached")
    for name, health in head_health.items():
        if health["nonzero_gradient_fraction"] == 0 or health["nonzero_update_fraction"] == 0:
            warnings.append(f"inactive_head:{name}")

    report = {
        "status": "HEALTHY_EXECUTION" if not warnings else "REVIEW_REQUIRED",
        "interpretation": (
            "Execution and optimization audit only. Loss trends and nonzero updates do not "
            "establish learned closed-loop refinement."
        ),
        "observation_scope": (
            "Loss/amplitude/time-bucket metrics are rank0-local; parameter gradients and updates "
            "follow DDP synchronization. Do not attribute global norm spikes to rank0 samples "
            "or compare raw gradient norms across differently sized heads as learning strength."
        ),
        "metrics": str(metrics_path),
        "row_n": len(rows),
        "invalid_line_n": invalid_line_n,
        "first_logged_step": steps[0],
        "last_logged_step": steps[-1],
        "expected_final_step": args.expected_final_step or None,
        "duplicate_logged_step_n": duplicates,
        "nonfinite_path_examples": nonfinite_paths[:20],
        "warnings": warnings,
        "losses": losses,
        "gradient": {
            "preclip_norm": _summary(grad_norms),
            "configured_clip": args.grad_clip,
            "preclip_above_clip_fraction": clip_fraction,
        },
        "head_health": head_health,
        "velocity_diagnostics": velocity,
        "runtime": {
            "step_elapsed_sec": _summary(_numbers(rows, "step_elapsed_sec")),
            "cuda_peak_allocated_bytes": _summary(_numbers(rows, "cuda_peak_allocated_bytes")),
            "node_n": _summary(_numbers(rows, "node_n")),
            "edge_n": _summary(_numbers(rows, "edge_n")),
        },
        "time_bucket_counts_rank0_cumulative": final_buckets,
        "time_bucket_fraction_rank0": {
            key: int(value) / bucket_total for key, value in final_buckets.items()
        } if bucket_total else {},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": report["status"],
        "rows": len(rows),
        "last_step": steps[-1],
        "warnings": warnings,
        "output": str(output_path),
    }, sort_keys=True))
    return 0 if not nonfinite_paths and not duplicates else 2


if __name__ == "__main__":
    raise SystemExit(main())
