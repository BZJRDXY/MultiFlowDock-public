#!/usr/bin/env python3
from __future__ import annotations

"""Summarize the fixed64 Workspace8 A/B diagnostic without training."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch


_STATIC_FEATURE_DROPOUT_KEYS = (
    "static_ligand_geometry_dropout",
    "static_trunk_global_recycle_feedback_dropout",
    "static_global_pair_mixer_dropout",
)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", required=True)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metric(summary: dict[str, Any], key: str) -> Any:
    return summary.get("all64_variants", {}).get("threshold_v1|cap=1024", {}).get(key)


def _latest_trunk_checkpoint(root: Path) -> Path:
    preferred = root / "trunk__trunk-only__ckpt_latest.pt"
    if preferred.is_file():
        return preferred
    candidates = sorted(
        root.glob("trunk__trunk-only__ckpt_epoch*.pt"),
        key=lambda path: path.stat().st_mtime_ns,
    )
    if not candidates:
        raise FileNotFoundError(f"TRUNK_ONLY_CHECKPOINT_MISSING:{root}")
    return candidates[-1]


def _effective_static_feature_dropouts(
    arm_root: Path,
    checkpoint_cfg: dict[str, Any],
) -> tuple[dict[str, float], dict[str, str]]:
    """Resolve effective dropout values for current and legacy checkpoints."""

    args_path = arm_root / "args.json"
    if not args_path.is_file():
        raise FileNotFoundError(f"FIXED64_RUNTIME_ARGS_MISSING:{args_path}")
    runtime_args = json.loads(args_path.read_text(encoding="utf-8"))

    values: dict[str, float] = {}
    sources: dict[str, str] = {}
    for key in _STATIC_FEATURE_DROPOUT_KEYS:
        if key not in runtime_args:
            raise RuntimeError(f"FIXED64_RUNTIME_DROPOUT_MISSING:{key}:{args_path}")
        args_value = float(runtime_args[key])
        if key in checkpoint_cfg:
            checkpoint_value = float(checkpoint_cfg[key])
            if abs(checkpoint_value - args_value) > 1e-12:
                raise RuntimeError(
                    f"FIXED64_DROPOUT_METADATA_MISMATCH:{key}:"
                    f"checkpoint={checkpoint_value}:args={args_value}"
                )
            sources[key] = "checkpoint_cfg+args_json"
        else:
            sources[key] = "args_json_legacy_checkpoint_fallback"
        values[key] = args_value
    return values, sources


def _arm(
    root: Path,
    name: str,
    *,
    source_state: dict[str, torch.Tensor],
    expected_steps: int,
    expected_rank_weight: float,
) -> dict[str, Any]:
    summary_path = root / name / "fixed64_post_replay" / "routing_replay_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(summary_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    variant = summary.get("all64_variants", {}).get("threshold_v1|cap=1024", {})
    status_counts = summary.get("status_counts", {})
    checkpoint_path = _latest_trunk_checkpoint(root / name)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("component") != "static_trunk" or checkpoint.get("checkpoint_scope") != "trunk-only":
        raise RuntimeError(f"FIXED64_ARM_NOT_TRUNK_ONLY:{name}:{checkpoint_path}")
    arm_state = checkpoint.get("model", {})
    if set(arm_state) != set(source_state):
        raise RuntimeError(
            f"FIXED64_TRUNK_KEYSET_CHANGED:{name}:"
            f"missing={sorted(set(source_state) - set(arm_state))[:10]}:"
            f"unexpected={sorted(set(arm_state) - set(source_state))[:10]}"
        )
    changed = sorted(
        key for key in source_state if not torch.equal(source_state[key], arm_state[key])
    )
    changed_outside_head = [
        key for key in changed
        if not key.startswith("static_trunk.workspace8_pair_head.")
    ]
    if changed_outside_head:
        raise RuntimeError(
            f"FIXED64_NON_HEAD_TENSOR_CHANGED:{name}:{changed_outside_head[:20]}"
        )
    if not changed:
        raise RuntimeError(f"FIXED64_WORKSPACE8_HEAD_DID_NOT_UPDATE:{name}")
    cfg = checkpoint.get("cfg", {}) if isinstance(checkpoint.get("cfg"), dict) else {}
    optimizer_step = int(checkpoint.get("optimizer_step", -1))
    actual_rank_weight = float(cfg.get("w_static_workspace8_rank", -1.0))
    deterministic_dropout, deterministic_dropout_sources = (
        _effective_static_feature_dropouts(root / name, cfg)
    )
    if any(abs(value) > 1e-12 for value in deterministic_dropout.values()):
        raise RuntimeError(
            f"FIXED64_STATIC_FEATURE_DROPOUT_NOT_DISABLED:{name}:{deterministic_dropout}"
        )
    if optimizer_step != int(expected_steps):
        raise RuntimeError(
            f"FIXED64_OPTIMIZER_BUDGET_MISMATCH:{name}:"
            f"expected={expected_steps}:actual={optimizer_step}"
        )
    if abs(actual_rank_weight - float(expected_rank_weight)) > 1e-12:
        raise RuntimeError(
            f"FIXED64_RANK_WEIGHT_MISMATCH:{name}:"
            f"expected={expected_rank_weight}:actual={actual_rank_weight}"
        )
    strict_pass = bool(
        int(status_counts.get("OK", 0)) == 64
        and float(variant.get("sparse_given_broad_pair_recall") or 0.0) >= 0.95
        and float(variant.get("sparse_given_broad_residue_recall") or 0.0) >= 0.98
        and float(variant.get("pair_ge8_pollution") or 1.0) <= 0.10
        and float(variant.get("pair_ge10_pollution") or 1.0) <= 0.05
    )
    return {
        "summary_path": str(summary_path),
        "summary_sha256": _sha256(summary_path),
        "status_counts": status_counts,
        "threshold_v1_cap1024": variant,
        "threshold_free_ranking": summary.get("score_ranking_diagnostics", {}),
        "strict_overfit_pass": strict_pass,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "checkpoint_scope": checkpoint.get("checkpoint_scope"),
        "optimizer_step": optimizer_step,
        "rank_weight": actual_rank_weight,
        "static_feature_dropouts": deterministic_dropout,
        "static_feature_dropout_sources": deterministic_dropout_sources,
        "changed_tensor_count": len(changed),
        "changed_tensors": changed,
        "only_workspace8_head_changed": not changed_outside_head,
        "denoiser_tensor_count": sum(
            1 for key in arm_state if not str(key).startswith("static_trunk.")
        ),
    }


def main() -> int:
    args = _args()
    root = Path(args.experiment_root).expanduser().resolve()
    contract_path = root / "experiment_contract.json"
    baseline_path = root / "source_baseline_and_oracle.json"
    if not contract_path.is_file() or not baseline_path.is_file():
        raise FileNotFoundError("FIXED64_EXPERIMENT_CONTRACT_OR_BASELINE_MISSING")
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    source_path = Path(contract["source_trunk_checkpoint"])
    source_sha256 = str(contract["source_trunk_checkpoint_sha256"])
    if _sha256(source_path) != source_sha256:
        raise RuntimeError("FIXED64_SOURCE_TRUNK_SHA256_CHANGED")
    source_checkpoint = torch.load(source_path, map_location="cpu", weights_only=False)
    source_state = source_checkpoint.get("model", {})
    expected_steps = int(contract["fairness"]["same_optimizer_budget"])
    arms = {
        "A_bce": _arm(
            root,
            "A_bce",
            source_state=source_state,
            expected_steps=expected_steps,
            expected_rank_weight=0.0,
        ),
        "B_bce_rank": _arm(
            root,
            "B_bce_rank",
            source_state=source_state,
            expected_steps=expected_steps,
            expected_rank_weight=float(contract["arms"]["B_bce_rank"]["rank_weight"]),
        ),
    }
    a_pass = bool(arms["A_bce"]["strict_overfit_pass"])
    b_pass = bool(arms["B_bce_rank"]["strict_overfit_pass"])
    if a_pass:
        disposition = "A_BCE_SUFFICIENT_KEEP_SMALL_HEAD_AND_SIMPLE_LOSS"
    elif b_pass:
        disposition = "B_RANKING_NEEDED_KEEP_SMALL_HEAD_ADD_RANKING"
    else:
        disposition = "A_AND_B_FAILED_PROCEED_TO_LARGER_HEAD_C_OR_PFZ_DIAGNOSTIC"
    report = {
        "contract": "static-v6c-workspace8-fixed64-ab-audit-v2",
        "status": "PASS",
        "experiment_root": str(root),
        "experiment_contract_sha256": _sha256(contract_path),
        "baseline_sha256": _sha256(baseline_path),
        "strict_overfit_gate": {
            "OK_complexes": 64,
            "sparse_given_broad_pair_recall_min": 0.95,
            "sparse_given_broad_residue_recall_min": 0.98,
            "pair_ge8_pollution_max": 0.10,
            "pair_ge10_pollution_max": 0.05,
            "note": "This is a deliberately strict memorization diagnostic, not a production promotion threshold.",
        },
        "arms": arms,
        "disposition": disposition,
        "denoiser_touched": any(
            int(arm["denoiser_tensor_count"]) != 0 for arm in arms.values()
        ),
        "larger_head_C_authorized": not a_pass and not b_pass,
    }
    output = root / "fixed64_ab_audit.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    print(f"[FIXED64_AB_AUDIT] {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
