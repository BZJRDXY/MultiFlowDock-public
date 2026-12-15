#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import torch


PROJECT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT / "scripts"
for path in (PROJECT, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import evaluate_static_gate12_u8_decision as gate12  # noqa: E402
from multiflowdock.data.collate import collate_packed  # noqa: E402
from multiflowdock.data.static_trunk_labels import build_static_endpoint_labels  # noqa: E402
from multiflowdock.data_v2.loader import PTV2GraphDataset  # noqa: E402
from multiflowdock.data_v2_candidate.identity import sha256_file  # noqa: E402
from multiflowdock.train.static_trunk_losses import (  # noqa: E402
    compute_static_trunk_losses,
)
from multiflowdock.train.trainer_se3torsion_fm import (  # noqa: E402
    _ddp_static_loss_terms,
)
from static_trunk_v5_audit_utils import (  # noqa: E402
    autocast_context,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only PT V2 manifest-5 -> frozen Static Trunk "
            "forward/loss/backward compatibility audit. No optimizer step occurs."
        )
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--pt-root", action="append", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit-per-root", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=4)
    parser.add_argument(
        "--loss-schedule-step",
        type=int,
        default=2000,
        help="Use a post-warmup loss schedule without changing checkpoint state.",
    )
    return parser.parse_args()


def _weighted_total(terms: dict[str, torch.Tensor], cfg: Any) -> torch.Tensor:
    weights = {
        "distance": float(getattr(cfg, "w_static_distance", 0.0)),
        "pocket_retrieval": float(
            getattr(cfg, "w_static_pocket_retrieval", 0.0)
        ),
        "pocket_local_rank": float(
            getattr(cfg, "w_static_pocket_local_rank", 0.0)
        ),
        "pocket_calibration": float(
            getattr(cfg, "w_static_pocket_calibration", 0.0)
        ),
        "pf_selector_rank": float(
            getattr(cfg, "w_static_pf_selector_rank", 0.0)
        ),
        "workspace8": float(getattr(cfg, "w_static_workspace8", 0.0)),
        "workspace8_rank": float(
            getattr(cfg, "w_static_workspace8_rank", 0.0)
        ),
    }
    active = [terms[name] * weight for name, weight in weights.items() if weight > 0]
    if not active:
        raise RuntimeError("FROZEN_TRUNK_NO_ACTIVE_STATIC_LOSS")
    total = active[0]
    for value in active[1:]:
        total = total + value
    return total


def _finite_output(output: Any) -> dict[str, int]:
    sizes = {}
    for key in ("s_lig", "s_res", "z_lr"):
        value = getattr(output, key)
        if not torch.is_tensor(value) or not bool(torch.isfinite(value).all()):
            raise RuntimeError(f"FROZEN_TRUNK_OUTPUT_NONFINITE_OR_MISSING:{key}")
        sizes[key] = int(value.numel())
    if sizes["s_lig"] <= 0 or sizes["s_res"] <= 0 or sizes["z_lr"] <= 0:
        raise RuntimeError(f"FROZEN_TRUNK_OUTPUT_EMPTY:{sizes}")
    for key in ("edge_lig_index", "edge_res_index", "edge_batch"):
        value = getattr(output, key)
        if not torch.is_tensor(value):
            raise RuntimeError(f"FROZEN_TRUNK_EDGE_MISSING:{key}")
    if not (
        int(output.edge_lig_index.numel())
        == int(output.edge_res_index.numel())
        == int(output.edge_batch.numel())
        == int(output.z_lr.shape[0])
    ):
        raise RuntimeError("FROZEN_TRUNK_ZLR_EDGE_ALIGNMENT_MISMATCH")
    sizes["sparse_edge_n"] = int(output.edge_lig_index.numel())
    return sizes


def main() -> int:
    args = _parse_args()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    roots = [Path(value).expanduser().resolve() for value in args.pt_root]
    output_path = Path(args.output).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    for root in roots:
        if not (root / "root_manifest.json").is_file():
            raise FileNotFoundError(root / "root_manifest.json")
    datasets = [PTV2GraphDataset(root, profile="generator_training") for root in roots]
    if not any(len(dataset) for dataset in datasets):
        raise RuntimeError("FROZEN_TRUNK_AUDIT_EMPTY_PT_ROOTS")
    first_item = next(dataset[0] for dataset in datasets if len(dataset))
    device = torch.device(args.device)
    checkpoint, model, cfg, _ = gate12.build_model_and_cfg(
        checkpoint_path, device, first_item
    )
    if str(checkpoint.get("component", "")) != "static_trunk":
        raise ValueError("FROZEN_TRUNK_COMPONENT_CHECKPOINT_REQUIRED")
    if str(checkpoint.get("checkpoint_scope", "")) not in {
        "trunk-only",
        "legacy-split",
    }:
        raise ValueError("FROZEN_TRUNK_COMPONENT_SCOPE_MISMATCH")
    model.train(False)
    rows = []
    total_expected = sum(
        min(len(dataset), int(args.limit_per_root))
        if int(args.limit_per_root) > 0
        else len(dataset)
        for dataset in datasets
    )
    done = 0
    for root, dataset in zip(roots, datasets):
        count = (
            min(len(dataset), int(args.limit_per_root))
            if int(args.limit_per_root) > 0
            else len(dataset)
        )
        for index in range(count):
            item = dataset[index]
            batch = collate_packed([item]).to(device)
            endpoint = build_static_endpoint_labels(batch, device=device)
            if endpoint is None or not endpoint.valid:
                reasons = {
                    "ligand": getattr(batch, "coflow_v05_lig_endpoint_reason", None),
                    "residue": getattr(batch, "coflow_holo_res_endpoint_reason", None),
                }
                raise RuntimeError(f"FROZEN_TRUNK_ENDPOINT_INVALID:{item.complex_id}:{reasons}")
            model.zero_grad(set_to_none=True)
            kwargs = gate12.static_kwargs(batch, device, cfg)
            canonical_seed = torch.as_tensor(
                item.graph["lig_atom_pos_seed"], device=device, dtype=torch.float32
            )
            if not bool(batch.static_lig_atom_seed_valid.all()) or not torch.equal(
                kwargs["lig_atom_pos_seed"], canonical_seed
            ):
                raise RuntimeError(f"FROZEN_TRUNK_CANONICAL_SEED_NOT_CONSUMED:{item.complex_id}")
            with autocast_context(device):
                static = model(**kwargs)
                loss_out = compute_static_trunk_losses(
                    static=static,
                    batch=batch,
                    cfg=cfg,
                    optimizer_step=int(args.loss_schedule_step),
                    static_arch_update_step=int(args.loss_schedule_step),
                )
                terms = _ddp_static_loss_terms(loss_out, cfg=cfg)
                total = _weighted_total(terms, cfg)
            if not loss_out.get("stats", {}).get("static_labels_available", 0):
                raise RuntimeError(
                    f"FROZEN_TRUNK_NO_ELIGIBLE_SUPERVISION:{item.complex_id}:"
                    f"stats={loss_out.get('stats', {})}"
                )
            if not total.requires_grad or not bool(torch.isfinite(total)):
                raise RuntimeError(
                    f"FROZEN_TRUNK_LOSS_INVALID:{root}:{item.complex_id}"
                )
            total.backward()
            grad_sq = 0.0
            grad_tensor_n = 0
            for parameter in model.parameters():
                if parameter.grad is None:
                    continue
                grad = parameter.grad.detach().to(torch.float32)
                if not bool(torch.isfinite(grad).all()):
                    raise RuntimeError(
                        f"FROZEN_TRUNK_GRAD_NONFINITE:{root}:{item.complex_id}"
                    )
                grad_sq += float(torch.sum(grad * grad).item())
                grad_tensor_n += 1
            grad_norm = math.sqrt(grad_sq)
            if grad_tensor_n <= 0 or not math.isfinite(grad_norm) or grad_norm <= 0:
                raise RuntimeError(
                    f"FROZEN_TRUNK_GRAD_EMPTY:{root}:{item.complex_id}"
                )
            sizes = _finite_output(static)
            rows.append(
                {
                    "pt_root": str(root),
                    "complex_id": item.complex_id,
                    "loss": float(total.detach().to(torch.float32).item()),
                    "grad_norm": grad_norm,
                    "grad_tensor_n": grad_tensor_n,
                    "canonical_seed_consumed": True,
                    "ligand_endpoint_source": endpoint.ligand_source,
                    "residue_endpoint_source": endpoint.residue_source,
                    "endpoint_valid": True,
                    "canonical_seed_uid": item.graph["canonical_seed_uid"],
                    "canonical_seed_protocol_signature": item.graph["canonical_seed_protocol_signature"],
                    "canonical_seed_energy": float(batch.static_lig_atom_seed_energy[0]),
                    **sizes,
                }
            )
            done += 1
            if done == 1 or done % max(1, int(args.progress_every)) == 0 or done == total_expected:
                print(
                    "[FROZEN_TRUNK_PT_V2_PROGRESS] "
                    f"done={done}/{total_expected} root={root.name} "
                    f"complex={item.complex_id} loss={rows[-1]['loss']:.6f} "
                    f"grad_norm={grad_norm:.6f}",
                    flush=True,
                )
    checkpoint_cfg = checkpoint.get("cfg", {})
    if not isinstance(checkpoint_cfg, dict):
        checkpoint_cfg = {}
    payload = {
        "contract": "coflowdock-pt-v2-manifest5-frozen-trunk-compatibility-v3-native-endpoints",
        "acceptance_scope": "EXECUTION_COMPATIBILITY_ONLY",
        "v1_v2_matched_quality_comparison": "NOT_RUN",
        "full_pt_authorized": False,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "checkpoint_component": checkpoint.get("component"),
        "checkpoint_scope": checkpoint.get("checkpoint_scope"),
        "checkpoint_architecture": checkpoint.get(
            "static_architecture_id",
            checkpoint_cfg.get("static_architecture_id"),
        ),
        "checkpoint_objective": checkpoint.get(
            "static_training_objective_id",
            checkpoint_cfg.get("static_training_objective_id"),
        ),
        "device": str(device),
        "optimizer_step_performed": False,
        "n_samples": len(rows),
        "rows": rows,
        "status": "PASS",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"[PASS] PT V2 manifest-5 frozen Trunk forward/loss/backward n={len(rows)}",
        flush=True,
    )
    print(f"[OUTPUT] {output_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
