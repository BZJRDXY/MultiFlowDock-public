"""Freeze Trunk pocket predictions for PT inputs; do not read PT targets.

The saved Broad mask and learned center are the two Static outputs consumed by
the standalone Dynamic step8328 inference path.  This command does not run
Dynamic, construct an oracle pocket, or score against holo coordinates.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import traceback

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import torch

from evaluate_static_gate12_u8_decision import prepare_batch, static_kwargs
from evaluate_static_trunk_dynamic_init import frozen_item, load_model, write_json
from static_trunk_v5_audit_utils import autocast_context
from multiflowdock.data_v2.collate import collate_strict_pt_v2
from multiflowdock.data_v2.contracts import BuildProfile, TARGET_ARTIFACT_TYPES
from multiflowdock.data_v2.loader import StrictPTV2Loader
from multiflowdock.models.static_center import center_from_logits


def selected_rows(sources: dict, start_index: int, limit: int):
    if start_index < 0 or limit < 1:
        raise ValueError("INVALID_SAMPLE_RANGE")
    declared = sources["sources"]
    if sum(int(source["count"]) for source in declared) != int(sources["total"]):
        raise ValueError("SOURCE_TOTAL_CHANGED")
    end = start_index + limit
    if end > int(sources["total"]):
        raise ValueError("INSUFFICIENT_SOURCE_SAMPLES")
    rows = []
    offset = 0
    for source in declared:
        count = int(source["count"])
        lo, hi = max(start_index, offset), min(end, offset + count)
        if lo < hi:
            loader = StrictPTV2Loader(source["root"], profile=BuildProfile.INPUT_ONLY)
            if len(loader) != count:
                raise ValueError("SOURCE_COUNT_CHANGED")
            for global_index in range(lo, hi):
                local_index = global_index - offset
                _, manifest = loader._manifest(local_index)
                rows.append((global_index, source["source"], local_index, manifest, loader))
        offset += count
    if len(rows) != limit:
        raise ValueError("SOURCE_ORDER_CHANGED")
    return rows


def validate_saved_pocket(prediction: dict, sample_uid: str, inputs: dict, device: torch.device):
    """Bind the prediction to the same loaded PT input index spaces."""
    if prediction.get("status") != "SUCCESS" or prediction.get("sample_uid") != sample_uid:
        raise ValueError("PREDICTED_POCKET_SAMPLE_MISMATCH")
    for key in ("protein_residue_order_uid", "ligand_atom_order_uid", "canonical_seed_uid"):
        if prediction.get(key) != inputs.get(key):
            raise ValueError(f"PREDICTED_POCKET_INPUT_MISMATCH:{key}")
    residue_ids = list(inputs["prot_res_ids"])
    if prediction.get("residue_ids") != residue_ids:
        raise ValueError("PREDICTED_POCKET_RESIDUE_ORDER_MISMATCH")
    count = len(residue_ids)
    if count != int(inputs["prot_res_pos"].shape[0]):
        raise ValueError("PREDICTED_POCKET_RESIDUE_COUNT_MISMATCH")
    saved_positions = torch.as_tensor(prediction["apo_residue_positions_a"], dtype=torch.float32)
    current_positions = torch.as_tensor(inputs["prot_res_pos"], dtype=torch.float32).cpu()
    if saved_positions.shape != (count, 3) or not torch.equal(saved_positions, current_positions):
        raise ValueError("PREDICTED_POCKET_APO_FRAME_MISMATCH")
    indices = prediction["broad_residue_indices"]
    if not isinstance(indices, list) or not indices or any(
        not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= count
        for i in indices
    ) or indices != sorted(set(indices)):
        raise ValueError("PREDICTED_POCKET_INVALID_BROAD_INDICES")
    center = torch.as_tensor(prediction["learned_center_apo_a"], dtype=torch.float32, device=device)
    if center.shape != (1, 3) or not bool(torch.isfinite(center).all()):
        raise ValueError("PREDICTED_POCKET_INVALID_CENTER")
    mask = torch.zeros(count, dtype=torch.bool, device=device)
    mask[indices] = True
    return mask, center


def load_saved_pocket(path: Path, sample_uid: str, inputs: dict, device: torch.device):
    """Read a saved pocket for later standalone Dynamic initialization."""
    prediction = json.loads(path.read_text(encoding="utf-8"))
    return validate_saved_pocket(prediction, sample_uid, inputs, device)


def prediction_row(output, sample, manifest, global_index, source, local_index, device):
    if sample.targets is not None:
        raise ValueError("PREDICTION_REQUIRES_INPUT_ONLY")
    inputs = collate_strict_pt_v2([sample]).inputs
    batch = {key: value.to(device) if torch.is_tensor(value) else value
             for key, value in inputs.items()}
    position = batch["prot_res_pos"]
    mask = output.broad_res_mask.detach().bool()
    logits = output.center_logits_res
    if logits is None:
        raise ValueError("TRUNK_CHECKPOINT_HAS_NO_CENTER_HEAD")
    if mask.shape != position.shape[:1] or not bool(mask.any()):
        raise ValueError("INVALID_TRUNK_BROAD_MASK")
    if len(sample.inputs["prot_res_ids"]) != position.shape[0]:
        raise ValueError("PT_RESIDUE_ID_COUNT_MISMATCH")
    center = center_from_logits(logits.float(), position, batch["res_batch"], 1)
    if not bool(torch.isfinite(center).all()):
        raise ValueError("NONFINITE_TRUNK_CENTER")
    return {
        "status": "SUCCESS", "global_index": global_index, "source": source,
        "source_index": local_index, "sample_id": manifest["raw_sample_id"],
        "sample_uid": manifest["sample_uid"],
        "protein_residue_order_uid": sample.inputs["protein_residue_order_uid"],
        "ligand_atom_order_uid": sample.inputs["ligand_atom_order_uid"],
        "canonical_seed_uid": sample.inputs["canonical_seed_uid"],
        "residue_ids": list(sample.inputs["prot_res_ids"]),
        "apo_residue_positions_a": position.detach().float().cpu().tolist(),
        "broad_residue_indices": mask.nonzero().flatten().cpu().tolist(),
        "learned_center_apo_a": center.detach().float().cpu().tolist(),
        "center_contribution_logits": logits.detach().float().cpu().tolist(),
        "workspace8_stage": output.workspace8_stage,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument("--trunk-checkpoint", required=True, type=Path)
    parser.add_argument("--future-dynamic-checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.start_index < 0 or args.limit < 1:
        parser.error("start-index must be nonnegative and limit positive")
    if not args.sources.is_file() or not args.trunk_checkpoint.is_file() or not args.future_dynamic_checkpoint.is_file():
        parser.error("sources and both checkpoints must exist")
    sources = json.loads(args.sources.read_text(encoding="utf-8"))
    rows = selected_rows(sources, args.start_index, args.limit)
    # The future denoiser is inspected on CPU only.  It is never forwarded here.
    dynamic = torch.load(args.future_dynamic_checkpoint, map_location="cpu", weights_only=False)
    if dynamic.get("component") != "dynamic_denoiser" or dynamic.get("cfg", {}).get("use_static_context"):
        raise ValueError("FUTURE_DYNAMIC_REQUIRES_DIFFERENT_STATIC_INTERFACE")
    del dynamic
    config = {
        "mode": "PT_INPUT_ONLY_TRUNK_PREDICTION", "sources": sources,
        "start_index": args.start_index, "limit": args.limit,
        "trunk_checkpoint": str(args.trunk_checkpoint.resolve()),
        "trunk_checkpoint_bytes": args.trunk_checkpoint.stat().st_size,
        "future_dynamic_checkpoint": str(args.future_dynamic_checkpoint.resolve()),
        "future_dynamic_checkpoint_bytes": args.future_dynamic_checkpoint.stat().st_size,
        "dynamic_used_in_this_run": False,
        "device": args.device,
    }
    config_path = args.output_dir / "run_config.json"
    if args.resume:
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("RESUME_CONFIG_CHANGED")
    else:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_json(config_path, config)
    result_dir = args.output_dir / "results"
    result_dir.mkdir(exist_ok=True)
    torch.manual_seed(20260919)
    device = torch.device(args.device)
    model = cfg = None
    failed = []
    for global_index, source, local_index, manifest, loader in rows:
        path = result_dir / f"{global_index:06d}.json"
        if path.exists():
            prior = json.loads(path.read_text(encoding="utf-8"))
            if prior.get("sample_uid") != manifest["sample_uid"]:
                raise ValueError("RESUME_SAMPLE_CHANGED")
            if prior.get("status") == "SUCCESS":
                print(f"[TRUNK_REUSED] {global_index} {manifest['raw_sample_id']}", flush=True)
                continue
        stage = "INPUT_LOAD"
        try:
            sample = loader.load_index(local_index)
            if sample.targets is not None:
                raise ValueError("INPUT_ONLY_TARGET_VISIBILITY")
            if set(sample.opened_artifacts) & set(TARGET_ARTIFACT_TYPES):
                raise ValueError("INPUT_ONLY_OPENED_TARGET_ARTIFACT")
            item = frozen_item(sample)
            stage = "CHECKPOINT"
            if model is None:
                model, cfg = load_model(args.trunk_checkpoint, device, item)
            stage = "TRUNK_FORWARD"
            with torch.no_grad(), autocast_context(device):
                output = model(**static_kwargs(prepare_batch(item, device), device, cfg))
            stage = "POCKET_EXPORT"
            result = prediction_row(output, sample, manifest, global_index, source, local_index, device)
            mask, center = validate_saved_pocket(result, sample.meta["sample_uid"], sample.inputs, device)
            if not bool(mask.any()) or center.shape != (1, 3):
                raise ValueError("PREDICTION_ROUNDTRIP_FAILED")
        except Exception as exc:
            traceback.print_exc()
            result = {"status": "FAILED", "global_index": global_index,
                      "source": source, "source_index": local_index,
                      "sample_id": manifest["raw_sample_id"], "sample_uid": manifest["sample_uid"],
                      "failure_stage": stage, "error": f"{type(exc).__name__}:{exc}"}
            failed.append(result)
            if stage == "CHECKPOINT":
                write_json(path, result)
                raise
            if device.type == "cuda":
                torch.cuda.empty_cache()
        write_json(path, result)
        print(f"[TRUNK_PREDICT] {global_index + 1}/{args.start_index + args.limit} "
              f"{source}:{manifest['raw_sample_id']} {result['status']}", flush=True)
    success = sum(json.loads((result_dir / f"{i:06d}.json").read_text(encoding="utf-8"))["status"] == "SUCCESS"
                  for i in range(args.start_index, args.start_index + args.limit))
    summary = {"expected_n": args.limit, "success_n": success,
               "failed_n": args.limit - success, "complete": success == args.limit,
               "interpretation": "Predicted Broad and learned center only; no target scoring or Dynamic rollout"}
    write_json(args.output_dir / "summary.json", summary)
    print(f"[TRUNK_SUMMARY] {json.dumps(summary, sort_keys=True)}", flush=True)
    if failed or not summary["complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
