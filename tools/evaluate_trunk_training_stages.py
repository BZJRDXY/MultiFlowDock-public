"""Fixed random training-PT comparison using the existing frozen Trunk evaluator.

No training, model changes, target changes, or PT publication. Labels are read
after prediction. Checkpoint snapshots and this bounded subset are diagnostic
artifacts, not a new production training population.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import random
import re
import shutil
import statistics
import sys
import time


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def select_rows(population, exclusions, count, seed):
    uids = [row["sample_uid"] for row in population]
    if len(set(uids)) != len(uids):
        raise ValueError("DUPLICATE_POPULATION_UID")
    eligible = [row for row in population if row["sample_uid"] not in exclusions]
    if count < 1 or count > len(eligible):
        raise ValueError("INVALID_SAMPLE_COUNT")
    return random.Random(seed).sample(eligible, count)


def prepare(args):
    output = args.output_dir
    if (output / "selection.json").exists() or (output / "stages.json").exists():
        raise ValueError("PREPARATION_EXISTS_NO_OVERWRITE")
    with args.population.open(encoding="utf-8") as handle:
        population = [json.loads(line) for line in handle if line.strip()]
    exclusions = {
        line.split("#", 1)[0].strip()
        for line in args.exclusions.read_text(encoding="utf-8").splitlines()
        if line.split("#", 1)[0].strip()
    }
    rows = select_rows(population, exclusions, args.samples, args.seed)
    stages = []
    for spec in args.stage:
        label, path = spec.split("=", 1)
        if not re.fullmatch(r"[A-Za-z0-9_-]+", label):
            raise ValueError("UNSAFE_STAGE_LABEL")
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(source)
        checkpoint = source
        if label == args.freeze_stage:
            args.snapshot_dir.mkdir(parents=True, exist_ok=True)
            checkpoint = args.snapshot_dir / (label + ".pt")
            if checkpoint.exists():
                raise ValueError("SNAPSHOT_EXISTS_NO_OVERWRITE")
            # Training publishes components by atomic rename; an open source
            # file remains a complete version if the latest path is replaced.
            shutil.copyfile(source, checkpoint)
        stat = checkpoint.stat()
        stages.append({"label": label, "checkpoint": str(checkpoint.resolve()),
                       "source": str(source.resolve()), "bytes": stat.st_size,
                       "mtime_ns": stat.st_mtime_ns})
    if len({stage["label"] for stage in stages}) != len(stages):
        raise ValueError("DUPLICATE_STAGE_LABEL")
    if args.freeze_stage and args.freeze_stage not in {s["label"] for s in stages}:
        raise ValueError("FREEZE_STAGE_NOT_FOUND")
    selection = {
        "protocol": "static_fixed_training_stages_v1",
        "scope": "current_training_exposed_subset_not_independent_benchmark",
        "population": str(args.population.resolve()), "population_n": len(population),
        "eligible_n": sum(row["sample_uid"] not in exclusions for row in population),
        "excluded_n": sum(row["sample_uid"] in exclusions for row in population),
        "seed": args.seed, "selected_n": len(rows), "rows": rows,
    }
    write_json(output / "selection.json", selection)
    write_json(output / "stages.json", stages)
    print(f"[PREPARED] samples={len(rows)} stages={len(stages)} output={output}", flush=True)


def family(row):
    root = row["root"].lower()
    for token, name in (
        ("apobind", "APObind"), ("apo2mol", "Apo2Mol"),
        ("cryptobench", "CryptoBench"), ("runsnposes", "RNP"),
        ("dockgen", "DockGen"), ("posebusters", "PoseBusters"),
        ("pdbbind", "PDBbind"),
    ):
        if token in root:
            return name
    return "other"


METRICS = {
    "center_target_error_a": ("learned_center", "oracle_center_a"),
    "center_ligand_centroid_error_a": ("learned_center", "centroid_a"),
    "center_nearest_ligand_atom_a": ("learned_center", "nearest_atom_a"),
    "broad_recall": ("broad", "recall"),
    "broad_precision": ("broad", "precision"),
    "sparse_recall": ("sparse", "recall"),
    "global_in_range_mae_a": ("distance", "global", "in_bin_range", "mae_a"),
    "global_near_mae_a": ("distance", "global", "near", "mae_a"),
    "pairformer_near_mae_a": ("distance", "pairformer", "near", "mae_a"),
    "sparse_near_mae_a": ("distance", "sparse", "near", "mae_a"),
}


def value_at(row, path):
    value = row["metrics"]
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def describe(values):
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    return {"n": len(values), "mean": statistics.mean(values),
            "median": statistics.median(values),
            "p90": ordered[min(len(ordered)-1, int((len(ordered)-1)*.9))]}


def summarize(results):
    successful = [row for row in results if row["status"] == "SUCCESS"]
    metrics = {key: describe([value_at(row, path) for row in successful
                             if value_at(row, path) is not None])
               for key, path in METRICS.items()}
    thresholds = {}
    for key in ("center_target_error_a", "center_ligand_centroid_error_a",
                "center_nearest_ligand_atom_a"):
        values = [value_at(row, METRICS[key]) for row in successful]
        thresholds[key] = {str(t): sum(v <= t for v in values) for t in (4, 6, 8, 10)}
    return {"requested": len(results), "success": len(successful),
            "failed": len(results)-len(successful), "metrics": metrics,
            "threshold_success_counts": thresholds,
            "failures": [{k: row.get(k) for k in ("sample_uid", "failure_stage", "error")}
                         for row in results if row["status"] != "SUCCESS"]}


def paired_summary(left, right):
    a = {r["sample_uid"]: r for r in left if r["status"] == "SUCCESS"}
    b = {r["sample_uid"]: r for r in right if r["status"] == "SUCCESS"}
    common = sorted(a.keys() & b.keys())
    out = {"common_success_n": len(common), "left_success_n": len(a),
           "right_success_n": len(b), "delta_right_minus_left": {},
           "centroid_threshold_transitions": {}}
    for name, path in METRICS.items():
        pairs = [(value_at(a[u], path), value_at(b[u], path)) for u in common]
        pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
        delta = [y-x for x, y in pairs]
        out["delta_right_minus_left"][name] = {
            **describe(delta), "lower_n": sum(v < -1e-4 for v in delta),
            "higher_n": sum(v > 1e-4 for v in delta),
            "unchanged_n": sum(abs(v) <= 1e-4 for v in delta),
        }
    pairs = [(value_at(a[u], METRICS["center_ligand_centroid_error_a"]),
              value_at(b[u], METRICS["center_ligand_centroid_error_a"])) for u in common]
    for threshold in (4, 6, 8, 10):
        out["centroid_threshold_transitions"][str(threshold)] = {
            "left_success": sum(x <= threshold for x, y in pairs),
            "right_success": sum(y <= threshold for x, y in pairs),
            "rescued": sum(y <= threshold < x for x, y in pairs),
            "lost": sum(x <= threshold < y for x, y in pairs),
        }
    return out


def evaluate(args):
    # Reuse the actual project's validated loader, forward and metric paths.
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "scripts"))
    import torch
    from evaluate_static_trunk_dynamic_init import load_model, frozen_item, score
    from evaluate_static_gate12_u8_decision import prepare_batch, static_kwargs
    from static_trunk_v5_audit_utils import autocast_context, checkpoint_static_state
    from multiflowdock.data_v2.loader import StrictPTV2Loader
    from multiflowdock.data_v2.contracts import BuildProfile

    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    stages = json.loads(args.stages.read_text(encoding="utf-8"))
    rows = selection["rows"][:args.limit] if args.limit else selection["rows"]
    config = {"protocol": selection["protocol"], "selection": str(args.selection.resolve()),
              "sample_uids": [row["sample_uid"] for row in rows],
              "stages": stages, "seed": selection["seed"], "q0_draws": 1,
              "local_radius_a": 12., "limit": args.limit}
    path = args.output_dir / "evaluation_config.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != config:
        raise ValueError("EVALUATION_RESUME_CONFIG_CHANGED")
    write_json(path, config)
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_REQUIRED_FOR_THIS_EVALUATION")
    loaders = {}
    all_results = {}
    for stage in stages:
        checkpoint = Path(stage["checkpoint"])
        stat = checkpoint.stat()
        if stat.st_size != stage["bytes"] or stat.st_mtime_ns != stage["mtime_ns"]:
            raise ValueError("FROZEN_CHECKPOINT_CHANGED")
        payload, state = checkpoint_static_state(checkpoint)
        metadata = {k: payload.get(k) for k in
                    ("component", "epoch", "global_step", "static_arch_update_step",
                     "save_reason", "source_checkpoint")}
        training = payload.get("center_training", {})
        metadata["training_population_n"] = training.get("samples")
        metadata["configured_epoch_budget"] = training.get("epochs")
        del payload, state
        folder = args.output_dir / stage["label"]
        write_json(folder / "checkpoint_metadata.json", metadata)
        model = cfg = None
        results = []
        started = time.perf_counter()
        for index, row in enumerate(rows):
            result_path = folder / "results" / f"{index:06d}.json"
            if result_path.exists():
                old = json.loads(result_path.read_text(encoding="utf-8"))
                if old["sample_uid"] != row["sample_uid"]:
                    raise ValueError("RESUMED_SAMPLE_IDENTITY_CHANGED")
                if old["status"] == "SUCCESS":
                    results.append(old)
                    continue
            output = target_sample = item = input_sample = None
            phase = "INPUT_LOAD"
            try:
                if row["root"] not in loaders:
                    loaders[row["root"]] = (
                        StrictPTV2Loader(row["root"], profile=BuildProfile.INPUT_ONLY),
                        StrictPTV2Loader(row["root"], profile=BuildProfile.GENERATOR_TRAINING))
                il, tl = loaders[row["root"]]
                actual = il._manifest(row["index"])[1]["sample_uid"]
                if actual != row["sample_uid"]:
                    raise ValueError("PT_SAMPLE_UID_CHANGED")
                input_sample = il.load_index(row["index"])
                item = frozen_item(input_sample)
                phase = "CHECKPOINT"
                if model is None:
                    torch.manual_seed(selection["seed"])
                    model, cfg = load_model(checkpoint, device, item)
                phase = "FORWARD"
                with torch.no_grad(), autocast_context(device):
                    output = model(**static_kwargs(prepare_batch(item, device), device, cfg))
                phase = "TARGET_LOAD"
                target_sample = tl.load_index(row["index"])
                phase = "SCORING"
                metrics = score(output, target_sample, device,
                                selection["seed"] + index*1000, 1, 12.)
                result = {"sample_uid": row["sample_uid"], "sample_id": row["raw_sample_id"],
                          "root": row["root"], "index": row["index"], "family": family(row),
                          "status": "SUCCESS", "metrics": metrics}
            except Exception as exc:
                result = {"sample_uid": row["sample_uid"], "root": row["root"],
                          "index": row["index"], "family": family(row), "status": "FAILED",
                          "failure_stage": phase, "error": f"{type(exc).__name__}:{exc}"}
                write_json(result_path, result)
                if phase == "CHECKPOINT":
                    raise
            finally:
                output = target_sample = item = input_sample = None
            write_json(result_path, result)
            results.append(result)
            if result["status"] != "SUCCESS":
                gc.collect()
                torch.cuda.empty_cache()
            if index < 3 or (index+1) % 25 == 0 or result["status"] != "SUCCESS":
                print(f"[STAGE_EVAL] {stage['label']} {index+1}/{len(rows)} "
                      f"{result['status']} elapsed_sec={time.perf_counter()-started:.1f}",
                      flush=True)
                write_json(args.output_dir / "progress.json",
                           {"stage": stage["label"], "completed": index+1,
                            "total": len(rows), "elapsed_sec": time.perf_counter()-started})
        all_results[stage["label"]] = results
        write_json(folder / "summary.json", summarize(results))
        del model, cfg
        gc.collect()
        torch.cuda.empty_cache()
    paired = {}
    labels = list(all_results)
    for i, left in enumerate(labels):
        for right in labels[i+1:]:
            paired[left + "__to__" + right] = paired_summary(all_results[left], all_results[right])
    report = {"scope": selection["scope"], "selected_n": len(rows),
              "stages": {key: summarize(value) for key, value in all_results.items()},
              "paired": paired,
              "limits": ["Training exposure, not independent generalization.",
                         "Historical stages can differ in training population.",
                         "PF/Sparse selected pair sets differ; compare coverage as well as MAE.",
                         "One q0 geometry draw only; no Dynamic denoising or docking rollout."]}
    write_json(args.output_dir / "comparison.json", report)
    print(f"[COMPARISON_COMPLETE] samples={len(rows)} stages={len(stages)} "
          f"output={args.output_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--population", type=Path)
    parser.add_argument("--exclusions", type=Path)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261012)
    parser.add_argument("--stage", action="append", default=[])
    parser.add_argument("--freeze-stage")
    parser.add_argument("--snapshot-dir", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--stages", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="Bounded smoke only.")
    args = parser.parse_args()
    if args.prepare_only:
        if not args.population or not args.exclusions or not args.stage:
            parser.error("Preparation requires population, exclusions and stages.")
        if args.freeze_stage and not args.snapshot_dir:
            parser.error("Frozen active stage needs a protected snapshot directory.")
        prepare(args)
    else:
        if not args.selection or not args.stages or args.limit < 0:
            parser.error("Evaluation requires prepared selection/stages and nonnegative limit.")
        evaluate(args)


if __name__ == "__main__":
    main()
