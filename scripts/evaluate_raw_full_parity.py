"""Staged normalized-file raw/PT parity through Trunk and standalone Dynamic.

This is an isolation tool for the *same receptor scope* experiment. It rebuilds
INPUT from each AIDocking ``input/apo.pdb`` + ``input/ligand_identity.sdf`` and
compares that path with the stored PT INPUT. It does not claim blind full-
receptor equivalence, and it never opens targets/holo/witness artifacts.

Stages are deliberately separated: INPUT -> Trunk -> controlled q0 -> one step
-> multi-step -> full Trunk-linked rollout. A completed row is not necessarily
an equivalent row; numerical differences are recorded rather than hidden by
alignment or atom rematching.
"""
from __future__ import annotations

import argparse
from dataclasses import fields, replace
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Mapping

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import torch

from evaluate_raw_trunk_parity import difference, source_rows
from evaluate_static_gate12_u8_decision import prepare_batch, static_kwargs
from evaluate_static_trunk_dynamic_init import frozen_item, load_model, write_json
from infer_raw_complex import load_dynamic
from static_trunk_v5_audit_utils import autocast_context
from train_dynamic_v2 import _activate_upstream, _move
from multiflowdock.data_v2.collate import collate_strict_pt_v2
from multiflowdock.data_v2.contracts import BuildProfile
from multiflowdock.data_v2.loader import StrictPTV2Loader
from multiflowdock.data_v2.pt_builder import CanonicalConformerProtocol, _load_script_module, sha256_file
from multiflowdock.dynamic_v2.local_selection import select_local_residues
from multiflowdock.dynamic_v2.rollout import rollout_dynamic_v2_from_state
from multiflowdock.dynamic_v2.state import build_inference_state, integrate_state
from multiflowdock.models.static_center import center_from_logits
from multiflowdock.raw_inference import prepare_raw_input, resolve_input_protocol


STATE_FIELDS = (
    "t", "lig_translation", "lig_rotation", "lig_torsion",
    "prot_frame_translation", "prot_frame_rotation", "prot_chi",
    "lig_atom_pos", "prot_atom_pos", "prot_frame_translation_raw",
    "prot_frame_rotation_raw",
)
VELOCITY_FIELDS = (
    "lig_translation_velocity", "lig_rotation_velocity", "lig_torsion_velocity",
    "prot_frame_translation_velocity", "prot_frame_rotation_velocity", "prot_chi_velocity",
)
CRITICAL_INPUT_FIELDS = (
    "ligand_identity_uid", "ligand_atom_order_uid", "protein_residue_order_uid", "protein_atom_order_uid",
    "lig_atom_pos_seed", "lig_atom_feat", "lig_bond_edge_index", "lig_bond_edge_attr",
    "torsion_v2_identity_uid", "torsion_v2_topology_uid", "torsion_v2_mapping_uid",
    "torsion_v2_rotatable_bonds", "torsion_v2_axis_sign", "torsion_v2_group_offsets",
    "torsion_v2_group_indices", "torsion_v2_action_valid_mask", "torsion_v2_apply_order",
    "prot_res_ids", "prot_res_pos", "prot_atom_pos_apo", "prot_atom_res_index",
    "prot_atom_bond_index", "prot_atom_bond_source", "prot_chain_break_after",
    "prot_res_frame_input_valid", "prot_res_frame_action_valid",
    "prot_chi_input_valid", "prot_chi_action_valid", "prot_chi_quad", "prot_chi_axis",
    "prot_chi_group_ptr", "prot_chi_group_index", "prot_chi_period_rad",
    "esm_res_emb", "esm_model_sha256", "esm_input_semantics",
)


def _diff_value(a, b) -> dict:
    if a is None or b is None:
        return {"equal": a is None and b is None, "reason": "none" if a is None and b is None else "one_none"}
    if torch.is_tensor(a) and torch.is_tensor(b):
        out = {"equal": False, "a_shape": list(a.shape), "b_shape": list(b.shape),
               "a_dtype": str(a.dtype), "b_dtype": str(b.dtype)}
        if a.shape != b.shape:
            out["reason"] = "shape"
            return out
        if a.dtype != b.dtype:
            out["reason"] = "dtype"
            return out
        if a.dtype == torch.bool or not (a.dtype.is_floating_point or a.dtype.is_complex):
            out["equal"] = bool(torch.equal(a, b))
            out["different_n"] = int((a != b).sum()) if a.numel() else 0
            return out
        if not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
            out["reason"] = "nonfinite"
            return out
        delta = (a.double() - b.double()).abs()
        out["equal"] = bool(torch.equal(a, b))
        out["max_abs"] = float(delta.max()) if delta.numel() else 0.0
        out["mean_abs"] = float(delta.mean()) if delta.numel() else 0.0
        return out
    return difference(a, b)


def _object_diff(obj_a, obj_b, fields) -> dict:
    return {field: _diff_value(getattr(obj_a, field), getattr(obj_b, field)) for field in fields}


def _input_diff(raw, pt) -> dict:
    result = {}
    for key in CRITICAL_INPUT_FIELDS:
        if key not in raw.inputs or key not in pt.inputs:
            result[key] = {"equal": False, "reason": "missing", "raw": key in raw.inputs, "pt": key in pt.inputs}
        else:
            result[key] = _diff_value(raw.inputs[key], pt.inputs[key])
    return result


def _trunk_forward(model, cfg, sample, device):
    item = frozen_item(sample)
    kwargs = static_kwargs(prepare_batch(item, device), device, cfg)
    with torch.no_grad(), autocast_context(device):
        out = model(**kwargs)
    batch = _move(collate_strict_pt_v2([sample]).inputs, device)
    logits = getattr(out, "center_logits_res", None)
    if logits is None:
        raise ValueError("TRUNK_CHECKPOINT_HAS_NO_CENTER_HEAD")
    center = center_from_logits(logits.float(), batch["prot_res_pos"], batch["res_batch"], 1)
    return out, batch, center.detach(), kwargs


def _trunk_diff(raw_out, pt_out, raw_center, pt_center):
    result = {
        "broad": _diff_value(raw_out.broad_res_mask, pt_out.broad_res_mask),
        "center_logits": _diff_value(raw_out.center_logits_res, pt_out.center_logits_res),
        "center": _diff_value(raw_center, pt_center),
        "distance": {},
    }
    for name, prefix in (("global", "global"), ("pairformer", "pairformer"), ("final_broad", "final_broad")):
        raw_li, pt_li = getattr(raw_out, prefix + "_edge_lig_index"), getattr(pt_out, prefix + "_edge_lig_index")
        raw_ri, pt_ri = getattr(raw_out, prefix + "_edge_res_index"), getattr(pt_out, prefix + "_edge_res_index")
        pair_lig = _diff_value(raw_li, pt_li)
        pair_res = _diff_value(raw_ri, pt_ri)
        row = {"ligand_pair_index": pair_lig, "residue_pair_index": pair_res}
        if pair_lig.get("equal") and pair_res.get("equal"):
            row["logits"] = _diff_value(
                getattr(raw_out, prefix + "_distance_logits"),
                getattr(pt_out, prefix + "_distance_logits"),
            )
        else:
            row["logits"] = {"equal": False, "reason": "different_pair_indices; logits not compared positionally"}
        result["distance"][name] = row
    return result


def _same_residue_semantics(raw, pt) -> bool:
    return list(raw.inputs.get("prot_res_ids", [])) == list(pt.inputs.get("prot_res_ids", []))


def _batch_diff(raw, pt):
    """Compare every collated model input, not just a hand-maintained shortlist."""
    return {
        key: (_diff_value(raw[key], pt[key]) if key in raw and key in pt else
              {"equal": False, "reason": "missing"})
        for key in sorted((set(raw) | set(pt)) - {"complex_id", "sample_uid"})
    }


def _clone_state(state):
    return replace(state, **{f.name: value.clone() if torch.is_tensor(value) else value
                             for f in fields(state) for value in [getattr(state, f.name)]})


def _all_equal(value):
    if isinstance(value, dict):
        if "equal" in value:
            return value["equal"] is True
        return bool(value) and all(_all_equal(v) for v in value.values())
    if isinstance(value, list):
        return bool(value) and all(_all_equal(v) for v in value)
    return False


def _resume_result(path, row):
    result = json.loads(path.read_text(encoding="utf-8"))
    if any(result.get(key) != row[key] for key in ("source", "index", "sample_id", "sample_uid")):
        raise ValueError("RESUME_SAMPLE_IDENTITY_CHANGED")
    return result


def _controlled_dynamic(dynamic, raw_batch, pt_batch, shared_mask, shared_center, *, seed, steps, autocast_bf16, replay_compatible=True):
    # Each path independently builds q0 from its own INPUT with a fresh generator
    # carrying the same seed; no PT state/seed tensor is injected into raw.
    dev = shared_center.device
    raw_q0 = build_inference_state(raw_batch, shared_mask, initial_center=shared_center,
                                   generator=torch.Generator(device=dev).manual_seed(seed))
    pt_q0 = build_inference_state(pt_batch, shared_mask, initial_center=shared_center,
                                  generator=torch.Generator(device=dev).manual_seed(seed))
    q0_diff = _object_diff(raw_q0, pt_q0, STATE_FIELDS)
    radius = float(dynamic.cfg.residue_radius_a)
    raw_local = select_local_residues(raw_batch, raw_q0, shared_mask, radius)
    pt_local = select_local_residues(pt_batch, pt_q0, shared_mask, radius)

    with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=autocast_bf16):
        raw_v = dynamic(raw_batch, raw_q0, shared_mask, static_context=None)
        pt_v = dynamic(pt_batch, pt_q0, shared_mask, static_context=None)
    velocity_diff = _object_diff(raw_v, pt_v, VELOCITY_FIELDS)
    raw_step = integrate_state(raw_batch, raw_q0, raw_v, 1.0 / float(steps))
    pt_step = integrate_state(pt_batch, pt_q0, pt_v, 1.0 / float(steps))
    one_step_diff = _object_diff(raw_step, pt_step, STATE_FIELDS)
    # A second, distinct diagnostic: identical q0 tensors in both paths.
    # Never transplant a state across different atom/residue/torsion indexing.
    controlled = {"status": "NOT_COMPARABLE_INDEX_OR_TOPOLOGY_MISMATCH"}
    if replay_compatible:
        shared_raw, shared_pt = _clone_state(raw_q0), _clone_state(raw_q0)
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=autocast_bf16):
            shared_raw_v = dynamic(raw_batch, shared_raw, shared_mask, static_context=None)
            shared_pt_v = dynamic(pt_batch, shared_pt, shared_mask, static_context=None)
        controlled = {
            "status": "COMPARED",
            "velocity": _object_diff(shared_raw_v, shared_pt_v, VELOCITY_FIELDS),
            "single_step": _object_diff(
                integrate_state(raw_batch, shared_raw, shared_raw_v, 1.0 / steps),
                integrate_state(pt_batch, shared_pt, shared_pt_v, 1.0 / steps), STATE_FIELDS),
        }
    raw_trace: dict[int, dict[str, torch.Tensor | None]] = {}
    def capture_raw(step_index, state):
        raw_trace[int(step_index)] = {
            field: (getattr(state, field).detach().cpu().clone() if torch.is_tensor(getattr(state, field)) else None)
            for field in STATE_FIELDS
        }
    raw_final = rollout_dynamic_v2_from_state(
        dynamic, raw_batch, shared_mask, raw_q0, steps=steps,
        autocast_bf16=autocast_bf16, step_callback=capture_raw)
    trajectory: list[dict[str, object]] = []
    def compare_pt(step_index, state):
        reference = raw_trace[int(step_index)]
        fields = {}
        for field in STATE_FIELDS:
            value = getattr(state, field)
            value = value.detach().cpu() if torch.is_tensor(value) else None
            fields[field] = _diff_value(reference[field], value)
        trajectory.append({"step": int(step_index), "fields": fields})
    pt_final = rollout_dynamic_v2_from_state(
        dynamic, pt_batch, shared_mask, pt_q0, steps=steps,
        autocast_bf16=autocast_bf16, step_callback=compare_pt)
    final_diff = _object_diff(raw_final, pt_final, STATE_FIELDS)
    return {
        "q0": q0_diff,
        "same_q0_replay": controlled,
        "local_residue_mask_q0": _diff_value(raw_local, pt_local),
        "single_step_velocity": velocity_diff,
        "single_step_state": one_step_diff,
        "trajectory": trajectory,
        "multi_step_final_state": final_diff,
    }


def _linked_dynamic(dynamic, raw_batch, pt_batch, raw_mask, pt_mask, raw_center, pt_center, *, seed, steps, autocast_bf16):
    dev = raw_center.device
    raw_q0 = build_inference_state(raw_batch, raw_mask, initial_center=raw_center,
                                   generator=torch.Generator(device=dev).manual_seed(seed))
    pt_q0 = build_inference_state(pt_batch, pt_mask, initial_center=pt_center,
                                  generator=torch.Generator(device=dev).manual_seed(seed))
    raw_final = rollout_dynamic_v2_from_state(dynamic, raw_batch, raw_mask, raw_q0,
                                               steps=steps, autocast_bf16=autocast_bf16)
    pt_final = rollout_dynamic_v2_from_state(dynamic, pt_batch, pt_mask, pt_q0,
                                              steps=steps, autocast_bf16=autocast_bf16)
    return {"q0": _object_diff(raw_q0, pt_q0, STATE_FIELDS),
            "final": _object_diff(raw_final, pt_final, STATE_FIELDS)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, required=True, help="same source spec used by evaluate_raw_trunk_parity.py")
    p.add_argument("--trunk-checkpoint", type=Path, required=True)
    p.add_argument("--dynamic-checkpoint", type=Path, required=True)
    p.add_argument("--esm-model", type=Path, required=True)
    p.add_argument("--equiformer-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--esm-device", default="cpu")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--seed", type=int, default=20260920)
    p.add_argument("--autocast-bf16", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="0 means all rows")
    a = p.parse_args()
    if a.steps <= 0 or a.limit < 0:
        p.error("steps must be positive and limit non-negative")
    for path in (a.sources, a.trunk_checkpoint, a.dynamic_checkpoint, a.esm_model):
        if not path.is_file():
            p.error(f"file missing: {path}")
    if not a.equiformer_root.is_dir():
        p.error(f"directory missing: {a.equiformer_root}")

    specs = json.loads(a.sources.read_text(encoding="utf-8"))
    rows = source_rows(specs)
    if a.limit:
        rows = rows[:a.limit]
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir / "results").mkdir(exist_ok=True)
    (a.output_dir / "work").mkdir(exist_ok=True)
    config = {
        "diagnostic_version": 2,
        "scope": "normalized AIDocking receptor+identity only; not blind full-receptor parity",
        "sources": str(a.sources.resolve()), "trunk_checkpoint": str(a.trunk_checkpoint.resolve()),
        "dynamic_checkpoint": str(a.dynamic_checkpoint.resolve()), "esm_model": str(a.esm_model.resolve()),
        "equiformer_root": str(a.equiformer_root.resolve()), "device": a.device, "esm_device": a.esm_device,
        "steps": a.steps, "seed": a.seed, "autocast_bf16": bool(a.autocast_bf16), "limit": a.limit,
        "target_access": "none",
        "sources_spec": specs,
        "source_rows": rows,
        "checkpoint_file_stats": {
            str(path.resolve()): [path.stat().st_size, path.stat().st_mtime_ns]
            for path in (a.trunk_checkpoint, a.dynamic_checkpoint)
        },
    }
    config_path = a.output_dir / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("RESUME_CONFIGURATION_CHANGED")
    write_json(config_path, config)

    _activate_upstream(a.equiformer_root)
    device = torch.device(a.device)
    esm_module = _load_script_module("raw_full_parity_esm", "build_protein_esmembedding_sidecar_v2.py")
    esm_hash = sha256_file(a.esm_model)
    if not rows:
        raise ValueError("NO_PARITY_ROWS")
    esm_protocol = rows[0]["protocol"]["protein_esm_input"]
    if any(row["protocol"]["protein_esm_input"] != esm_protocol for row in rows):
        raise ValueError("MIXED_ESM_PROTOCOLS_NOT_SUPPORTED")
    if esm_protocol["model_sha256"] != esm_hash:
        raise ValueError("ESM_PROTOCOL_MISMATCH")
    embedder = esm_module.ESM2Embedder(model_path=str(a.esm_model), device=a.esm_device,
        **{k: esm_protocol[k] for k in ("layer", "model_dtype", "chunk_len", "overlap")})

    dynamic = load_dynamic(a.dynamic_checkpoint, device)
    trunk_model = trunk_cfg = None
    loaders: dict[str, StrictPTV2Loader] = {}
    complete = failed = equivalent = 0
    for n, row in enumerate(rows):
        result_path = a.output_dir / "results" / f"{n:06d}.json"
        previous = _resume_result(result_path, row) if result_path.exists() else None
        if previous is not None and previous.get("status") == "SUCCESS":
            complete += 1
            equivalent += int(previous.get("equivalent_exact_core", False))
            continue
        result = {k: row[k] for k in ("source", "index", "sample_id", "sample_uid", "protein", "ligand")}
        stage = "RAW_INPUT"
        start = time.monotonic()
        try:
            resolved = resolve_input_protocol(Path(row["root"]) / "root_manifest.json",
                                              esm_model_sha256=esm_hash)
            raw = prepare_raw_input(
                Path(row["protein"]), a.output_dir / "work" / f"{n:06d}_{time.time_ns()}",
                ligand_sdf=Path(row["ligand"]), esm_embedder=embedder, esm_model_sha256=esm_hash,
                conformer_protocol=resolved.conformer_protocol,
                protocol_report=resolved.report,
            )
            stage = "RAW_TRUNK"
            if trunk_model is None:
                trunk_model, trunk_cfg = load_model(a.trunk_checkpoint, device, frozen_item(raw.sample))
            raw_out, raw_batch, raw_center, raw_kwargs = _trunk_forward(trunk_model, trunk_cfg, raw.sample, device)
            stage = "PT_INPUT"
            root = row["root"]
            if root not in loaders:
                loaders[root] = StrictPTV2Loader(root, profile=BuildProfile.INPUT_ONLY)
            pt = loaders[root].load_index(row["index"])
            result["input"] = _input_diff(raw.sample, pt)
            result["residue_ids_exact"] = _same_residue_semantics(raw.sample, pt)
            if not result["residue_ids_exact"]:
                raise ValueError("RAW_PT_RESIDUE_ID_ORDER_MISMATCH; dynamic parity intentionally not remapped")

            stage = "TRUNK"
            pt_out, pt_batch, pt_center, pt_kwargs = _trunk_forward(trunk_model, trunk_cfg, pt, device)
            result["model_input_batch"] = _batch_diff(raw_batch, pt_batch)
            result["trunk_forward_inputs"] = {
                key: _diff_value(raw_kwargs.get(key), pt_kwargs.get(key))
                for key in sorted(set(raw_kwargs) | set(pt_kwargs))
            }
            result["trunk"] = _trunk_diff(raw_out, pt_out, raw_center, pt_center)

            stage = "DYNAMIC_CONTROLLED"
            shared_mask = raw_out.broad_res_mask.detach().bool()
            if shared_mask.shape != pt_batch["res_batch"].shape or not bool(shared_mask.any()):
                raise ValueError("CONTROLLED_SHARED_POCKET_INVALID")
            shared_center = raw_center.detach()
            result["dynamic_controlled"] = _controlled_dynamic(
                dynamic, raw_batch, pt_batch, shared_mask, shared_center,
                seed=a.seed + n, steps=a.steps, autocast_bf16=a.autocast_bf16,
                replay_compatible=all(result["input"][key]["equal"] for key in (
                    "ligand_atom_order_uid", "protein_atom_order_uid", "protein_residue_order_uid",
                    "torsion_v2_topology_uid", "torsion_v2_rotatable_bonds",
                    "prot_atom_res_index", "prot_chi_quad", "prot_chi_axis",
                    "prot_chi_group_ptr", "prot_chi_group_index")),
            )

            stage = "DYNAMIC_LINKED"
            result["dynamic_trunk_linked"] = _linked_dynamic(
                dynamic, raw_batch, pt_batch,
                raw_out.broad_res_mask.detach().bool(), pt_out.broad_res_mask.detach().bool(),
                raw_center.detach(), pt_center.detach(), seed=a.seed + n, steps=a.steps,
                autocast_bf16=a.autocast_bf16,
            )
            result["status"] = "SUCCESS"
            result["equivalent_exact_core"] = all(_all_equal(result[key]) for key in (
                "input", "model_input_batch", "trunk_forward_inputs", "trunk", "dynamic_trunk_linked")) and all(
                _all_equal(result["dynamic_controlled"][key]) for key in (
                    "q0", "single_step_velocity", "single_step_state", "multi_step_final_state"))
            equivalent += int(result["equivalent_exact_core"])
            complete += 1
        except Exception as exc:
            traceback.print_exc()
            result.update(status="FAILED", failure_stage=stage, error=f"{type(exc).__name__}: {exc}")
            failed += 1
        result["elapsed_sec"] = time.monotonic() - start
        write_json(result_path, result)
        print(f"[PARITY] {n+1}/{len(rows)} {row['sample_id']} {result['status']} stage={stage}", flush=True)

    summary = {
        "expected_n": len(rows), "successful_n": complete, "failed_n": failed,
        "exact_core_equivalent_n": equivalent,
        "scope": config["scope"], "target_access": "none",
        "note": "SUCCESS means all stages executed; equivalence is reported separately and no Kabsch/atom rematching is performed",
    }
    write_json(a.output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
