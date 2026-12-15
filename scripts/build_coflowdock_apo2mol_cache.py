#!/usr/bin/env python3
from __future__ import annotations

"""Build a CoFlowDock cache directly from the raw Apo2Mol data_folder.

This script is for the user's current situation: only the raw Apo2Mol dataset is
available.  It produces the normal MultiFlowDock graph cache from
``receptor_apo_prot.pdb`` as the receptor input, transforms the holo ligand into
the apo stable-core frame, and writes CoFlowDock ColdBridge apo-to-holo sidecars.

Output per sample::

  <cache_root>/<complex_id>/
    graph.pt
    meta.json
    qc.json
    coflow_ligand_holo_apo.sdf
    coflow_holo_prot_aligned_apo_frame.pdb
    coflow_alignment_sidecar.pt
    coflow_bridge_sidecar.pt
    coflow_mapping_sidecar.pt
    coflow_decoy_template.pt
    coflow_global_anchor_sidecar.pt
    coflow_loss_mask.pt
    coflow_apo2mol_qc.json

Run sidecar builders afterwards if you want the legacy energy/protein-atom/
flex/interaction sidecars as well.  The CoFlowDock sidecars produced here are
sufficient for apo-holo target auditing and for the new CoFlowDock losses.
"""

import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from multiflowdock.anchors import AnchorConfig, build_anchors_from_pdb
from multiflowdock.coflowdock.apo2mol import (
    Apo2MolFiles,
    build_apo_holo_sidecars,
    enrich_bridge_sidecar_with_ligand_dof,
    iter_apo2mol_sample_dirs,
    json_dumps_safe,
    locate_apo2mol_files,
)
from multiflowdock.graphs.hetero_graph import build_anchor_res_mapping, build_inter_topology
from multiflowdock.graphs.ligand_graph import build_ligand_graph
from multiflowdock.graphs.protein_graph import build_protein_residue_graph
from multiflowdock.io import read_ligand_sdf
from multiflowdock.supervision.project_gt import choose_seed_mol, project_crystal_to_reachable
from multiflowdock.utils.serialize import save_graph

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


GRAPH_VERSION = "coflowdock_apo2mol_v0.4_training_pt_protocol"


def _fmt_duration(sec: float) -> str:
    sec = max(0.0, float(sec))
    if sec < 90:
        return f"{sec:.1f}s"
    minutes, seconds = divmod(sec, 60.0)
    if minutes < 90:
        return f"{int(minutes)}m{int(seconds):02d}s"
    hours, minutes = divmod(minutes, 60.0)
    return f"{int(hours)}h{int(minutes):02d}m"


def _should_print_progress(done: int, total: int, every: int) -> bool:
    if done <= 0:
        return False
    if done == total:
        return True
    return int(every) > 0 and done % int(every) == 0


def _print_progress(done: int, total: int, ok: int, fail: int, t0: float, *, prefix: str = "[BASE]") -> None:
    elapsed = max(1e-6, time.time() - t0)
    rate = done / elapsed
    eta = (total - done) / rate if rate > 0 and total >= done else 0.0
    frac = done / total if total > 0 else 0.0
    print(
        f"{prefix} progress {done}/{total} ({frac:.1%}) "
        f"ok={ok} fail={fail} elapsed={_fmt_duration(elapsed)} "
        f"rate={rate:.2f}/s eta={_fmt_duration(eta)}",
        flush=True,
    )


def _failure_policy_ok(n_fail: int, n_total: int, allow_failures: int, max_fail_frac: float, max_fail_n: int) -> tuple[bool, str]:
    if n_fail <= 0:
        return True, "no_failures"
    if not int(allow_failures):
        return False, "failures_present_and_allow_failures_is_0"
    if int(max_fail_n) > 0 and n_fail > int(max_fail_n):
        return False, f"n_fail={n_fail} > max_fail_n={int(max_fail_n)}"
    frac = n_fail / max(1, n_total)
    if float(max_fail_frac) >= 0.0 and frac > float(max_fail_frac):
        return False, f"fail_frac={frac:.6f} > max_fail_frac={float(max_fail_frac):.6f}"
    return True, "failures_within_allowed_threshold"


def _write_ligand_sdf_with_coords(original_sdf: Path, coords: np.ndarray, out_sdf: Path) -> None:
    """Write a copy of the ligand SDF with coordinates replaced by coords."""
    from rdkit import Chem  # type: ignore
    from rdkit.Geometry import Point3D  # type: ignore

    suppl = Chem.SDMolSupplier(str(original_sdf), removeHs=False, sanitize=False)
    mol = suppl[0] if suppl and len(suppl) else None
    if mol is None:
        raise RuntimeError(f"failed to read ligand sdf: {original_sdf}")

    coords = np.asarray(coords, dtype=np.float32)
    n_atom = int(mol.GetNumAtoms())
    if coords.shape != (n_atom, 3):
        raise RuntimeError(f"ligand atom count mismatch: sdf={n_atom}, coords={tuple(coords.shape)}")

    if mol.GetNumConformers() == 0:
        conf = Chem.Conformer(n_atom)
        mol.AddConformer(conf, assignId=True)
    conf = mol.GetConformer()
    for i in range(n_atom):
        x, y, z = [float(v) for v in coords[i]]
        conf.SetAtomPosition(i, Point3D(x, y, z))

    writer = Chem.SDWriter(str(out_sdf))
    writer.write(mol)
    writer.close()


def _transform_pdb_coords(in_pdb: Path, R: np.ndarray, t: np.ndarray, out_pdb: Path) -> None:
    """Apply an affine transform to ATOM/HETATM coordinates while preserving PDB text."""
    R = np.asarray(R, dtype=np.float32).reshape(3, 3)
    t = np.asarray(t, dtype=np.float32).reshape(3)
    out_lines: list[str] = []
    for line in in_pdb.read_text(errors="ignore").splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54:
            try:
                xyz = np.asarray(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                    dtype=np.float32,
                )
                xyz_t = R @ xyz + t
                line = line[:30] + f"{xyz_t[0]:8.3f}{xyz_t[1]:8.3f}{xyz_t[2]:8.3f}" + line[54:]
            except Exception:
                pass
        out_lines.append(line)
    out_pdb.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def _disable_rdkit_logging() -> None:
    try:
        from rdkit import RDLogger  # type: ignore
        RDLogger.DisableLog("rdApp.*")
    except Exception:
        pass


def _torch_safe_obj(x):
    """Convert numpy arrays/scalars to tensors or Python scalars before torch.save.

    This keeps CoFlowDock sidecars compatible with newer PyTorch defaults where
    torch.load(..., weights_only=True) rejects arbitrary numpy pickles.
    """
    import numpy as _np
    if torch is not None and torch.is_tensor(x):
        return x
    if isinstance(x, _np.ndarray):
        return torch.as_tensor(x)
    if isinstance(x, (_np.floating, _np.integer, _np.bool_)):
        return x.item()
    if isinstance(x, dict):
        return {str(k): _torch_safe_obj(v) for k, v in x.items()}
    if isinstance(x, tuple):
        return tuple(_torch_safe_obj(v) for v in x)
    if isinstance(x, list):
        return [_torch_safe_obj(v) for v in x]
    return x


def _save_pt(obj: dict, path: Path) -> None:
    if torch is None:
        raise RuntimeError("torch is required to write CoFlowDock cache")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(_torch_safe_obj(obj), path)


def _np_view(x: Any) -> np.ndarray:
    if torch is not None and torch.is_tensor(x):
        return x.detach().cpu().numpy()
    try:
        return np.asarray(x)
    except Exception:
        return np.asarray([])


def _scalar0(x: Any, default: float = 0.0) -> float:
    arr = _np_view(x).reshape(-1)
    if arr.size == 0:
        return float(default)
    try:
        return float(arr[0])
    except Exception:
        return float(default)


def _update_bridge_qc(coflow_qc: Dict[str, Any], bridge_sidecar: Dict[str, Any], n_rotatable_bonds: int) -> None:
    pair_index = _np_view(bridge_sidecar.get("cold_pair_index", np.zeros((0, 2), dtype=np.int64)))
    if pair_index.ndim == 1 and pair_index.size == 0:
        n_pairs = 0
    else:
        n_pairs = int(pair_index.reshape(-1, 2).shape[0]) if pair_index.size % 2 == 0 else 0
    torsion_valid = _np_view(bridge_sidecar.get("ligand_torsion_valid", np.zeros((0,), dtype=np.uint8))).reshape(-1)
    harmonic_coeff = _np_view(bridge_sidecar.get("ligand_torsion_harmonic_coeff", np.zeros((0, 3), dtype=np.float32)))
    coflow_qc.update({
        "n_rotatable_bonds": int(n_rotatable_bonds),
        "n_ligand_torsion_valid": int(np.asarray(torsion_valid, dtype=np.uint8).sum()) if torsion_valid.size else 0,
        "coldbridge_n_pairs": int(n_pairs),
        "coldbridge_harmonic_enabled": int(_scalar0(bridge_sidecar.get("coldbridge_harmonic_enabled", 0), 0.0)),
        "coldbridge_harmonic_n_active_torsions": int(_scalar0(bridge_sidecar.get("coldbridge_harmonic_n_active_torsions", 0), 0.0)),
        "coldbridge_harmonic_n_pairs_used": int(_scalar0(bridge_sidecar.get("coldbridge_harmonic_n_pairs_used", 0), 0.0)),
        "coldbridge_harmonic_n_evals": int(_scalar0(bridge_sidecar.get("coldbridge_harmonic_n_evals", 0), 0.0)),
        "coldbridge_harmonic_objective_before": float(_scalar0(bridge_sidecar.get("coldbridge_harmonic_objective_before", 0.0), 0.0)),
        "coldbridge_harmonic_objective_after": float(_scalar0(bridge_sidecar.get("coldbridge_harmonic_objective_after", 0.0), 0.0)),
        "coldbridge_harmonic_objective_improvement": float(_scalar0(bridge_sidecar.get("coldbridge_harmonic_objective_improvement", 0.0), 0.0)),
        "coldbridge_harmonic_max_abs_coeff_deg": float(_scalar0(bridge_sidecar.get("coldbridge_harmonic_max_abs_coeff_deg", 0.0), 0.0)),
        "coldbridge_harmonic_coeff_nonzero": int(np.count_nonzero(np.abs(harmonic_coeff) > 1e-6)) if harmonic_coeff.size else 0,
    })
    mse_linear = _np_view(bridge_sidecar.get("coldbridge_pair_mse_linear_path", np.zeros((0,), dtype=np.float32))).reshape(-1)
    mse_harmonic = _np_view(bridge_sidecar.get("coldbridge_pair_mse_harmonic_path", np.zeros((0,), dtype=np.float32))).reshape(-1)
    if mse_linear.size and mse_harmonic.size and mse_linear.shape == mse_harmonic.shape:
        coflow_qc.update({
            "coldbridge_pair_mse_linear_mean": float(np.mean(mse_linear)),
            "coldbridge_pair_mse_harmonic_mean": float(np.mean(mse_harmonic)),
            "coldbridge_pair_mse_improvement_mean": float(np.mean(mse_linear - mse_harmonic)),
        })


def _coflow_quality_failures(coflow_qc: Dict[str, Any]) -> list[str]:
    failures: list[str] = []
    if int(coflow_qc.get("n_common_res", 0)) < 20:
        failures.append("too_few_common_residues")
    if str(coflow_qc.get("case_type_name", "")) == "unsupported":
        failures.append("unsupported_alignment_case")
    if int(coflow_qc.get("n_protein_atom_targets", 0)) <= 0:
        failures.append("missing_protein_atom_targets")
    if int(coflow_qc.get("coldbridge_n_pairs", 0)) <= 0:
        failures.append("missing_coldbridge_pairs")
    if int(coflow_qc.get("n_rotatable_bonds", 0)) > 0 and int(coflow_qc.get("n_ligand_torsion_valid", 0)) <= 0:
        failures.append("missing_ligand_torsion_targets")
    if int(coflow_qc.get("n_ligand_torsion_valid", 0)) > 0 and int(coflow_qc.get("coldbridge_n_pairs", 0)) > 0:
        if int(coflow_qc.get("coldbridge_harmonic_enabled", 0)) <= 0:
            failures.append("harmonic_optimization_not_enabled")
    return failures



def _set_coflow_qc_status(coflow_qc: Dict[str, Any], failures: list[str]) -> Dict[str, Any]:
    """Normalize CoFlow QC JSON fields for training manifests and loss masks."""
    coflow_qc["quality_failures"] = list(failures)
    coflow_qc["ok"] = bool(len(failures) == 0)
    if failures:
        coflow_qc["code"] = "COFLOW_QC_FAIL"
        coflow_qc["message"] = ";".join(failures)
    else:
        coflow_qc["code"] = "OK"
        coflow_qc["message"] = ""
    return coflow_qc


def _np1(x: Any, default: float = 0.0, dtype=np.float32) -> np.ndarray:
    return np.asarray([_scalar0(x, default)], dtype=dtype)


def _build_loss_mask_sidecar(coflow_qc: Dict[str, Any], bridge_sidecar: Dict[str, Any]) -> Dict[str, Any]:
    ok = bool(coflow_qc.get("ok", False))
    n_pairs = int(coflow_qc.get("coldbridge_n_pairs", 0) or 0)
    n_chi = int(coflow_qc.get("n_chi_valid_total", 0) or 0)
    n_frame = int(coflow_qc.get("n_res_frame_valid", 0) or 0)
    lig_trust = float(_scalar0(bridge_sidecar.get("ligand_path_trust_score", 0.0), 0.0))
    lig_hard_ok = int(_scalar0(bridge_sidecar.get("ligand_atom_path_hard_label_ok", 0), 0.0))
    return {
        "schema": "coflow_loss_mask_v0.4",
        "coflow_qc_ok": np.asarray([1 if ok else 0], dtype=np.uint8),
        "use_coflow_loss": np.asarray([1 if ok else 0], dtype=np.uint8),
        "use_protein_frame_loss": np.asarray([1 if ok and n_frame > 0 else 0], dtype=np.uint8),
        "use_chi_loss": np.asarray([1 if ok and n_chi > 0 else 0], dtype=np.uint8),
        "use_ligand_endpoint_loss": np.asarray([1 if ok else 0], dtype=np.uint8),
        "use_ligand_path_soft_loss": np.asarray([1 if ok and lig_trust > 0.05 else 0], dtype=np.uint8),
        "use_ligand_path_hard_loss": np.asarray([1 if ok and lig_hard_ok else 0], dtype=np.uint8),
        "use_cold_pair_loss": np.asarray([1 if ok and n_pairs > 0 else 0], dtype=np.uint8),
        "use_global_anchor_loss": np.asarray([1 if ok else 0], dtype=np.uint8),
        "coflow_sample_weight": np.asarray([1.0 if ok else 0.0], dtype=np.float32),
        "sample_weight": np.asarray([1.0 if ok else 0.0], dtype=np.float32),
        "legacy_sample_weight": np.asarray([1.0], dtype=np.float32),
        "ligand_path_trust_score": np.asarray([lig_trust], dtype=np.float32),
        "qc_code": str(coflow_qc.get("code", "")),
        "qc_message": str(coflow_qc.get("message", "")),
        "quality_failures": list(coflow_qc.get("quality_failures", [])),
    }


def _build_mapping_sidecar(alignment_sidecar: Dict[str, Any], coflow_qc: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "schema": "coflow_mapping_sidecar_v0.4",
        "mapping_method": alignment_sidecar.get("mapping_method", "unknown"),
        "graph_res_keys": alignment_sidecar.get("graph_res_keys", []),
        "mapped_holo_res_keys": alignment_sidecar.get("mapped_holo_res_keys", []),
        "common_res_mask": alignment_sidecar.get("common_res_mask", np.zeros((0,), dtype=np.uint8)),
        "mapping_common_res_ratio": alignment_sidecar.get("mapping_common_res_ratio", np.zeros((1,), dtype=np.float32)),
        "mapping_n_mapped_res": alignment_sidecar.get("mapping_n_mapped_res", np.zeros((1,), dtype=np.int64)),
        "mapping_n_exact_res": alignment_sidecar.get("mapping_n_exact_res", np.zeros((1,), dtype=np.int64)),
        "mapping_chain_map_json": alignment_sidecar.get("mapping_chain_map_json", "{}"),
        "qc_ok": np.asarray([1 if bool(coflow_qc.get("ok", False)) else 0], dtype=np.uint8),
        "qc_code": str(coflow_qc.get("code", "")),
        "qc_message": str(coflow_qc.get("message", "")),
        "quality_failures": list(coflow_qc.get("quality_failures", [])),
    }


def _build_decoy_template_sidecar(
    alignment_sidecar: Dict[str, Any],
    bridge_sidecar: Dict[str, Any],
    lig: Dict[str, Any],
    proj: Dict[str, Any],
) -> Dict[str, Any]:
    seed_pos = np.asarray(lig.get("lig_atom_pos_seed", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32)
    proj_pos = np.asarray(proj.get("coords_proj", np.zeros_like(seed_pos)), dtype=np.float32)
    holo_pos = _np_view(bridge_sidecar.get("ligand_holo_pos_apo", np.zeros_like(seed_pos))).astype(np.float32)
    if proj_pos.shape == holo_pos.shape and proj_pos.size:
        matched_to_holo = float(np.sqrt(np.mean(np.sum((proj_pos - holo_pos) ** 2, axis=-1))))
    else:
        matched_to_holo = float("inf")
    return {
        "schema": "coflow_decoy_template_v0.4",
        "usage": "offline_template_for_online_decoy_sampler_not_forward_conditioning",
        "coldbridge_p_grid": bridge_sidecar.get("coldbridge_p_grid", np.zeros((0,), dtype=np.float32)),
        "q_path": bridge_sidecar.get("q_path", np.zeros((0, 4), dtype=np.float32)),
        "q_B0_to_B5": bridge_sidecar.get("q_B0_to_B5", np.zeros((6, 4), dtype=np.float32)),
        "protein_res_pos_path": alignment_sidecar.get("protein_res_pos_path", np.zeros((0, 0, 3), dtype=np.float32)),
        "res_frame_delta_path": alignment_sidecar.get("res_frame_delta_path", np.zeros((0, 0, 3), dtype=np.float32)),
        "res_frame_rotvec_delta": alignment_sidecar.get("res_frame_rotvec_delta", np.zeros((0, 3), dtype=np.float32)),
        "chi_path": alignment_sidecar.get("chi_path", np.zeros((0, 0, 4), dtype=np.float32)),
        "chi_path_unwrapped_deg": alignment_sidecar.get("chi_path_unwrapped_deg", np.zeros((0, 0, 4), dtype=np.float32)),
        "chi_delta_unwrapped_deg": alignment_sidecar.get("chi_delta_unwrapped_deg", np.zeros((0, 4), dtype=np.float32)),
        "ligand_seed_pos": seed_pos,
        "ligand_projected_pos": proj_pos,
        "ligand_online_decoy_template_pos": proj_pos,
        "ligand_holo_pos_apo": holo_pos,
        "ligand_matched_seed_pos": seed_pos,
        "ligand_matched_to_holo_rmsd": np.asarray([matched_to_holo], dtype=np.float32),
        "ligand_projection_rmsd": np.asarray([float(proj.get("rmsd", matched_to_holo))], dtype=np.float32),
        "ligand_rigid_only_rmsd": np.asarray([float(proj.get("rigid_only_rmsd", 0.0))], dtype=np.float32),
        "ligand_path_endpoint_rmsd": bridge_sidecar.get("ligand_path_endpoint_rmsd", np.zeros((1,), dtype=np.float32)),
        "ligand_path_trust_score": bridge_sidecar.get("ligand_path_trust_score", np.zeros((1,), dtype=np.float32)),
        "ligand_atom_path_hard_label_ok": bridge_sidecar.get("ligand_atom_path_hard_label_ok", np.zeros((1,), dtype=np.uint8)),
        "ligand_torsion_path": bridge_sidecar.get("ligand_torsion_path", np.zeros((0, 0), dtype=np.float32)),
        "ligand_torsion_delta_unwrapped_deg": bridge_sidecar.get("ligand_torsion_delta_unwrapped_deg", np.zeros((0,), dtype=np.float32)),
        "ligand_torsion_valid": bridge_sidecar.get("ligand_torsion_valid", np.zeros((0,), dtype=np.uint8)),
        "cold_pair_index": bridge_sidecar.get("cold_pair_index", np.zeros((0, 2), dtype=np.int64)),
        "cold_pair_d_target_path": bridge_sidecar.get("cold_pair_d_target_path", np.zeros((0, 0), dtype=np.float32)),
        "cold_pair_weight": bridge_sidecar.get("cold_pair_weight", np.zeros((0,), dtype=np.float32)),
    }


def _build_global_anchor_sidecar(anchor_pos: np.ndarray, anchor_feat: np.ndarray, bridge_sidecar: Dict[str, Any]) -> Dict[str, Any]:
    anchor_pos = np.asarray(anchor_pos, dtype=np.float32).reshape(-1, 3)
    anchor_feat = np.asarray(anchor_feat, dtype=np.float32)
    pocket = _np_view(bridge_sidecar.get("pocket_center_apo", np.zeros((3,), dtype=np.float32))).astype(np.float32).reshape(3)
    entry = _np_view(bridge_sidecar.get("entrance_center_apo", pocket)).astype(np.float32).reshape(3)
    lig_center = _np_view(bridge_sidecar.get("ligand_holo_center_apo", pocket)).astype(np.float32).reshape(3)
    if anchor_pos.shape[0] == 0:
        return {
            "schema": "coflow_global_anchor_sidecar_v0.4",
            "surface_anchor_pos": anchor_pos,
            "surface_anchor_feat": anchor_feat,
            "anchor_label": np.zeros((0,), dtype=np.uint8),
            "negative_anchor_mask": np.zeros((0,), dtype=np.uint8),
            "anchor_dist_to_pocket": np.zeros((0,), dtype=np.float32),
            "anchor_dist_to_entry": np.zeros((0,), dtype=np.float32),
            "anchor_dist_to_ligand_holo": np.zeros((0,), dtype=np.float32),
            "anchor_score_target": np.zeros((0,), dtype=np.float32),
            "far_to_entry_vector": np.zeros((0, 3), dtype=np.float32),
            "pocket_center_target": pocket,
            "entry_center_target": entry,
            "entry_direction_target": _np_view(bridge_sidecar.get("entry_direction_apo", np.zeros((3,), dtype=np.float32))).astype(np.float32).reshape(3),
            "ligand_holo_center_target": lig_center.astype(np.float32),
            "n_positive_anchors": np.asarray([0], dtype=np.int64),
            "n_negative_anchors": np.asarray([0], dtype=np.int64),
        }
    d_p = np.linalg.norm(anchor_pos - pocket.reshape(1, 3), axis=1).astype(np.float32)
    d_e = np.linalg.norm(anchor_pos - entry.reshape(1, 3), axis=1).astype(np.float32)
    d_l = np.linalg.norm(anchor_pos - lig_center.reshape(1, 3), axis=1).astype(np.float32)
    label = (np.minimum(d_p, d_l) <= 6.0).astype(np.uint8)
    if int(label.sum()) == 0:
        k = min(8, int(anchor_pos.shape[0]))
        label[np.argsort(np.minimum(d_p, d_l))[:k]] = 1
    negative = (np.minimum(d_p, d_l) >= 12.0).astype(np.uint8)
    return {
        "schema": "coflow_global_anchor_sidecar_v0.4",
        "surface_anchor_pos": anchor_pos,
        "surface_anchor_feat": anchor_feat,
        "anchor_label": label,
        "negative_anchor_mask": negative,
        "anchor_dist_to_pocket": d_p,
        "anchor_dist_to_entry": d_e,
        "anchor_dist_to_ligand_holo": d_l,
        "anchor_score_target": (1.0 / (1.0 + np.minimum(d_p, d_l))).astype(np.float32),
        "far_to_entry_vector": (entry.reshape(1, 3) - anchor_pos).astype(np.float32),
        "pocket_center_target": pocket.astype(np.float32),
        "entry_center_target": entry.astype(np.float32),
        "entry_direction_target": _np_view(bridge_sidecar.get("entry_direction_apo", np.zeros((3,), dtype=np.float32))).astype(np.float32).reshape(3),
        "ligand_holo_center_target": lig_center.astype(np.float32),
        "n_positive_anchors": np.asarray([int(label.sum())], dtype=np.int64),
        "n_negative_anchors": np.asarray([int(negative.sum())], dtype=np.int64),
    }


def _write_root_manifests(output_root: str | Path) -> None:
    root = Path(output_root)
    rows = []
    ok_ids = []
    for d in sorted([p for p in root.iterdir() if p.is_dir() and (p / "graph.pt").exists()]):
        qc_path = d / "coflow_apo2mol_qc.json"
        qc = json.loads(qc_path.read_text(encoding="utf-8")) if qc_path.exists() else {"ok": False, "code": "MISSING_COFLOW_QC", "message": ""}
        row = {
            "id": d.name,
            "path": str(d),
            "ok": bool(qc.get("ok", False)),
            "code": qc.get("code", ""),
            "message": qc.get("message", ""),
            "quality_failures": qc.get("quality_failures", []),
            "n_common_res": qc.get("n_common_res", 0),
            "n_protein_atom_targets": qc.get("n_protein_atom_targets", 0),
            "ligand_path_endpoint_rmsd": qc.get("ligand_path_endpoint_rmsd", None),
            "ligand_path_trust_score": qc.get("ligand_path_trust_score", None),
        }
        rows.append(row)
        if row["ok"]:
            ok_ids.append(d.name)
    with (root / "coflow_train_manifest.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (root / "coflow_ok_ids.txt").write_text("\n".join(ok_ids) + ("\n" if ok_ids else ""), encoding="utf-8")
    summary = {
        "schema": "coflow_root_manifest_v0.4",
        "n_total": len(rows),
        "n_ok": len(ok_ids),
        "n_fail": len(rows) - len(ok_ids),
        "ok_ids_file": "coflow_ok_ids.txt",
        "manifest_jsonl": "coflow_train_manifest.jsonl",
    }
    (root / "coflow_train_manifest_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _build_one(
    sample_dir: str,
    output_root: str,
    anchor_cfg: dict | None,
    seed_source: str,
    seed: int,
    seed_max_attempts: int,
    seed_uff_opt: bool,
    seed_n_confs: int,
    seed_prune_rms_thresh: float,
    seed_max_ff_iters: int,
    seed_energy_window: float,
    seed_topk_project: int,
    proj_n_random: int,
    proj_refine_steps: int,
    inter_mode: str,
    overwrite: bool = False,
) -> Dict[str, Any]:
    _disable_rdkit_logging()
    files = locate_apo2mol_files(sample_dir)
    out_dir = Path(output_root) / files.complex_id
    out_dir.mkdir(parents=True, exist_ok=True)
    graph_path = out_dir / "graph.pt"
    if graph_path.exists() and not overwrite:
        qc_path = out_dir / "qc.json"
        qc = json.loads(qc_path.read_text(encoding="utf-8")) if qc_path.exists() else {"ok": True, "code": "EXISTS"}
        return {"meta": {"complex_id": files.complex_id, "skipped_existing": True}, "qc": qc}

    meta: Dict[str, Any] = {
        "complex_id": files.complex_id,
        "graph_version": GRAPH_VERSION,
        "dataset": "Apo2Mol",
        "model_family": "CoFlowDock",
        "input_mode": "apo_full_protein",
        "input_protein_pdb": str(files.apo_prot),
        "target_holo_protein_pdb": str(files.holo_prot),
        "input_ligand_sdf_original_holo_frame": str(files.ligand_sdf),
        "input_ligand_sdf": "",
        "interaction_protein_pdb": "",
        "apo_pocket10_pdb": str(files.apo_pocket10) if files.apo_pocket10 else "",
        "holo_pocket10_pdb": str(files.holo_pocket10) if files.holo_pocket10 else "",
        "anchor_method": "pocketanchor",
    }
    qc: Dict[str, Any] = {
        "ok": False,
        "code": "UNKNOWN",
        "message": "",
        "n_res": 0,
        "n_atom": 0,
        "n_anchor": 0,
        "has_3d_conformer": False,
        "proj_rmsd": None,
        "rigid_only_rmsd": None,
        "coflow_apo2mol": True,
    }
    coflow_quality_failures: list[str] = []

    try:
        prot = build_protein_residue_graph(str(files.apo_prot))
        n_res = len(prot["prot_res_ids"])
        qc["n_res"] = int(n_res)

        mol_holo = read_ligand_sdf(str(files.ligand_sdf))
        alignment_sidecar, bridge_sidecar, coflow_qc, mol_crystal_apo = build_apo_holo_sidecars(
            files=files,
            apo_graph_res_ids=prot["prot_res_ids"],
            ligand_mol_holo=mol_holo,
        )
        qc.update({f"coflow_{k}": v for k, v in coflow_qc.items() if k not in {"ok", "schema"}})

        # Legacy sidecar builders expect a ligand SDF path and, for PLIP-style
        # interaction labels, a protein PDB path in the same apo-aligned frame.
        # These files are training/cache labels only; inference forward must use
        # apo protein + generated ligand state and must not read these targets.
        lig_holo_apo_sdf = out_dir / "coflow_ligand_holo_apo.sdf"
        holo_aligned_pdb = out_dir / "coflow_holo_prot_aligned_apo_frame.pdb"
        _write_ligand_sdf_with_coords(
            Path(files.ligand_sdf),
            _np_view(bridge_sidecar.get("ligand_holo_pos_apo", np.zeros((0, 3), dtype=np.float32))),
            lig_holo_apo_sdf,
        )
        _transform_pdb_coords(
            Path(files.holo_prot),
            _np_view(alignment_sidecar.get("holo_to_apo_R", np.eye(3, dtype=np.float32))),
            _np_view(alignment_sidecar.get("holo_to_apo_t", np.zeros(3, dtype=np.float32))),
            holo_aligned_pdb,
        )
        meta["input_ligand_sdf"] = str(lig_holo_apo_sdf)
        meta["interaction_protein_pdb"] = str(holo_aligned_pdb)
        meta["coflow_legacy_inputs_prepared"] = True

        lig = build_ligand_graph(mol_crystal_apo)
        qc["has_3d_conformer"] = True
        n_atom = int(lig["lig_atom_feat"].shape[0])
        qc["n_atom"] = int(n_atom)

        mol_seed, seed_meta = choose_seed_mol(
            mol_crystal_apo,
            seed_source=seed_source,
            seed=seed,
            max_attempts=seed_max_attempts,
            use_uff_opt=seed_uff_opt,
            seed_n_confs=seed_n_confs,
            seed_prune_rms_thresh=seed_prune_rms_thresh,
            seed_max_ff_iters=seed_max_ff_iters,
            seed_energy_window=seed_energy_window,
            seed_topk_project=seed_topk_project,
        )
        conf = mol_seed.GetConformer()
        lig["lig_atom_pos_seed"] = np.asarray(
            [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(mol_seed.GetNumAtoms())],
            dtype=np.float32,
        )
        bridge_sidecar = enrich_bridge_sidecar_with_ligand_dof(
            bridge_sidecar,
            lig,
            seed_pos=lig.get("lig_atom_pos_seed", None),
        )
        rot_arr = _np_view(lig.get("rotatable_bonds", np.zeros((0, 2), dtype=np.int64)))
        n_rotatable_bonds = int(rot_arr.reshape(-1, 2).shape[0]) if rot_arr.size and rot_arr.size % 2 == 0 else 0
        _update_bridge_qc(coflow_qc, bridge_sidecar, n_rotatable_bonds)
        coflow_quality_failures = _coflow_quality_failures(coflow_qc)
        _set_coflow_qc_status(coflow_qc, coflow_quality_failures)
        qc.update({f"coflow_{k}": v for k, v in coflow_qc.items() if k not in {"ok", "schema"}})

        proj = project_crystal_to_reachable(
            mol_seed=mol_seed,
            mol_crystal=mol_crystal_apo,
            torsion_groups=lig.get("torsion_groups", None),
            torsion_bonds=lig.get("rotatable_bonds", None),
            n_random=proj_n_random,
            refine_steps=proj_refine_steps,
            rng_seed=seed,
        )
        lig["lig_atom_pos_proj"] = proj["coords_proj"]
        lig["proj_torsion_angles_deg"] = proj["torsion_angles_deg"]
        lig["proj_rigid_R"] = proj["rigid_R"]
        lig["proj_rigid_t"] = proj["rigid_t"]
        lig["torsion_groups"] = proj["torsion_groups"]
        lig["rotatable_bonds"] = proj["rotatable_bonds"]
        if proj.get("torsion_groups_meta", None) is not None:
            lig["torsion_groups_meta"] = proj["torsion_groups_meta"]
        qc["proj_rmsd"] = float(proj["rmsd"])
        qc["rigid_only_rmsd"] = float(proj["rigid_only_rmsd"])
        # v0.4 decoy-template metrics: the projected RDKit/reachable conformer
        # is a better online-decoy starting point than the raw seed, but holo
        # endpoint remains the hard ligand target.
        holo_pos_np = _np_view(bridge_sidecar.get("ligand_holo_pos_apo", np.zeros((0, 3), dtype=np.float32))).astype(np.float32)
        proj_pos_np = np.asarray(proj.get("coords_proj", np.zeros_like(holo_pos_np)), dtype=np.float32)
        if proj_pos_np.shape == holo_pos_np.shape and proj_pos_np.size:
            ligand_matched_to_holo_rmsd = float(np.sqrt(np.mean(np.sum((proj_pos_np - holo_pos_np) ** 2, axis=-1))))
        else:
            ligand_matched_to_holo_rmsd = float("inf")
        bridge_sidecar["ligand_matched_seed_pos"] = np.asarray(lig.get("lig_atom_pos_seed", np.zeros_like(proj_pos_np)), dtype=np.float32)
        bridge_sidecar["ligand_projected_pos"] = proj_pos_np.astype(np.float32)
        bridge_sidecar["ligand_online_decoy_template_pos"] = proj_pos_np.astype(np.float32)
        bridge_sidecar["ligand_matched_to_holo_rmsd"] = np.asarray([ligand_matched_to_holo_rmsd], dtype=np.float32)
        bridge_sidecar["ligand_projection_rmsd"] = np.asarray([float(proj["rmsd"])], dtype=np.float32)
        bridge_sidecar["ligand_rigid_only_rmsd"] = np.asarray([float(proj["rigid_only_rmsd"])], dtype=np.float32)
        coflow_qc["ligand_matched_to_holo_rmsd"] = ligand_matched_to_holo_rmsd
        coflow_qc["ligand_path_endpoint_rmsd"] = float(_scalar0(bridge_sidecar.get("ligand_path_endpoint_rmsd", 0.0), 0.0))
        coflow_qc["ligand_path_trust_score"] = float(_scalar0(bridge_sidecar.get("ligand_path_trust_score", 0.0), 0.0))
        coflow_qc["ligand_atom_path_hard_label_ok"] = int(_scalar0(bridge_sidecar.get("ligand_atom_path_hard_label_ok", 0), 0.0))

        cfg = AnchorConfig(**(anchor_cfg or {}))
        anchor_pos, anchor_feat, anchor_stats = build_anchors_from_pdb(files.apo_prot, cfg=cfg)
        meta["anchor_stats"] = anchor_stats
        qc["n_anchor"] = int(anchor_pos.shape[0])

        mapping_sidecar = _build_mapping_sidecar(alignment_sidecar, coflow_qc)
        decoy_template = _build_decoy_template_sidecar(alignment_sidecar, bridge_sidecar, lig, proj)
        global_anchor_sidecar = _build_global_anchor_sidecar(anchor_pos, anchor_feat, bridge_sidecar)
        loss_mask_sidecar = _build_loss_mask_sidecar(coflow_qc, bridge_sidecar)
        qc.update({f"coflow_{k}": v for k, v in coflow_qc.items() if k not in {"ok", "schema"}})

        graph: Dict[str, Any] = {}
        graph.update(prot)
        graph.update(lig)
        graph["anchor_pos"] = anchor_pos
        graph["anchor_feat"] = anchor_feat
        graph.update(build_inter_topology(n_atom=n_atom, n_res=n_res, n_anchor=int(anchor_pos.shape[0]), mode=inter_mode))
        graph.update(build_anchor_res_mapping(anchor_pos, prot["prot_res_pos"]))
        graph["coflow_is_apo2mol"] = np.asarray([1], dtype=np.uint8)
        graph["coflow_case_type_id"] = alignment_sidecar["case_type_id"]

        save_graph(graph, graph_path)
        meta["graph_file"] = "graph.pt"
        meta["seed"] = seed_meta
        meta["projection"] = {"n_random": int(proj_n_random), "refine_steps": int(proj_refine_steps), "rng_seed": int(seed)}
        meta["inter_topology"] = {"mode": str(inter_mode).lower().strip()}

        _save_pt(alignment_sidecar, out_dir / "coflow_alignment_sidecar.pt")
        _save_pt(bridge_sidecar, out_dir / "coflow_bridge_sidecar.pt")
        _save_pt(mapping_sidecar, out_dir / "coflow_mapping_sidecar.pt")
        _save_pt(decoy_template, out_dir / "coflow_decoy_template.pt")
        _save_pt(global_anchor_sidecar, out_dir / "coflow_global_anchor_sidecar.pt")
        _save_pt(loss_mask_sidecar, out_dir / "coflow_loss_mask.pt")
        (out_dir / "coflow_apo2mol_qc.json").write_text(json_dumps_safe(coflow_qc), encoding="utf-8")

        # Keep graph-level QC separate from CoFlow target QC.  Samples with a
        # weak/unsupported CoFlow bridge should still be usable for legacy
        # losses; coflow_loss_mask.pt disables their CoFlow losses explicitly.
        qc["ok"] = True
        qc["code"] = "OK"
        qc["message"] = ""
        qc["coflow_ok"] = bool(coflow_qc.get("ok", False))
        qc["coflow_code"] = str(coflow_qc.get("code", ""))
        qc["coflow_message"] = str(coflow_qc.get("message", ""))
        qc["coflow_quality_failures"] = list(coflow_qc.get("quality_failures", []))
    except Exception as e:
        qc["ok"] = False
        qc["code"] = qc.get("code") or "UNKNOWN"
        qc["message"] = f"{type(e).__name__}: {e}"
        meta["traceback"] = traceback.format_exc(limit=30)

    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "qc.json").write_text(json.dumps(qc, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"meta": meta, "qc": qc}


def parse_args():
    ap = argparse.ArgumentParser(description="Build CoFlowDock cache directly from raw Apo2Mol data_folder.")
    ap.add_argument("--input_root", required=True, help="Apo2Mol data_folder or its parent containing data_folder.")
    ap.add_argument("--output_root", required=True, help="Output cache root.")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--id_list", type=str, default="", help="Optional newline-separated complex ids to build. If set, samples are processed in this file order.")
    ap.add_argument("--n_jobs", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed_source", choices=["etkdg", "input", "fallback"], default="etkdg")
    ap.add_argument("--seed_max_attempts", type=int, default=50)
    ap.add_argument("--seed_uff_opt", action="store_true")
    ap.add_argument("--seed_n_confs", type=int, default=0)
    ap.add_argument("--seed_prune_rms_thresh", type=float, default=0.35)
    ap.add_argument("--seed_max_ff_iters", type=int, default=200)
    ap.add_argument("--seed_energy_window", type=float, default=15.0)
    ap.add_argument("--seed_topk_project", type=int, default=6)
    ap.add_argument("--proj_n_random", type=int, default=64)
    ap.add_argument("--proj_refine_steps", type=int, default=15)
    ap.add_argument("--inter_mode", choices=["implicit", "explicit"], default="implicit")
    ap.add_argument("--anchor_max", type=int, default=512)
    ap.add_argument("--anchor_min", type=int, default=128)
    ap.add_argument("--anchor_grid_spacing", type=float, default=2.5)
    ap.add_argument("--anchor_threshold", type=float, default=7.0)
    ap.add_argument("--anchor_dist_min", type=float, default=2.0)
    ap.add_argument("--anchor_dist_max", type=float, default=12.0)
    ap.add_argument("--anchor_bbox_margin", type=float, default=6.0)
    ap.add_argument("--anchor_local_atom_radius", type=float, default=6.0)
    ap.add_argument("--allow_failures", type=int, default=0, choices=[0, 1], help="Exit 0 when per-sample failures stay within the configured thresholds.")
    ap.add_argument("--max_fail_frac", type=float, default=0.02, help="Maximum failed-sample fraction allowed when --allow_failures=1. Use 1.0 to disable the fraction cap.")
    ap.add_argument("--max_fail_n", type=int, default=0, help="Maximum failed-sample count allowed when --allow_failures=1. 0 disables the absolute cap.")
    ap.add_argument("--progress_every", type=int, default=100, help="Print compact progress every N completed samples. 0 disables periodic progress.")
    ap.add_argument("--verbose_success", type=int, default=0, choices=[0, 1], help="Print one line for every successful sample. Failures are always printed.")
    return ap.parse_args()


def main():
    args = parse_args()
    _disable_rdkit_logging()
    sample_dirs = iter_apo2mol_sample_dirs(args.input_root)
    missing_ids: list[str] = []
    if str(args.id_list).strip():
        wanted = [ln.strip() for ln in Path(args.id_list).read_text(encoding="utf-8").splitlines() if ln.strip()]
        by_name = {Path(d).name: d for d in sample_dirs}
        sample_dirs = []
        for cid in wanted:
            d = by_name.get(cid)
            if d is None:
                missing_ids.append(cid)
            else:
                sample_dirs.append(d)
    if args.limit and args.limit > 0:
        sample_dirs = sample_dirs[: args.limit]
    Path(args.output_root).mkdir(parents=True, exist_ok=True)
    total = len(sample_dirs)
    anchor_cfg = {
        "max_anchors": int(args.anchor_max),
        "min_anchors": int(args.anchor_min),
        "grid_spacing": float(args.anchor_grid_spacing),
        "anchor_threshold": float(args.anchor_threshold),
        "dist_min": float(args.anchor_dist_min),
        "dist_max": float(args.anchor_dist_max),
        "bbox_margin": float(args.anchor_bbox_margin),
        "local_atom_radius": float(args.anchor_local_atom_radius),
    }
    t0 = time.time()
    results = []
    print(
        "[BASE] start "
        f"input_root={Path(args.input_root).expanduser()} "
        f"output_root={Path(args.output_root).expanduser()} "
        f"total={total} n_jobs={int(args.n_jobs)} overwrite={bool(args.overwrite)} "
        f"id_list={str(args.id_list) if str(args.id_list).strip() else 'none'} "
        f"missing_ids={len(missing_ids)} "
        f"allow_failures={int(args.allow_failures)} "
        f"max_fail_frac={float(args.max_fail_frac):.4f} max_fail_n={int(args.max_fail_n)}",
        flush=True,
    )
    if args.n_jobs <= 1:
        for d in sample_dirs:
            r = _build_one(
                str(d), args.output_root, anchor_cfg, args.seed_source, args.seed,
                args.seed_max_attempts, args.seed_uff_opt, args.seed_n_confs,
                args.seed_prune_rms_thresh, args.seed_max_ff_iters, args.seed_energy_window,
                args.seed_topk_project, args.proj_n_random, args.proj_refine_steps,
                args.inter_mode, args.overwrite,
            )
            cid = r["meta"].get("complex_id", Path(d).name)
            is_ok = bool(r["qc"].get("ok", False))
            code = r["qc"].get("code")
            msg = r["qc"].get("message", "")
            results.append((cid, is_ok, code, msg))
            if (not is_ok) or int(args.verbose_success):
                level = "OK" if is_ok else "FAIL"
                print(f"[BASE][{level}] {cid} code={code} msg={msg}", flush=True)
            done = len(results)
            if _should_print_progress(done, total, int(args.progress_every)):
                ok_now = sum(1 for _, b, _, _ in results if b)
                _print_progress(done, total, ok_now, done - ok_now, t0)
    else:
        with ProcessPoolExecutor(max_workers=args.n_jobs) as ex:
            futs = [
                ex.submit(
                    _build_one,
                    str(d), args.output_root, anchor_cfg, args.seed_source, args.seed,
                    args.seed_max_attempts, args.seed_uff_opt, args.seed_n_confs,
                    args.seed_prune_rms_thresh, args.seed_max_ff_iters, args.seed_energy_window,
                    args.seed_topk_project, args.proj_n_random, args.proj_refine_steps,
                    args.inter_mode, args.overwrite,
                )
                for d in sample_dirs
            ]
            for fut in as_completed(futs):
                r = fut.result()
                cid = r["meta"].get("complex_id", "unknown")
                is_ok = bool(r["qc"].get("ok", False))
                code = r["qc"].get("code")
                msg = r["qc"].get("message", "")
                results.append((cid, is_ok, code, msg))
                if (not is_ok) or int(args.verbose_success):
                    level = "OK" if is_ok else "FAIL"
                    print(f"[BASE][{level}] {cid} code={code} msg={msg}", flush=True)
                done = len(results)
                if _should_print_progress(done, total, int(args.progress_every)):
                    ok_now = sum(1 for _, b, _, _ in results if b)
                    _print_progress(done, total, ok_now, done - ok_now, t0)
    ok = sum(1 for _, b, _, _ in results if b)
    n_fail = len(results) - ok
    policy_ok, policy_reason = _failure_policy_ok(
        n_fail,
        len(results),
        int(args.allow_failures),
        float(args.max_fail_frac),
        int(args.max_fail_n),
    )
    summary = {
        "input_root": str(Path(args.input_root).expanduser()),
        "output_root": str(Path(args.output_root).expanduser()),
        "id_list": str(args.id_list) if str(args.id_list).strip() else "",
        "missing_ids": missing_ids[:100],
        "n_missing_ids": len(missing_ids),
        "n_total": len(results),
        "n_ok": ok,
        "n_fail": n_fail,
        "fail_frac": n_fail / max(1, len(results)),
        "allow_failures": int(args.allow_failures),
        "max_fail_frac": float(args.max_fail_frac),
        "max_fail_n": int(args.max_fail_n),
        "failure_policy_ok": bool(policy_ok),
        "failure_policy_reason": policy_reason,
        "elapsed_sec": time.time() - t0,
        "fails": [{"id": cid, "code": code, "message": msg} for cid, b, code, msg in results if not b],
    }
    (Path(args.output_root) / "coflow_apo2mol_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    try:
        _write_root_manifests(args.output_root)
    except Exception as e:
        summary["manifest_error"] = f"{type(e).__name__}: {e}"
    print(
        "[BASE] done "
        f"ok={ok}/{len(results)} fail={n_fail} fail_frac={summary['fail_frac']:.2%} "
        f"elapsed={_fmt_duration(float(summary['elapsed_sec']))} "
        f"policy_ok={bool(policy_ok)} reason={policy_reason}",
        flush=True,
    )
    if n_fail:
        for item in summary["fails"][:20]:
            print(
                f"[BASE][SKIP] {item['id']} code={item['code']} msg={item['message']}",
                flush=True,
            )
        if n_fail > 20:
            print(f"[BASE][SKIP] ... {n_fail - 20} more failures omitted; see coflow_apo2mol_summary.json", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if not policy_ok:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
