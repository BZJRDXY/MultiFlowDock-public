#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit the raw -> prepared -> full-PT pipeline against current training goals.

This is a read-only diagnostic script.  It is intentionally stricter than a
generic file-count checker: it loads cached samples through the same
CacheGraphDataset/collate_packed path used by training, then reports whether
each supervised degree of freedom has real non-default signal.

The current model's learnable targets are grouped as:
  - ligand rigid-body and torsion FM targets
  - RDKit hard/refine torsion sidecar targets
  - CoFlow online-decoy ligand/protein endpoint targets
  - full-residue protein frame translation/rotation targets
  - side-chain chi topology and v05 chi supervision targets
  - ColdBridge protein-ligand path / pair-distance constraints
  - mechanism-region, pocket/entry anchor, interaction, energy, and ESM streams

The script also audits the upstream raw and prepared directories so the final
recommendation can say whether to reuse PT, rebuild only v05 sidecars, rebuild
all sidecars, or go back to raw/prepared data processing.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

try:
    import torch
except Exception:  # pragma: no cover - allows --help in lightweight shells
    torch = None  # type: ignore[assignment]

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from multiflowdock.data import CacheGraphDataset, collate_packed  # noqa: E402
    _DATA_IMPORT_ERROR = ""
except Exception as e:  # pragma: no cover - allows --help without torch stack
    CacheGraphDataset = None  # type: ignore[assignment]
    collate_packed = None  # type: ignore[assignment]
    _DATA_IMPORT_ERROR = f"{type(e).__name__}: {e}"

try:
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
except Exception:  # pragma: no cover - server env may be missing RDKit
    Chem = None
    rdMolDescriptors = None

try:
    from multiflowdock.io import read_ligand_sdf as robust_read_ligand_sdf
except Exception:  # pragma: no cover
    robust_read_ligand_sdf = None


TRAIN_REQUIRED_SIDECARS = (
    "protein_esm_sidecar.pt",
    "protein_atom_static.pt",
    "energy_sidecar.pt",
    "rdkit_torsion_sidecar.pt",
    "protein_flex_topology_sidecar.pt",
    "interaction_sidecar.pt",
)

COFLOW_CORE_SIDECARS = (
    "coflow_alignment_sidecar.pt",
    "coflow_bridge_sidecar.pt",
)

COFLOW_V04_EXTRA_SIDECARS = (
    "coflow_mapping_sidecar.pt",
    "coflow_decoy_template.pt",
    "coflow_global_anchor_sidecar.pt",
    "coflow_loss_mask.pt",
)

COFLOW_V05_SIDECARS = (
    "coflow_flex_endpoint_sidecar.pt",
    "coflow_region_mechanism_sidecar.pt",
    "coflow_path_probe_sidecar.pt",
)

ALL_TRAIN_SIDECARS = (
    TRAIN_REQUIRED_SIDECARS
    + COFLOW_CORE_SIDECARS
    + COFLOW_V04_EXTRA_SIDECARS
    + COFLOW_V05_SIDECARS
)

CASE_TYPE_NAMES = {
    0: "near_rigid_or_small_local",
    1: "sidechain_or_local_induced_fit",
    2: "local_pocket_breathing",
    3: "pocket_gate_or_loop_like",
    4: "hinge_or_coupled_region",
    5: "large_domain_like",
    6: "global_or_noisy",
    7: "unsupported",
}


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return {}


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _finite_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def _tensor(x: Any) -> torch.Tensor | None:
    if torch.is_tensor(x):
        return x
    try:
        return torch.as_tensor(x)
    except Exception:
        return None


def _numel(x: Any) -> int:
    t = _tensor(x)
    return int(t.numel()) if t is not None else 0


def _sum_abs(x: Any) -> float:
    t = _tensor(x)
    if t is None or t.numel() <= 0:
        return 0.0
    try:
        return float(t.to(torch.float32).abs().sum().item())
    except Exception:
        return 0.0


def _bool_sum(x: Any) -> int:
    t = _tensor(x)
    if t is None or t.numel() <= 0:
        return 0
    try:
        return int(t.bool().long().sum().item())
    except Exception:
        return 0


def _normalize_long_2d(x: Any, width: int) -> torch.Tensor:
    t = _tensor(x)
    if t is None or t.numel() <= 0:
        return torch.zeros((0, width), dtype=torch.long)
    t = t.to(torch.long)
    if t.ndim == 2 and int(t.shape[-1]) == width:
        return t.contiguous()
    if t.ndim == 2 and int(t.shape[0]) == width:
        return t.t().contiguous()
    if int(t.numel()) % width != 0:
        return torch.zeros((0, width), dtype=torch.long)
    return t.reshape(-1, width).contiguous()


def _torsion_key_from_rows(rot_row: torch.Tensor, quad_row: torch.Tensor) -> tuple[tuple[int, int], tuple[int, int, int, int]] | None:
    """Same schema key semantics as trainer fullpose RDKit repair."""
    try:
        r = [int(x) for x in rot_row.detach().cpu().view(-1).tolist()]
        q = [int(x) for x in quad_row.detach().cpu().view(-1).tolist()]
    except Exception:
        return None
    if len(r) != 2 or len(q) != 4:
        return None
    if r[0] < 0 or r[1] < 0 or any(x < 0 for x in q):
        return None
    bond = tuple(sorted((int(r[0]), int(r[1]))))
    q1 = tuple(int(x) for x in q)
    q2 = tuple(reversed(q1))
    return bond, min(q1, q2)


def _rdkit_training_effective_counts(b: Any) -> dict[str, Any]:
    """Estimate RDKit validity as the current fullpose repair branch sees it.

    ``sidecar_rdkit_alignment_ok`` is intentionally not enough: the formal
    c_rdkit_torsion_fullpose_repair path aligns by canonical bond+quad keys and
    can be valid even when the old exact-index alignment flag is false.
    """
    rot = _normalize_long_2d(getattr(b, "rotatable_bonds", None), 2)
    quad = _normalize_long_2d(getattr(b, "torsion_dihedral_quads", None), 4)
    T = int(rot.shape[0])
    if int(quad.shape[0]) != T:
        quad = torch.full((T, 4), -1, dtype=torch.long)
    out = {
        "graph_torsion_n": T,
        "sidecar_torsion_n": 0,
        "schema_matched_torsion_n": 0,
        "training_valid_torsion_n": 0,
        "training_nonzero_torsion_n": 0,
        "unmatched_graph_torsion_n": T,
        "unmatched_sidecar_torsion_n": 0,
        "canonical_match_ok": 0,
    }
    if T <= 0:
        out["unmatched_graph_torsion_n"] = 0
        return out

    side_rot_list = getattr(b, "sidecar_rdkit_schema_rotatable_bonds", None)
    side_quad_list = getattr(b, "sidecar_rdkit_schema_torsion_dihedral_quads", None)
    theta_c_list = getattr(b, "sidecar_rdkit_theta_crystal", None)
    theta_c_valid_list = getattr(b, "sidecar_rdkit_theta_crystal_valid", None)
    theta_pool_list = getattr(b, "sidecar_rdkit_theta_pool", None)
    theta_valid_list = getattr(b, "sidecar_rdkit_theta_valid_mask", None)
    if not isinstance(side_rot_list, list) or not side_rot_list:
        return out
    side_rot = _normalize_long_2d(side_rot_list[0], 2)
    side_quad = _normalize_long_2d(side_quad_list[0] if isinstance(side_quad_list, list) and side_quad_list else None, 4)
    theta_c = _tensor(theta_c_list[0] if isinstance(theta_c_list, list) and theta_c_list else None)
    theta_pool = _tensor(theta_pool_list[0] if isinstance(theta_pool_list, list) and theta_pool_list else None)
    theta_c_valid = _tensor(theta_c_valid_list[0] if isinstance(theta_c_valid_list, list) and theta_c_valid_list else None)
    theta_valid = _tensor(theta_valid_list[0] if isinstance(theta_valid_list, list) and theta_valid_list else None)
    if int(side_quad.shape[0]) != int(side_rot.shape[0]):
        side_quad = torch.full((int(side_rot.shape[0]), 4), -1, dtype=torch.long)
    S = int(side_rot.shape[0])
    out["sidecar_torsion_n"] = S
    if S <= 0 or theta_c is None or theta_pool is None or theta_pool.ndim != 2:
        out["unmatched_sidecar_torsion_n"] = S
        return out
    K, Ts = int(theta_pool.shape[0]), int(theta_pool.shape[1])
    S = min(S, Ts, int(theta_c.numel()))
    out["sidecar_torsion_n"] = S
    if K <= 0 or S <= 0:
        out["unmatched_sidecar_torsion_n"] = max(0, int(side_rot.shape[0]))
        return out

    graph_keys: dict[tuple[tuple[int, int], tuple[int, int, int, int]], int] = {}
    for gi in range(T):
        key = _torsion_key_from_rows(rot[gi], quad[gi])
        if key is not None and key not in graph_keys:
            graph_keys[key] = gi
    side_keys: dict[tuple[tuple[int, int], tuple[int, int, int, int]], int] = {}
    for sj in range(S):
        key = _torsion_key_from_rows(side_rot[sj], side_quad[sj])
        if key is not None and key not in side_keys:
            side_keys[key] = sj
    pairs = [(gi, side_keys[key]) for key, gi in graph_keys.items() if key in side_keys]
    out["schema_matched_torsion_n"] = len(pairs)
    out["unmatched_graph_torsion_n"] = max(0, T - len({gi for gi, _ in pairs}))
    out["unmatched_sidecar_torsion_n"] = max(0, S - len({sj for _, sj in pairs}))
    out["canonical_match_ok"] = int(len(pairs) > 0)
    if not pairs:
        return out

    theta_c = theta_c.to(torch.float32).view(-1)
    theta_pool = theta_pool.to(torch.float32)
    valid_n = 0
    nonzero_n = 0
    eps = 1e-8
    for _, sj in pairs:
        if sj < 0 or sj >= S:
            continue
        v = torch.ones((K,), dtype=torch.bool)
        if theta_c_valid is not None and int(theta_c_valid.numel()) >= S:
            v = v & bool(theta_c_valid.view(-1)[sj].item())
        if theta_valid is not None and theta_valid.ndim == 2 and int(theta_valid.shape[0]) == K and int(theta_valid.shape[1]) >= S:
            v = v & theta_valid[:, sj].bool().view(-1)
        if bool(v.any()):
            valid_n += 1
            d = (theta_pool[:, sj] - theta_c[sj] + math.pi) % (2.0 * math.pi) - math.pi
            if bool((v & torch.isfinite(d) & (d.abs() > eps)).any()):
                nonzero_n += 1
    out["training_valid_torsion_n"] = valid_n
    out["training_nonzero_torsion_n"] = nonzero_n
    return out


def _mean(vals: Iterable[float]) -> float | None:
    xs = [float(v) for v in vals if math.isfinite(float(v))]
    return float(statistics.mean(xs)) if xs else None


def _pct(vals: Iterable[float], q: float) -> float | None:
    xs = sorted(float(v) for v in vals if math.isfinite(float(v)))
    if not xs:
        return None
    i = int(round((len(xs) - 1) * q))
    return xs[max(0, min(i, len(xs) - 1))]


def _dataset_family(path_or_name: Any) -> str:
    """Map prepared/cache roots to a coarse dataset family for union coverage.

    The full training command often uses a primary fullpt root plus one or more
    recovered roots for the same upstream prepared dataset.  Same-order
    prepared->cache comparison is still useful, but it can falsely warn when
    recovered IDs live in an extra cache root.  Family grouping keeps that
    distinction explicit.
    """
    s = str(path_or_name or "").lower()
    if "apobind" in s:
        return "apobind"
    if "apo2mol" in s or "apo2mo" in s:
        return "apo2mol"
    return Path(str(path_or_name or "")).name.lower()


def _frac(num: int, den: int) -> float | None:
    return float(num) / float(den) if den > 0 else None


def _flag_counter(rows: list[dict[str, Any]], key: str = "flags") -> dict[str, int]:
    c: Counter[str] = Counter()
    for r in rows:
        for f in str(r.get(key, "") or "").split(";"):
            f = f.strip()
            if f:
                c[f] += 1
    return dict(c)


def list_cache_dirs(root: Path) -> list[Path]:
    try:
        return sorted([p for p in root.iterdir() if p.is_dir() and (p / "graph.pt").exists()], key=lambda p: p.name)
    except Exception:
        return []


def sidecar_coverage(root: Path, dirs: list[Path]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    missing_examples: dict[str, list[str]] = {}
    unreadable_examples: dict[str, list[str]] = {}
    for name in ALL_TRAIN_SIDECARS:
        counts[name] = 0
        missing_examples[name] = []
        unreadable_examples[name] = []
    for d in dirs:
        for name in ALL_TRAIN_SIDECARS:
            p = d / name
            if not p.exists():
                if len(missing_examples[name]) < 20:
                    missing_examples[name].append(d.name)
                continue
            counts[name] += 1
            if name.endswith(".pt"):
                try:
                    obj = torch.load(p, map_location="cpu", weights_only=False)
                    if not isinstance(obj, dict):
                        if len(unreadable_examples[name]) < 20:
                            unreadable_examples[name].append(f"{d.name}:not_dict:{type(obj).__name__}")
                except Exception as e:
                    if len(unreadable_examples[name]) < 20:
                        unreadable_examples[name].append(f"{d.name}:{type(e).__name__}:{str(e)[:120]}")
    n = len(dirs)
    return {
        "n_graph_dirs": n,
        "counts": counts,
        "coverage_frac": {k: _frac(v, n) for k, v in counts.items()},
        "missing_examples": {k: v for k, v in missing_examples.items() if v},
        "unreadable_examples": {k: v for k, v in unreadable_examples.items() if v},
    }


def _list_from_file(path: Path) -> list[str]:
    try:
        return [x.strip() for x in path.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
    except Exception:
        return []


def audit_prepared_root(root: Path) -> dict[str, Any]:
    dirs = []
    try:
        dirs = sorted([p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")], key=lambda p: p.name)
    except Exception:
        pass
    valid_file = root / "valid_ids.txt"
    failed_file = root / "failed_ids.csv"
    manifest_file = root / "manifest.csv"
    summary_file = root / "processing_summary.json"
    valid_ids = set(_list_from_file(valid_file))
    n_three_files = 0
    n_nonempty = 0
    examples_missing: list[str] = []
    for d in dirs:
        expected = [d / "apo.pdb", d / "holo.pdb", d / "ligand.sdf"]
        if all(p.exists() for p in expected):
            n_three_files += 1
        if all(p.exists() and p.stat().st_size > 0 for p in expected):
            n_nonempty += 1
        elif len(examples_missing) < 20:
            miss = [p.name for p in expected if not p.exists() or p.stat().st_size <= 0]
            examples_missing.append(f"{d.name}:{','.join(miss)}")
    failed_n = 0
    failed_reason_counter: Counter[str] = Counter()
    if failed_file.exists():
        try:
            with failed_file.open("r", newline="", encoding="utf-8", errors="replace") as f:
                for row in csv.DictReader(f):
                    failed_n += 1
                    reason = str(row.get("reason", "") or "unknown").split(":")[0]
                    failed_reason_counter[reason] += 1
        except Exception:
            pass
    summary = _read_json(summary_file)
    return {
        "root": str(root),
        "exists": root.exists(),
        "n_dirs": len(dirs),
        "n_valid_ids": len(valid_ids),
        "n_manifest_exists": int(manifest_file.exists()),
        "n_processing_summary_exists": int(summary_file.exists()),
        "n_failed_rows": failed_n,
        "failed_reason_counter": dict(failed_reason_counter),
        "n_three_file_dirs": n_three_files,
        "n_nonempty_three_file_dirs": n_nonempty,
        "missing_file_examples": examples_missing,
        "summary": summary,
        "status": (
            "ok"
            if root.exists() and len(dirs) > 0 and n_three_files == len(dirs) and n_nonempty == len(dirs)
            else "check_prepared_outputs"
        ),
    }


def _pdb_basic(path: Path | None) -> dict[str, Any]:
    out = {"exists": bool(path and path.exists()), "atom_n": 0, "hetatm_n": 0, "ca_n": 0, "res_n": 0, "bad_coord_n": 0}
    if not path or not path.exists():
        return out
    residues = set()
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            rec = line[:6].strip()
            if rec not in {"ATOM", "HETATM"}:
                continue
            try:
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
                if not all(math.isfinite(v) for v in xyz):
                    raise ValueError
            except Exception:
                out["bad_coord_n"] += 1
                continue
            if rec == "ATOM":
                out["atom_n"] += 1
                atom = line[12:16].strip()
                chain = line[21].strip() or "_"
                resi = line[22:26].strip()
                icode = line[26].strip() or "_"
                resn = line[17:20].strip().upper()
                residues.add((chain, resi, icode, resn))
                if atom == "CA":
                    out["ca_n"] += 1
            else:
                out["hetatm_n"] += 1
    except Exception:
        out["bad_coord_n"] += 1
    out["res_n"] = len(residues)
    return out


def _ligand_basic(path: Path | None) -> dict[str, Any]:
    out = {
        "exists": bool(path and path.exists()),
        "training_read_ok": 0,
        "rdkit_ok": 0,
        "sanitize_ok": 0,
        "mol_n": 0,
        "atom_n": 0,
        "heavy_n": 0,
        "rot_bond_n": -1,
        "has_3d": 0,
        "bad_coord_n": 0,
        "error": "",
    }
    if not path or not path.exists():
        out["error"] = "missing"
        return out
    if Chem is None:
        out["error"] = "rdkit_import_failed"
        return out
    if robust_read_ligand_sdf is not None:
        try:
            robust_read_ligand_sdf(str(path))
            out["training_read_ok"] = 1
        except Exception as e:
            out["error"] = f"training_read_fail:{type(e).__name__}:{str(e)[:120]}"
    try:
        suppl = Chem.SDMolSupplier(str(path), sanitize=False, removeHs=False, strictParsing=False)
        mols = [m for m in suppl if m is not None]
        out["mol_n"] = len(mols)
        if not mols:
            out["error"] = "no_mol"
            return out
        mol = mols[0]
        out["rdkit_ok"] = 1
        try:
            Chem.SanitizeMol(mol)
            out["sanitize_ok"] = 1
        except Exception as e:
            if not out["error"]:
                out["error"] = f"sanitize_fail:{str(e)[:120]}"
        out["atom_n"] = int(mol.GetNumAtoms())
        out["heavy_n"] = int(sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() > 1))
        if rdMolDescriptors is not None:
            try:
                out["rot_bond_n"] = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
            except Exception:
                pass
        if mol.GetNumConformers() > 0:
            conf = mol.GetConformer()
            out["has_3d"] = 1 if conf.Is3D() else 0
            bad = 0
            for i in range(mol.GetNumAtoms()):
                p = conf.GetAtomPosition(i)
                if not (math.isfinite(p.x) and math.isfinite(p.y) and math.isfinite(p.z)):
                    bad += 1
            out["bad_coord_n"] = bad
        else:
            out["error"] = (out["error"] + ";no_conformer").strip(";")
    except Exception as e:
        out["error"] = f"read_fail:{type(e).__name__}:{str(e)[:120]}"
    return out


def _is_apo2mol_sample_dir(d: Path) -> bool:
    return (d / "receptor_apo_prot.pdb").exists() and (d / "receptor_holo_prot.pdb").exists() and len(list(d.glob("*.sdf"))) >= 1


def _find_apo2mol_samples(root: Path) -> list[Path]:
    if _is_apo2mol_sample_dir(root):
        return [root]
    if (root / "data_folder").is_dir():
        root = root / "data_folder"
    try:
        return sorted([p for p in root.iterdir() if p.is_dir() and _is_apo2mol_sample_dir(p)], key=lambda p: p.name)
    except Exception:
        return []


def _find_apobind_samples(root: Path) -> list[Path]:
    # APObind_v3 raw root may be /raw/apobind_v3 or /raw/apobind_v3/v2019-other-PL.
    if (root / "v2019-other-PL").is_dir():
        root = root / "v2019-other-PL"
    try:
        dirs = sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: p.name)
    except Exception:
        return []
    out = []
    for d in dirs:
        cid = d.name
        if (d / f"{cid}_apo_added.pdb").exists() or (d / f"{cid}_ligand.sdf").exists() or (d / f"{cid}_protein.pdb").exists():
            out.append(d)
    return out


def detect_raw_kind(root: Path) -> str:
    name = str(root).lower()
    if "apobind" in name:
        return "apobind_v3"
    if "apo2mo" in name or "apo2mol" in name:
        return "apo2mol"
    if _find_apo2mol_samples(root):
        return "apo2mol"
    if _find_apobind_samples(root):
        return "apobind_v3"
    return "unknown"


def _raw_sample_row(kind: str, sample_s: str) -> dict[str, Any]:
    d = Path(sample_s)
    if kind == "apo2mol":
        apo = d / "receptor_apo_prot.pdb"
        holo = d / "receptor_holo_prot.pdb"
        ligs = sorted(d.glob("*.sdf"))
        lig = ligs[0] if len(ligs) == 1 else None
        expected_flags = []
        if len(ligs) == 0:
            expected_flags.append("missing_ligand_sdf")
        elif len(ligs) > 1:
            expected_flags.append("multiple_ligand_sdf")
        if not (d / "receptor_apo_pocket10.pdb").exists():
            expected_flags.append("missing_apo_pocket10_optional")
        if not (d / "receptor_holo_pocket10.pdb").exists():
            expected_flags.append("missing_holo_pocket10_optional")
    elif kind == "apobind_v3":
        cid = d.name
        apo = d / f"{cid}_apo_added.pdb"
        holo = d / f"{cid}_protein_nowat.pdb"
        if not holo.exists():
            holo = d / f"{cid}_protein.pdb"
        lig = d / f"{cid}_ligand.sdf"
        expected_flags = []
        if not (d / f"{cid}_protein_nowat.pdb").exists():
            expected_flags.append("holo_nowat_missing_uses_raw_if_present")
    else:
        return {"sample_id": d.name, "raw_kind": kind, "flags": "unknown_raw_kind"}

    ps_a = _pdb_basic(apo)
    ps_h = _pdb_basic(holo)
    ls = _ligand_basic(lig)
    flags = list(expected_flags)
    if not ps_a["exists"]:
        flags.append("missing_apo")
    if not ps_h["exists"]:
        flags.append("missing_holo")
    if not ls["exists"]:
        flags.append("missing_ligand")
    if ps_a["atom_n"] <= 0:
        flags.append("apo_no_atoms")
    if ps_h["atom_n"] <= 0:
        flags.append("holo_no_atoms")
    if ps_a["bad_coord_n"] > 0 or ps_h["bad_coord_n"] > 0:
        flags.append("protein_bad_coords")
    if ls["training_read_ok"] != 1:
        flags.append("lig_training_read_fail")
    if ls["rdkit_ok"] != 1:
        flags.append("lig_rdkit_fail")
    if ls["heavy_n"] <= 0:
        flags.append("lig_no_heavy_atoms")
    if ls["has_3d"] != 1:
        flags.append("lig_no_3d")
    if ls["bad_coord_n"] > 0:
        flags.append("lig_bad_coords")
    return {
        "sample_id": d.name,
        "raw_kind": kind,
        "apo_atoms": ps_a["atom_n"],
        "holo_atoms": ps_h["atom_n"],
        "apo_res": ps_a["res_n"],
        "holo_res": ps_h["res_n"],
        "apo_ca": ps_a["ca_n"],
        "holo_ca": ps_h["ca_n"],
        "lig_atom_n": ls["atom_n"],
        "lig_heavy_n": ls["heavy_n"],
        "lig_rot_bond_n": ls["rot_bond_n"],
        "lig_training_read_ok": ls["training_read_ok"],
        "lig_rdkit_ok": ls["rdkit_ok"],
        "lig_sanitize_ok": ls["sanitize_ok"],
        "lig_has_3d": ls["has_3d"],
        "lig_error": ls["error"],
        "flags": ";".join(flags),
    }


def _raw_audit_chunk_worker(kind: str, sample_paths: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for sp in sample_paths:
        try:
            rows.append(_raw_sample_row(kind, sp))
        except Exception as e:
            errors.append(f"{Path(sp).name}:{type(e).__name__}:{str(e)[:200]}")
    return rows, errors


def audit_raw_root(root: Path, limit: int, seed: int, num_workers: int, chunk_size: int, progress_every: int) -> dict[str, Any]:
    kind = detect_raw_kind(root)
    if kind == "apo2mol":
        samples = _find_apo2mol_samples(root)
    elif kind == "apobind_v3":
        samples = _find_apobind_samples(root)
    else:
        samples = []
    total = len(samples)
    rng = random.Random(seed)
    if limit > 0 and len(samples) > limit:
        samples = rng.sample(samples, limit)
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    sample_paths = [str(p) for p in samples]
    workers = max(1, int(num_workers))
    chunks = _chunks(sample_paths, int(chunk_size))
    if workers <= 1 or len(chunks) <= 1:
        for i, sp in enumerate(sample_paths, 1):
            try:
                rows.append(_raw_sample_row(kind, sp))
            except Exception as e:
                errors.append(f"{Path(sp).name}:{type(e).__name__}:{str(e)[:200]}")
            if progress_every > 0 and (i % progress_every == 0 or i == len(sample_paths)):
                print(f"[RAW_AUDIT] {root.name} {i}/{len(sample_paths)} sampled kind={kind}", flush=True)
    else:
        max_workers = min(workers, len(chunks))
        done = 0
        print(
            f"[RAW_AUDIT] {root.name} parallel workers={max_workers} chunks={len(chunks)} "
            f"chunk_size={int(chunk_size)} samples={len(sample_paths)} kind={kind}",
            flush=True,
        )
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_raw_audit_chunk_worker, kind, ch) for ch in chunks]
            for fut in as_completed(futs):
                try:
                    rrows, errs = fut.result()
                    rows.extend(rrows)
                    errors.extend(errs)
                    done += len(rrows) + len(errs)
                except Exception as e:
                    errors.append(f"chunk_future:{type(e).__name__}:{str(e)[:300]}")
                if progress_every > 0 and (done % progress_every < int(chunk_size) or done >= len(sample_paths)):
                    print(f"[RAW_AUDIT] {root.name} {min(done, len(sample_paths))}/{len(sample_paths)} sampled kind={kind}", flush=True)
        rows.sort(key=lambda r: str(r.get("sample_id", "")))
    return {
        "root": str(root),
        "exists": root.exists(),
        "raw_kind": kind,
        "n_total_detected": total,
        "n_sampled": len(rows),
        "flag_counter": _flag_counter(rows),
        "ok_frac_sampled": _frac(sum(1 for r in rows if not r["flags"]), len(rows)),
        "lig_training_read_ok_frac": _frac(sum(1 for r in rows if int(r["lig_training_read_ok"]) == 1), len(rows)),
        "lig_3d_frac": _frac(sum(1 for r in rows if int(r["lig_has_3d"]) == 1), len(rows)),
        "rot_bond_mean": _mean([r["lig_rot_bond_n"] for r in rows if int(r["lig_rot_bond_n"]) >= 0]),
        "rot_bond_p95": _pct([r["lig_rot_bond_n"] for r in rows if int(r["lig_rot_bond_n"]) >= 0], 0.95),
        "examples_flagged": [r for r in rows if r["flags"]][:20],
        "load_errors": errors[:100],
        "rows": rows,
    }


def _direct_sidecar_signal(d: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ("coflow_flex_endpoint_sidecar.pt", "coflow_alignment_sidecar.pt", "coflow_bridge_sidecar.pt", "protein_flex_topology_sidecar.pt"):
        p = d / name
        if not p.exists():
            out[name] = {"exists": False}
            continue
        try:
            obj = torch.load(p, map_location="cpu", weights_only=False)
        except Exception as e:
            out[name] = {"exists": True, "load_error": f"{type(e).__name__}:{str(e)[:120]}"}
            continue
        if not isinstance(obj, dict):
            out[name] = {"exists": True, "type": type(obj).__name__}
            continue
        if name == "coflow_flex_endpoint_sidecar.pt":
            out[name] = {
                "exists": True,
                "n_valid_res": int(_tensor(obj.get("n_valid_res_frame_target", torch.zeros(1))).view(-1)[0].item()) if _tensor(obj.get("n_valid_res_frame_target", torch.zeros(1))) is not None else 0,
                "n_valid_chi": int(_tensor(obj.get("n_valid_flex_chi_target", torch.zeros(1))).view(-1)[0].item()) if _tensor(obj.get("n_valid_flex_chi_target", torch.zeros(1))) is not None else 0,
                "res_tr_abs": _sum_abs(obj.get("target_res_tr_by_res")),
                "res_rot_abs": _sum_abs(obj.get("target_res_rot_by_res")),
                "chi_valid_sum": _bool_sum(obj.get("chi_valid_by_flex_chi")),
                "chi_target_abs": _sum_abs(obj.get("target_chi_by_flex_chi")),
            }
        elif name == "coflow_alignment_sidecar.pt":
            cid_t = _tensor(obj.get("case_type_id", torch.tensor([-1])))
            cid = int(cid_t.view(-1)[0].item()) if cid_t is not None and cid_t.numel() > 0 else -1
            out[name] = {
                "exists": True,
                "case_type_id": cid,
                "case_type_name": str(obj.get("case_type_name", CASE_TYPE_NAMES.get(cid, ""))),
                "res_frame_valid": _bool_sum(obj.get("res_frame_valid")),
                "chi_valid_total": _bool_sum(obj.get("chi_valid")),
                "moving_res": _bool_sum(obj.get("moving_res_mask")),
                "pocket_res": _bool_sum(obj.get("pocket_mask")),
            }
        elif name == "coflow_bridge_sidecar.pt":
            out[name] = {
                "exists": True,
                "protein_path_abs": _sum_abs(obj.get("protein_res_pos_B0_to_B5")),
                "lig_torsion_valid": _bool_sum(obj.get("ligand_torsion_valid")),
                "cold_pair_n": int(_tensor(obj.get("cold_pair_index", torch.zeros((0, 2)))).shape[0]) if _tensor(obj.get("cold_pair_index", torch.zeros((0, 2)))) is not None else 0,
                "cold_pair_weight_sum": _sum_abs(obj.get("cold_pair_weight")),
                "path_valid": _bool_sum(obj.get("path_valid_mask_B0_to_B5")),
            }
        elif name == "protein_flex_topology_sidecar.pt":
            out[name] = {
                "exists": True,
                "chi_n": _numel(obj.get("prot_chi_init_deg", obj.get("chi_init_deg"))),
                "chi_valid": _bool_sum(obj.get("prot_chi_valid", obj.get("chi_valid"))),
                "flex_atom_n": _numel(obj.get("flex_atom_pos")),
            }
    return out


def _one_sample_metrics(root: Path, cid: str, ds: CacheGraphDataset) -> dict[str, Any]:
    idx = ds.ids.index(cid)
    item = ds[idx]
    b = collate_packed([item])
    d = root / cid
    qc = _read_json(d / "qc.json")
    coflow_qc = _read_json(d / "coflow_apo2mol_qc.json")
    g = item.graph
    direct = _direct_sidecar_signal(d)

    n_res = int(b.n_res.view(-1)[0].item()) if torch.is_tensor(b.n_res) and b.n_res.numel() else 0
    n_atom = int(b.n_atom.view(-1)[0].item()) if torch.is_tensor(b.n_atom) and b.n_atom.numel() else 0
    n_tor = int(b.rotatable_bonds.shape[0]) if torch.is_tensor(b.rotatable_bonds) else 0
    n_chi = int(b.chi_init_deg.numel()) if torch.is_tensor(b.chi_init_deg) else 0

    rdkit_alignment_ok = bool(torch.is_tensor(b.sidecar_rdkit_alignment_ok) and bool(b.sidecar_rdkit_alignment_ok.view(-1)[0].item()))
    rdkit_has_pool = bool(torch.is_tensor(b.sidecar_rdkit_has_pool) and bool(b.sidecar_rdkit_has_pool.view(-1)[0].item()))
    rdkit_n_confs = int(b.sidecar_rdkit_n_confs.view(-1)[0].item()) if torch.is_tensor(b.sidecar_rdkit_n_confs) and b.sidecar_rdkit_n_confs.numel() else 0
    rdkit_valid_t = 0
    if isinstance(b.sidecar_rdkit_theta_crystal_valid, list) and b.sidecar_rdkit_theta_crystal_valid:
        rdkit_valid_t = _bool_sum(b.sidecar_rdkit_theta_crystal_valid[0])
    rdkit_eff = _rdkit_training_effective_counts(b)

    frame_valid = _bool_sum(getattr(b, "coflow_v05_target_res_frame_valid_mask", None))
    res_tr = getattr(b, "coflow_v05_target_res_tr_by_res", None)
    res_rot = getattr(b, "coflow_v05_target_res_rot_by_res", None)
    res_tr_abs_sum = _sum_abs(res_tr)
    res_rot_abs_sum = _sum_abs(res_rot)
    res_tr_norm_mean = None
    res_tr_norm_p95 = None
    res_tr_norm_max = None
    res_rot_norm_mean = None
    res_rot_norm_p95 = None
    res_rot_norm_max = None
    if torch.is_tensor(res_tr) and res_tr.ndim == 2 and res_tr.shape[0] > 0:
        mask = getattr(b, "coflow_v05_target_res_frame_valid_mask", None)
        m = mask.bool().view(-1) if torch.is_tensor(mask) and mask.numel() == res_tr.shape[0] else torch.ones((res_tr.shape[0],), dtype=torch.bool)
        if bool(m.any()):
            vals = res_tr.to(torch.float32).norm(dim=-1)[m].detach().cpu().tolist()
            res_tr_norm_mean = _mean(vals)
            res_tr_norm_p95 = _pct(vals, 0.95)
            res_tr_norm_max = max(vals) if vals else None
    if torch.is_tensor(res_rot) and res_rot.ndim == 2 and res_rot.shape[0] > 0:
        mask = getattr(b, "coflow_v05_target_res_frame_valid_mask", None)
        m = mask.bool().view(-1) if torch.is_tensor(mask) and mask.numel() == res_rot.shape[0] else torch.ones((res_rot.shape[0],), dtype=torch.bool)
        if bool(m.any()):
            vals = res_rot.to(torch.float32).norm(dim=-1)[m].detach().cpu().tolist()
            res_rot_norm_mean = _mean(vals)
            res_rot_norm_p95 = _pct(vals, 0.95)
            res_rot_norm_max = max(vals) if vals else None

    chi_valid = _bool_sum(getattr(b, "coflow_v05_chi_valid_by_flex_chi", None))
    chi_weight_nonzero = int(_sum_abs(getattr(b, "coflow_v05_chi_loss_weight_by_flex_chi", None)) > 1e-8)
    chi_target_abs_sum = _sum_abs(getattr(b, "coflow_v05_target_chi_by_flex_chi", None))
    chi_topology_valid = _bool_sum(getattr(b, "chi_valid", None))

    cold_pair_n = int(getattr(b, "coflow_cold_pair_index").shape[0]) if torch.is_tensor(getattr(b, "coflow_cold_pair_index", None)) else 0
    cold_pair_weight_sum = _sum_abs(getattr(b, "coflow_cold_pair_weight", None))
    cold_atom_valid = _bool_sum(getattr(b, "coflow_cold_protein_atom_valid", None))
    cb_path_abs = _sum_abs(getattr(b, "coflow_protein_res_pos_B0_to_B5", None))
    cb_path_valid = _bool_sum(getattr(b, "coflow_path_valid_mask_B0_to_B5", None))
    lig_tor_valid = _bool_sum(getattr(b, "coflow_ligand_torsion_valid", None))
    lig_tor_path_abs = _sum_abs(getattr(b, "coflow_ligand_torsion_path", None))

    esm_dim = int(b.sidecar_esm_res_emb.shape[-1]) if torch.is_tensor(b.sidecar_esm_res_emb) and b.sidecar_esm_res_emb.ndim == 2 else 0
    energy_site_n = int(b.sidecar_prot_site_pos.shape[0]) if torch.is_tensor(b.sidecar_prot_site_pos) else 0
    energy_site_valid = _bool_sum(getattr(b, "sidecar_prot_site_valid", None))
    inter_pair_n = int(b.inter_pair_lig_atom_index.numel()) if torch.is_tensor(b.inter_pair_lig_atom_index) else 0
    inter_inst_n = int(b.inter_inst_type_id.numel()) if torch.is_tensor(b.inter_inst_type_id) else 0
    anchor_entry_pos = _bool_sum(getattr(b, "coflow_anchor_entry_label", None))
    anchor_label = _bool_sum(getattr(b, "coflow_anchor_label", None))
    region_nonzero = int(_sum_abs(getattr(b, "coflow_region_type_by_res", None)) > 0)
    tunnel_points_n = int(getattr(b, "coflow_tunnel_path_points").shape[1]) if torch.is_tensor(getattr(b, "coflow_tunnel_path_points", None)) and getattr(b, "coflow_tunnel_path_points").ndim >= 2 else 0

    case_id = -1
    if torch.is_tensor(getattr(b, "coflow_case_type_id", None)) and b.coflow_case_type_id.numel():
        case_id = int(b.coflow_case_type_id.view(-1)[0].item())
    case_name = str(coflow_qc.get("case_type_name", CASE_TYPE_NAMES.get(case_id, "")))

    flags: list[str] = []
    if n_atom <= 0 or n_res <= 0:
        flags.append("graph_empty")
    if n_tor > 0 and rdkit_valid_t <= 0:
        flags.append("lig_torsion_no_crystal_valid")
    if n_tor > 0 and int(rdkit_eff.get("training_valid_torsion_n", 0)) <= 0:
        flags.append("rdkit_training_no_valid_schema_match")
    elif n_tor > 0 and int(rdkit_eff.get("training_nonzero_torsion_n", 0)) <= 0:
        flags.append("rdkit_training_zero_delta")
    if n_tor > 0 and not rdkit_has_pool:
        flags.append("rdkit_no_pool")
    if frame_valid <= 0:
        flags.append("v05_no_frame_valid")
    if frame_valid > 0 and res_tr_abs_sum <= 1e-8:
        flags.append("v05_frame_zero_target")
    if n_chi > 0 and chi_topology_valid <= 0:
        flags.append("chi_topology_all_invalid")
    if n_chi > 0 and chi_valid <= 0:
        flags.append("v05_chi_valid_zero")
    if chi_valid > 0 and chi_target_abs_sum <= 1e-8:
        flags.append("v05_chi_zero_target")
    if cb_path_abs <= 1e-8:
        flags.append("coldbridge_protein_path_zero")
    if cb_path_valid <= 0:
        flags.append("coldbridge_path_valid_zero")
    if cold_pair_n <= 0 or cold_pair_weight_sum <= 0:
        flags.append("coldbridge_pair_missing")
    if case_id < 0:
        flags.append("case_type_missing")
    if esm_dim <= 0:
        flags.append("esm_missing")
    if energy_site_n <= 0 or energy_site_valid <= 0:
        flags.append("energy_sites_missing")
    if inter_pair_n <= 0:
        flags.append("interaction_pairs_empty")
    if anchor_entry_pos <= 0 and anchor_label <= 0:
        flags.append("anchor_entry_missing")
    if region_nonzero <= 0:
        flags.append("mechanism_region_empty")

    return {
        "root": str(root),
        "cache_root_name": root.name,
        "dataset_family": _dataset_family(root),
        "complex_id": cid,
        "qc_ok": bool(qc.get("ok", False)),
        "coflow_qc_ok": bool(coflow_qc.get("ok", False)),
        "coflow_qc_code": str(coflow_qc.get("code", "")),
        "n_atom": n_atom,
        "n_res": n_res,
        "n_torsion": n_tor,
        "n_chi_topology": n_chi,
        "chi_topology_valid": chi_topology_valid,
        "rdkit_alignment_ok": int(rdkit_alignment_ok),
        "rdkit_has_pool": int(rdkit_has_pool),
        "rdkit_n_confs": rdkit_n_confs,
        "rdkit_valid_torsions": rdkit_valid_t,
        "rdkit_schema_matched_torsions": int(rdkit_eff.get("schema_matched_torsion_n", 0)),
        "rdkit_training_valid_torsions": int(rdkit_eff.get("training_valid_torsion_n", 0)),
        "rdkit_training_nonzero_torsions": int(rdkit_eff.get("training_nonzero_torsion_n", 0)),
        "rdkit_unmatched_graph_torsions": int(rdkit_eff.get("unmatched_graph_torsion_n", 0)),
        "rdkit_unmatched_sidecar_torsions": int(rdkit_eff.get("unmatched_sidecar_torsion_n", 0)),
        "rdkit_canonical_match_ok": int(rdkit_eff.get("canonical_match_ok", 0)),
        "v05_present": _bool_sum(getattr(b, "coflow_v05_present", None)),
        "v05_frame_valid": frame_valid,
        "v05_res_tr_abs_sum": res_tr_abs_sum,
        "v05_res_rot_abs_sum": res_rot_abs_sum,
        "v05_res_tr_norm_mean": res_tr_norm_mean,
        "v05_res_tr_norm_p95": res_tr_norm_p95,
        "v05_res_tr_norm_max": res_tr_norm_max,
        "v05_res_rot_norm_mean": res_rot_norm_mean,
        "v05_res_rot_norm_p95": res_rot_norm_p95,
        "v05_res_rot_norm_max": res_rot_norm_max,
        "v05_chi_valid": chi_valid,
        "v05_chi_weight_nonzero": chi_weight_nonzero,
        "v05_chi_target_abs_sum": chi_target_abs_sum,
        "case_type_id": case_id,
        "case_type_name": case_name,
        "global_or_noisy": int(case_id == 6 or "global" in case_name.lower() or "noisy" in case_name.lower()),
        "coldbridge_path_abs_sum": cb_path_abs,
        "coldbridge_path_valid": cb_path_valid,
        "cold_pair_n": cold_pair_n,
        "cold_pair_weight_sum": cold_pair_weight_sum,
        "cold_atom_valid": cold_atom_valid,
        "coflow_lig_tor_valid": lig_tor_valid,
        "coflow_lig_tor_path_abs_sum": lig_tor_path_abs,
        "esm_dim": esm_dim,
        "energy_site_n": energy_site_n,
        "energy_site_valid": energy_site_valid,
        "interaction_pair_n": inter_pair_n,
        "interaction_inst_n": inter_inst_n,
        "mechanism_region_nonzero": region_nonzero,
        "anchor_entry_pos": anchor_entry_pos,
        "anchor_label": anchor_label,
        "tunnel_points_n": tunnel_points_n,
        "direct_sidecar_signal": direct,
        "flags": ";".join(flags),
    }


def _summarize_sample_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n <= 0:
        return {"n_sampled": 0}
    case_counter = Counter(str(r.get("case_type_id", -1)) for r in rows)
    case_summary: dict[str, dict[str, Any]] = {}
    for case_id in sorted(case_counter.keys(), key=lambda x: int(x) if str(x).lstrip("-").isdigit() else 999):
        cr = [r for r in rows if str(r.get("case_type_id", -1)) == str(case_id)]
        cn = len(cr)
        if cn <= 0:
            continue
        case_summary[str(case_id)] = {
            "name": CASE_TYPE_NAMES.get(int(case_id), "") if str(case_id).lstrip("-").isdigit() else "",
            "n": cn,
            "frac": _frac(cn, n),
            "res_tr_norm_mean": _mean([r.get("v05_res_tr_norm_mean", math.nan) for r in cr if r.get("v05_res_tr_norm_mean") is not None]),
            "res_tr_norm_p95_mean": _mean([r.get("v05_res_tr_norm_p95", math.nan) for r in cr if r.get("v05_res_tr_norm_p95") is not None]),
            "res_tr_norm_max_p95": _pct([r.get("v05_res_tr_norm_max", math.nan) for r in cr if r.get("v05_res_tr_norm_max") is not None], 0.95),
            "res_rot_norm_mean": _mean([r.get("v05_res_rot_norm_mean", math.nan) for r in cr if r.get("v05_res_rot_norm_mean") is not None]),
            "frame_supervision_frac": _frac(sum(1 for r in cr if int(r.get("v05_frame_valid", 0)) > 0 and float(r.get("v05_res_tr_abs_sum", 0)) > 1e-8), cn),
            "chi_supervision_frac": _frac(sum(1 for r in cr if int(r.get("v05_chi_valid", 0)) > 0), cn),
            "coldbridge_pair_frac": _frac(sum(1 for r in cr if int(r.get("cold_pair_n", 0)) > 0 and float(r.get("cold_pair_weight_sum", 0)) > 0), cn),
            "interaction_pair_frac": _frac(sum(1 for r in cr if int(r.get("interaction_pair_n", 0)) > 0), cn),
            "rdkit_training_valid_frac": _frac(sum(1 for r in cr if int(r.get("n_torsion", 0)) <= 0 or int(r.get("rdkit_training_valid_torsions", 0)) > 0), cn),
            "large_motion_mean_gt_2A_frac": _frac(sum(1 for r in cr if _finite_float(r.get("v05_res_tr_norm_mean", 0.0)) > 2.0), cn),
            "large_motion_mean_gt_5A_frac": _frac(sum(1 for r in cr if _finite_float(r.get("v05_res_tr_norm_mean", 0.0)) > 5.0), cn),
            "n_res_mean": _mean([r.get("n_res", 0) for r in cr]),
            "n_chi_mean": _mean([r.get("n_chi_topology", 0) for r in cr]),
        }
    return {
        "n_sampled": n,
        "flag_counter": _flag_counter(rows),
        "clean_frac": _frac(sum(1 for r in rows if not r.get("flags")), n),
        "coflow_qc_ok_frac": _frac(sum(1 for r in rows if r.get("coflow_qc_ok")), n),
        "torsion_nonempty_frac": _frac(sum(1 for r in rows if int(r.get("n_torsion", 0)) > 0), n),
        "rdkit_alignment_ok_frac": _frac(sum(1 for r in rows if int(r.get("rdkit_alignment_ok", 0)) == 1), n),
        "rdkit_has_pool_frac": _frac(sum(1 for r in rows if int(r.get("rdkit_has_pool", 0)) == 1), n),
        "rdkit_canonical_match_ok_frac": _frac(sum(1 for r in rows if int(r.get("rdkit_canonical_match_ok", 0)) == 1 or int(r.get("n_torsion", 0)) <= 0), n),
        "rdkit_training_valid_frac": _frac(sum(1 for r in rows if int(r.get("n_torsion", 0)) <= 0 or int(r.get("rdkit_training_valid_torsions", 0)) > 0), n),
        "rdkit_training_nonzero_frac": _frac(sum(1 for r in rows if int(r.get("n_torsion", 0)) <= 0 or int(r.get("rdkit_training_nonzero_torsions", 0)) > 0), n),
        "v05_present_frac": _frac(sum(1 for r in rows if int(r.get("v05_present", 0)) > 0), n),
        "frame_supervision_frac": _frac(sum(1 for r in rows if int(r.get("v05_frame_valid", 0)) > 0 and float(r.get("v05_res_tr_abs_sum", 0)) > 1e-8), n),
        "chi_topology_frac": _frac(sum(1 for r in rows if int(r.get("n_chi_topology", 0)) > 0), n),
        "chi_topology_valid_frac": _frac(sum(1 for r in rows if int(r.get("chi_topology_valid", 0)) > 0), n),
        "v05_chi_supervision_frac": _frac(sum(1 for r in rows if int(r.get("v05_chi_valid", 0)) > 0), n),
        "coldbridge_path_frac": _frac(sum(1 for r in rows if float(r.get("coldbridge_path_abs_sum", 0)) > 1e-8 and int(r.get("coldbridge_path_valid", 0)) > 0), n),
        "coldbridge_pair_frac": _frac(sum(1 for r in rows if int(r.get("cold_pair_n", 0)) > 0 and float(r.get("cold_pair_weight_sum", 0)) > 0), n),
        "esm_frac": _frac(sum(1 for r in rows if int(r.get("esm_dim", 0)) > 0), n),
        "energy_site_frac": _frac(sum(1 for r in rows if int(r.get("energy_site_valid", 0)) > 0), n),
        "interaction_pair_frac": _frac(sum(1 for r in rows if int(r.get("interaction_pair_n", 0)) > 0), n),
        "mechanism_region_frac": _frac(sum(1 for r in rows if int(r.get("mechanism_region_nonzero", 0)) > 0), n),
        "anchor_entry_frac": _frac(sum(1 for r in rows if int(r.get("anchor_entry_pos", 0)) > 0 or int(r.get("anchor_label", 0)) > 0), n),
        "global_or_noisy_frac": _frac(sum(1 for r in rows if int(r.get("global_or_noisy", 0)) > 0), n),
        "case_type_counter": dict(case_counter),
        "case_type_summary": case_summary,
        "n_res_mean": _mean([r.get("n_res", 0) for r in rows]),
        "n_atom_mean": _mean([r.get("n_atom", 0) for r in rows]),
        "n_torsion_mean": _mean([r.get("n_torsion", 0) for r in rows]),
        "rdkit_schema_matched_torsions_mean": _mean([r.get("rdkit_schema_matched_torsions", 0) for r in rows]),
        "rdkit_training_valid_torsions_mean": _mean([r.get("rdkit_training_valid_torsions", 0) for r in rows]),
        "rdkit_training_nonzero_torsions_mean": _mean([r.get("rdkit_training_nonzero_torsions", 0) for r in rows]),
        "n_chi_mean": _mean([r.get("n_chi_topology", 0) for r in rows]),
        "res_tr_norm_mean": _mean([r.get("v05_res_tr_norm_mean", math.nan) for r in rows if r.get("v05_res_tr_norm_mean") is not None]),
        "res_tr_norm_p95_mean": _mean([r.get("v05_res_tr_norm_p95", math.nan) for r in rows if r.get("v05_res_tr_norm_p95") is not None]),
        "res_tr_norm_max_p95": _pct([r.get("v05_res_tr_norm_max", math.nan) for r in rows if r.get("v05_res_tr_norm_max") is not None], 0.95),
        "res_rot_norm_mean": _mean([r.get("v05_res_rot_norm_mean", math.nan) for r in rows if r.get("v05_res_rot_norm_mean") is not None]),
        "large_motion_mean_gt_2A_frac": _frac(sum(1 for r in rows if _finite_float(r.get("v05_res_tr_norm_mean", 0.0)) > 2.0), n),
        "large_motion_mean_gt_5A_frac": _frac(sum(1 for r in rows if _finite_float(r.get("v05_res_tr_norm_mean", 0.0)) > 5.0), n),
        "res_tr_abs_p95": _pct([r.get("v05_res_tr_abs_sum", 0) for r in rows], 0.95),
        "chi_valid_mean": _mean([r.get("v05_chi_valid", 0) for r in rows]),
        "cold_pair_n_mean": _mean([r.get("cold_pair_n", 0) for r in rows]),
    }


def _chunks(xs: list[str], n: int) -> list[list[str]]:
    n = max(1, int(n))
    return [xs[i:i + n] for i in range(0, len(xs), n)]


def _cache_metric_chunk_worker(root_s: str, cids: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    """Load and collate a chunk of samples in a worker process."""
    root = Path(root_s)
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        ds = CacheGraphDataset(
            root,
            ids=list(cids),
            require_ok=True,
            sidecar_names=ALL_TRAIN_SIDECARS,
            optional_sidecar_names=[],
            strict_sidecars=False,
        )
    except Exception as e:
        return [], [f"chunk_dataset_init:{type(e).__name__}:{str(e)[:300]}"]
    for cid in ds.ids:
        try:
            rows.append(_one_sample_metrics(root, cid, ds))
        except Exception as e:
            errors.append(f"{cid}:{type(e).__name__}:{str(e)[:200]}")
    return rows, errors


def audit_cache_root(root: Path, sample_size: int, seed: int, progress_every: int, num_workers: int, chunk_size: int) -> dict[str, Any]:
    dirs = list_cache_dirs(root)
    coverage = sidecar_coverage(root, dirs)
    qc_ok_ids: list[str] = []
    qc_fail_counter: Counter[str] = Counter()
    for d in dirs:
        qc = _read_json(d / "qc.json")
        if bool(qc.get("ok", False)):
            qc_ok_ids.append(d.name)
        else:
            qc_fail_counter[str(qc.get("code", "QC_FAIL") or "QC_FAIL")] += 1

    rows: list[dict[str, Any]] = []
    load_errors: list[str] = []
    if qc_ok_ids:
        rng = random.Random(seed)
        sample_ids = list(qc_ok_ids)
        if sample_size > 0 and len(sample_ids) > sample_size:
            sample_ids = rng.sample(sample_ids, sample_size)
        sample_ids = sorted(sample_ids)
        workers = max(1, int(num_workers))
        chunks = _chunks(sample_ids, int(chunk_size))
        if workers <= 1 or len(chunks) <= 1:
            try:
                ds = CacheGraphDataset(
                    root,
                    ids=sample_ids,
                    require_ok=True,
                    sidecar_names=ALL_TRAIN_SIDECARS,
                    optional_sidecar_names=[],
                    strict_sidecars=False,
                )
                for i, cid in enumerate(ds.ids, 1):
                    try:
                        rows.append(_one_sample_metrics(root, cid, ds))
                    except Exception as e:
                        load_errors.append(f"{cid}:{type(e).__name__}:{str(e)[:200]}")
                    if progress_every > 0 and (i % progress_every == 0 or i == len(ds.ids)):
                        print(f"[CACHE_AUDIT] {root.name} {i}/{len(ds.ids)} sampled", flush=True)
            except Exception as e:
                load_errors.append(f"dataset_init:{type(e).__name__}:{str(e)[:300]}")
        else:
            done = 0
            max_workers = min(workers, len(chunks))
            print(
                f"[CACHE_AUDIT] {root.name} parallel workers={max_workers} chunks={len(chunks)} "
                f"chunk_size={int(chunk_size)} samples={len(sample_ids)}",
                flush=True,
            )
            with ProcessPoolExecutor(max_workers=max_workers) as ex:
                futs = [ex.submit(_cache_metric_chunk_worker, str(root), ch) for ch in chunks]
                for fut in as_completed(futs):
                    try:
                        rrows, errs = fut.result()
                        rows.extend(rrows)
                        load_errors.extend(errs)
                        done += len(rrows) + len(errs)
                    except Exception as e:
                        load_errors.append(f"chunk_future:{type(e).__name__}:{str(e)[:300]}")
                    if progress_every > 0 and (done % progress_every < int(chunk_size) or done >= len(sample_ids)):
                        print(f"[CACHE_AUDIT] {root.name} {min(done, len(sample_ids))}/{len(sample_ids)} sampled", flush=True)
            rows.sort(key=lambda r: str(r.get("complex_id", "")))

    summary = _summarize_sample_metrics(rows)
    return {
        "root": str(root),
        "exists": root.exists(),
        "n_graph_dirs": len(dirs),
        "n_qc_ok": len(qc_ok_ids),
        "n_qc_fail": len(dirs) - len(qc_ok_ids),
        "qc_fail_counter": dict(qc_fail_counter),
        "sidecar_coverage": coverage,
        "sample_summary": summary,
        "sample_rows": rows,
        "load_errors": load_errors[:100],
    }


def _stage_health(root_report: dict[str, Any]) -> dict[str, Any]:
    cov = root_report.get("sidecar_coverage", {})
    coverage = cov.get("coverage_frac", {}) if isinstance(cov, dict) else {}
    ss = root_report.get("sample_summary", {})
    n_graph = int(root_report.get("n_graph_dirs", 0) or 0)
    n_qc_ok = int(root_report.get("n_qc_ok", 0) or 0)
    def c(name: str) -> float:
        return _finite_float(coverage.get(name, 0.0), 0.0)
    def s(name: str) -> float:
        return _finite_float(ss.get(name, 0.0), 0.0)

    rdkit_schema_usable = s("rdkit_training_valid_frac") > 0.90
    rdkit_hard_nonzero = s("rdkit_training_nonzero_frac") > 0.50
    health = {
        "base_graph_ok": n_graph > 0 and n_qc_ok > 0,
        "required_sidecars_complete": all(c(x) >= 0.999 for x in TRAIN_REQUIRED_SIDECARS),
        "coflow_v04_complete": all(c(x) >= 0.999 for x in COFLOW_CORE_SIDECARS + COFLOW_V04_EXTRA_SIDECARS),
        "coflow_v05_complete": all(c(x) >= 0.999 for x in COFLOW_V05_SIDECARS),
        "rdkit_exact_alignment_ok": s("rdkit_alignment_ok_frac") > 0.90,
        "rdkit_training_schema_usable": rdkit_schema_usable,
        "rdkit_hard_refine_nonzero": rdkit_hard_nonzero,
        "ligand_torsion_trainable": s("torsion_nonempty_frac") > 0.05 and rdkit_schema_usable,
        "protein_frame_trainable": s("frame_supervision_frac") > 0.90,
        "protein_chi_trainable": s("chi_topology_valid_frac") > 0.50 and s("v05_chi_supervision_frac") > 0.20,
        "coldbridge_trainable": s("coldbridge_path_frac") > 0.90 and s("coldbridge_pair_frac") > 0.90,
        "mechanism_trainable": s("mechanism_region_frac") > 0.90 and s("anchor_entry_frac") > 0.80,
        "conditioning_streams_ok": s("esm_frac") > 0.95 and s("energy_site_frac") > 0.95,
        "interaction_stream_ok": s("interaction_pair_frac") > 0.50,
    }
    health["formal_training_ready_except_chi"] = (
        health["base_graph_ok"]
        and health["required_sidecars_complete"]
        and health["coflow_v04_complete"]
        and health["coflow_v05_complete"]
        and health["ligand_torsion_trainable"]
        and health["protein_frame_trainable"]
        and health["coldbridge_trainable"]
        and health["mechanism_trainable"]
        and health["conditioning_streams_ok"]
    )
    health["formal_training_ready_full"] = health["formal_training_ready_except_chi"] and health["protein_chi_trainable"]
    return health


def compare_prepared_to_cache(prepared_reports: list[dict[str, Any]], cache_reports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare cleaned prepared roots against both primary and family-union caches.

    The old one-to-one comparison was too pessimistic once recovered cache roots
    were added.  A prepared root is now compared to:
      1. its same-order primary cache root, if present;
      2. the union of all cache roots with the same dataset family.
    """
    rows: list[dict[str, Any]] = []
    cache_ids_by_root: dict[str, set[str]] = {}
    cache_ids_by_family: dict[str, set[str]] = defaultdict(set)
    cache_roots_by_family: dict[str, list[str]] = defaultdict(list)
    for r in cache_reports:
        cache_root = Path(str(r.get("root", "")))
        try:
            ids = {p.name for p in cache_root.iterdir() if p.is_dir() and (p / "graph.pt").exists()}
        except Exception:
            ids = set()
        root_s = str(cache_root)
        fam = _dataset_family(cache_root)
        cache_ids_by_root[root_s] = ids
        cache_ids_by_family[fam].update(ids)
        cache_roots_by_family[fam].append(root_s)

    for i, prep in enumerate(prepared_reports):
        prep_root = Path(str(prepared_reports[i].get("root", "")))
        primary_cache_root = Path(str(cache_reports[i].get("root", ""))) if i < len(cache_reports) else Path("")
        try:
            prep_ids = {p.name for p in prep_root.iterdir() if p.is_dir() and not p.name.startswith(".")}
        except Exception:
            prep_ids = set()
        family = _dataset_family(prep_root)
        primary_ids = cache_ids_by_root.get(str(primary_cache_root), set())
        union_ids = cache_ids_by_family.get(family, primary_ids)
        primary_missing = sorted(prep_ids - primary_ids)
        primary_extra = sorted(primary_ids - prep_ids)
        union_missing = sorted(prep_ids - union_ids)
        union_extra = sorted(union_ids - prep_ids)
        rows.append({
            "prepared_root": str(prep_root),
            "dataset_family": family,
            "primary_cache_root": str(primary_cache_root) if str(primary_cache_root) != "." else "",
            "matched_cache_roots": cache_roots_by_family.get(family, [str(primary_cache_root)] if str(primary_cache_root) != "." else []),
            "n_prepared_ids": len(prep_ids),
            "n_primary_cache_ids": len(primary_ids),
            "n_primary_overlap": len(prep_ids & primary_ids),
            "n_primary_prepared_missing_from_cache": len(primary_missing),
            "n_primary_cache_extra_not_in_prepared": len(primary_extra),
            "primary_prepared_to_cache_frac": _frac(len(prep_ids & primary_ids), len(prep_ids)),
            "primary_missing_examples": primary_missing[:50],
            "primary_extra_examples": primary_extra[:50],
            "n_cache_union_ids": len(union_ids),
            "n_union_overlap": len(prep_ids & union_ids),
            "n_prepared_missing_from_cache": len(union_missing),
            "n_cache_extra_not_in_prepared": len(union_extra),
            "prepared_to_cache_frac": _frac(len(prep_ids & union_ids), len(prep_ids)),
            "missing_examples": union_missing[:50],
            "extra_examples": union_extra[:50],
            "missing_ids": union_missing,
            "extra_ids": union_extra,
        })
    return rows


def write_prepared_cache_id_lists(out_dir: Path, prepared_cache_map: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for m in prepared_cache_map:
        family = str(m.get("dataset_family", "dataset") or "dataset")
        missing = [str(x) for x in (m.get("missing_ids", []) or []) if str(x)]
        extra = [str(x) for x in (m.get("extra_ids", []) or []) if str(x)]
        row = {"dataset_family": family, "prepared_root": m.get("prepared_root", "")}
        if missing:
            p = out_dir / f"prepared_missing_from_cache_{family}.txt"
            p.write_text("\n".join(missing) + "\n", encoding="utf-8")
            m["missing_ids_file"] = str(p)
            row["missing_ids_file"] = str(p)
            row["n_missing_ids"] = len(missing)
        if extra:
            p = out_dir / f"cache_extra_not_in_prepared_{family}.txt"
            p.write_text("\n".join(extra) + "\n", encoding="utf-8")
            m["extra_ids_file"] = str(p)
            row["extra_ids_file"] = str(p)
            row["n_extra_ids"] = len(extra)
        rows.append(row)
    return rows


def build_recommendations(
    cache_reports: list[dict[str, Any]],
    raw_reports: list[dict[str, Any]],
    prepared_reports: list[dict[str, Any]],
    prepared_cache_map: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    items: list[str] = []
    actions: list[str] = []
    severities: list[str] = []
    per_root = []
    for r in cache_reports:
        h = _stage_health(r)
        per_root.append({"root": r["root"], "health": h})
        name = Path(str(r["root"])).name
        ss = r.get("sample_summary", {})
        if not h["base_graph_ok"]:
            items.append(f"{name}: no usable graph/qc-ok samples; rebuild base cache from prepared data.")
            actions.append("rebuild_base_cache")
            severities.append("critical")
        if not h["required_sidecars_complete"]:
            missing = [x for x in TRAIN_REQUIRED_SIDECARS if _finite_float(r["sidecar_coverage"]["coverage_frac"].get(x, 0.0)) < 0.999]
            items.append(f"{name}: required training sidecars incomplete: {missing}. Rebuild missing sidecar stages.")
            actions.append("rebuild_required_sidecars")
            severities.append("critical")
        if not h["coflow_v05_complete"]:
            items.append(f"{name}: v05 sidecars incomplete; run scripts/build_coflowdock_pt_v05_sidecars.py --overwrite 1.")
            actions.append("rebuild_v05_sidecars")
            severities.append("critical")
        if h["coflow_v05_complete"] and not h["protein_frame_trainable"]:
            items.append(f"{name}: v05 sidecars exist but frame targets are mostly empty; inspect coflow_alignment_sidecar/res_frame_valid and base apo-holo alignment.")
            actions.append("inspect_alignment_or_rebuild_base")
            severities.append("critical")
        if h["coflow_v05_complete"] and not h["protein_chi_trainable"]:
            items.append(
                f"{name}: side-chain chi supervision weak or silent "
                f"(chi_topology_valid_frac={ss.get('chi_topology_valid_frac')}, "
                f"v05_chi_supervision_frac={ss.get('v05_chi_supervision_frac')}). "
                "Do not claim chi/full side-chain learning until protein_flex_topology and v05 chi_valid construction are fixed or intentionally disabled."
            )
            actions.append("fix_or_rebuild_chi_supervision")
            severities.append("warning")
        if not h["coldbridge_trainable"]:
            items.append(f"{name}: ColdBridge path/pair targets are missing or mostly zero; rebuild base CoFlow bridge/cache before global-flex training.")
            actions.append("rebuild_coflow_bridge")
            severities.append("critical")
        if not h["rdkit_training_schema_usable"]:
            items.append(
                f"{name}: RDKit torsion sidecar is not usable by the current fullpose-repair training path "
                f"(training_valid_frac={ss.get('rdkit_training_valid_frac')}, "
                f"canonical_match_frac={ss.get('rdkit_canonical_match_ok_frac')}). "
                "Repair/rebuild rdkit_torsion_sidecar and inspect rotatable bond + dihedral quad schema."
            )
            actions.append("repair_rdkit_schema_or_rebuild_rdkit_sidecar")
            severities.append("critical")
        elif not h["rdkit_hard_refine_nonzero"]:
            items.append(
                f"{name}: RDKit schema is usable, but hard/refine torsion deltas are often zero "
                f"(training_nonzero_frac={ss.get('rdkit_training_nonzero_frac')}). "
                "This does not force full PT rebuild, but hard torsion curriculum may be weak; inspect RDKit conformer diversity/fallback rate."
            )
            actions.append("inspect_rdkit_conformer_diversity")
            severities.append("warning")
        if h["formal_training_ready_full"]:
            items.append(f"{name}: full PT appears aligned with current full-DOF training goals.")
            actions.append("train_ready")
            severities.append("ok")
        elif h["formal_training_ready_except_chi"]:
            items.append(f"{name}: usable for ligand torsion + protein frame + ColdBridge/global training, but chi supervision needs repair/ablation.")
            actions.append("train_ready_except_chi")
            severities.append("warning")

        if h["interaction_stream_ok"] is False:
            items.append(
                f"{name}: interaction pairs are sparse for many samples "
                f"(interaction_pair_frac={ss.get('interaction_pair_frac')}). "
                "This is not fatal for FM/frame/ColdBridge training, but weakens interaction auxiliary supervision and pocket-contact diagnostics."
            )
            actions.append("inspect_interaction_sidecar_sparsity")
            severities.append("warning")

    for m in prepared_cache_map or []:
        frac = m.get("prepared_to_cache_frac")
        if frac is not None and float(frac) < 0.98:
            items.append(
                f"Prepared/cache union coverage gap: {m.get('prepared_root')} -> matched_cache_roots={m.get('matched_cache_roots')} "
                f"keeps {m.get('n_union_overlap')}/{m.get('n_prepared_ids')} prepared samples "
                f"(missing_from_cache={m.get('n_prepared_missing_from_cache')}). "
                "If these samples are not intentionally excluded raw/source cases, build/rebuild PT for the missing IDs."
            )
            actions.append("check_or_build_missing_prepared_ids")
            severities.append("warning")
        primary_frac = m.get("primary_prepared_to_cache_frac")
        if primary_frac is not None and frac is not None and float(primary_frac) < 0.98 <= float(frac):
            items.append(
                f"Prepared/cache primary gap is resolved by extra/recovered roots for {m.get('prepared_root')}: "
                f"primary_frac={primary_frac}, union_frac={frac}. Use all matched cache roots in training."
            )
            actions.append("use_union_cache_roots")
            severities.append("ok")

    for p in prepared_reports:
        if p.get("status") != "ok":
            items.append(f"Prepared root {p.get('root')} has missing/incomplete apo.pdb/holo.pdb/ligand.sdf outputs; rerun prepare_*_clean_obabel for affected samples.")
            actions.append("repair_prepared")
            severities.append("critical")
    for rr in raw_reports:
        fc = rr.get("flag_counter", {})
        hard = sum(int(v) for k, v in fc.items() if k not in {"missing_apo_pocket10_optional", "missing_holo_pocket10_optional", "holo_nowat_missing_uses_raw_if_present"})
        if hard > 0:
            items.append(
                f"Raw root {rr.get('root')} has unavailable/source-limited raw cases: {fc}. "
                "Prepared/PT training can proceed for valid prepared IDs; repair raw only if you want to expand coverage beyond the current valid prepared set."
            )
            actions.append("optional_repair_raw_to_expand_dataset")
            severities.append("warning")

    if not items:
        items.append("No obvious fatal issue detected. Cache roots are suitable for current training targets based on sampled audit.")
        actions.append("train_ready")
        severities.append("ok")
    return {
        "overall_status": "critical" if "critical" in severities else ("warning" if "warning" in severities else "ok"),
        "actions": list(dict.fromkeys(actions)),
        "items": items,
        "per_cache_root_health": per_root,
        "prepared_cache_map": prepared_cache_map or [],
    }


def write_sample_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    skip = {"direct_sidecar_signal"}
    fields = sorted({k for r in rows for k in r.keys() if k not in skip})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def write_recommendations_md(
    path: Path,
    rec: dict[str, Any],
    cache_reports: list[dict[str, Any]],
    raw_reports: list[dict[str, Any]],
    prepared_reports: list[dict[str, Any]],
    prepared_cache_map: list[dict[str, Any]],
) -> None:
    lines: list[str] = []
    lines.append("# Full PT Pipeline Audit Recommendations")
    lines.append("")
    lines.append(f"Overall status: **{rec.get('overall_status', 'unknown')}**")
    lines.append("")
    lines.append("## Decision")
    for item in rec.get("items", []):
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## Model-Target Interpretation")
    lines.append("- Ligand rigid-body and torsion learning requires graph ligand coordinates, rotatable bonds, RDKit schema alignment, and non-empty RDKit torsion targets.")
    lines.append("- Protein global/local frame learning requires v05 residue-frame valid masks plus non-zero `target_res_tr_by_res` / `target_res_rot_by_res`.")
    lines.append("- Side-chain chi learning requires both protein flex topology and v05 `chi_valid_by_flex_chi`; topology alone is not enough.")
    lines.append("- ColdBridge/global-flex learning requires non-zero protein paths, valid B0-B5 path masks, and non-empty weighted protein-ligand/ligand-ligand/protein-protein pair constraints.")
    lines.append("- Pocket/entry/refine semantics require mechanism-region masks and anchor-entry labels; these are conditioning/auxiliary supervision, not a replacement for pose/frame labels.")
    lines.append("")
    lines.append("## Cache Roots")
    for r in cache_reports:
        ss = r.get("sample_summary", {})
        h = _stage_health(r)
        lines.append(f"### {r.get('root')}")
        lines.append(f"- graph dirs: {r.get('n_graph_dirs')} ; qc ok: {r.get('n_qc_ok')} ; qc fail: {r.get('n_qc_fail')}")
        lines.append(f"- health: `{json.dumps(h, ensure_ascii=False)}`")
        lines.append(f"- sampled target summary: `{json.dumps(ss, ensure_ascii=False)}`")
        if r.get("load_errors"):
            lines.append(f"- load errors examples: `{json.dumps(r.get('load_errors', [])[:10], ensure_ascii=False)}`")
        lines.append("")
    lines.append("## Prepared Roots")
    for p in prepared_reports:
        lines.append(f"- {p.get('root')}: status={p.get('status')} dirs={p.get('n_dirs')} valid_ids={p.get('n_valid_ids')} failed_rows={p.get('n_failed_rows')}")
    lines.append("")
    lines.append("## Prepared To Cache Coverage")
    for m in prepared_cache_map:
        lines.append(
            f"- {m.get('prepared_root')} -> matched_cache_roots={json.dumps(m.get('matched_cache_roots', []), ensure_ascii=False)}: "
            f"union_overlap={m.get('n_union_overlap')}/{m.get('n_prepared_ids')} "
            f"union_missing={m.get('n_prepared_missing_from_cache')} "
            f"union_frac={m.get('prepared_to_cache_frac')} "
            f"primary_frac={m.get('primary_prepared_to_cache_frac')}"
        )
        if m.get("missing_ids_file"):
            lines.append(f"  missing ids file: `{m.get('missing_ids_file')}`")
        if m.get("missing_examples"):
            lines.append(f"  missing examples: `{json.dumps(m.get('missing_examples', [])[:20], ensure_ascii=False)}`")
    lines.append("")
    lines.append("## Raw Roots")
    for rr in raw_reports:
        lines.append(f"- {rr.get('root')}: kind={rr.get('raw_kind')} detected={rr.get('n_total_detected')} sampled={rr.get('n_sampled')} flags={json.dumps(rr.get('flag_counter', {}), ensure_ascii=False)}")
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Full raw->prepared->PT audit for MultiFlowDock/CoFlowDock full-DOF training.")
    ap.add_argument("--cache_roots", nargs="+", required=True, help="Cache/PT roots to audit.")
    ap.add_argument("--prepared_roots", nargs="*", default=[], help="Clean aigen_doocking roots containing apo.pdb/holo.pdb/ligand.sdf sample dirs.")
    ap.add_argument("--raw_roots", nargs="*", default=[], help="Original raw roots, e.g. raw/Apo2Mo and raw/apobind_v3.")
    ap.add_argument("--out_dir", required=True, help="Directory for JSON/CSV/MD reports.")
    ap.add_argument("--sample_size", type=int, default=1000, help="Random qc-ok samples per cache root. 0 audits all qc-ok samples.")
    ap.add_argument("--raw_sample_size", type=int, default=500, help="Random samples per raw root for light raw sanity audit. 0 audits all.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--progress_every", type=int, default=200)
    ap.add_argument("--num_workers", type=int, default=1, help="Parallel worker processes for cache sample loading/collation. Use 8-24 for full audits on large servers.")
    ap.add_argument("--chunk_size", type=int, default=64, help="Complexes per worker task. Larger chunks reduce overhead; 32-128 is usually good.")
    ap.add_argument("--raw_num_workers", type=int, default=0, help="Parallel worker processes for raw PDB/SDF audit. 0 reuses --num_workers.")
    ap.add_argument("--raw_chunk_size", type=int, default=128, help="Raw samples per worker task.")
    ap.add_argument("--strict", type=int, default=0, choices=[0, 1], help="Exit non-zero on critical recommendation.")
    args = ap.parse_args()

    if torch is None or CacheGraphDataset is None or collate_packed is None:
        raise RuntimeError(
            "torch and multiflowdock.data are required for cache/PT audit. "
            f"torch_available={torch is not None} data_import_error={_DATA_IMPORT_ERROR}"
        )

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[AUDIT] raw roots:", args.raw_roots, flush=True)
    raw_workers = int(args.raw_num_workers) if int(args.raw_num_workers) > 0 else int(args.num_workers)
    raw_reports = [
        audit_raw_root(
            Path(x).expanduser(),
            int(args.raw_sample_size),
            int(args.seed) + i,
            raw_workers,
            int(args.raw_chunk_size),
            int(args.progress_every),
        )
        for i, x in enumerate(args.raw_roots)
    ]
    _write_json(out_dir / "raw_audit.json", raw_reports)

    print("[AUDIT] prepared roots:", args.prepared_roots, flush=True)
    prepared_reports = [audit_prepared_root(Path(x).expanduser()) for x in args.prepared_roots]
    _write_json(out_dir / "prepared_manifest_audit.json", prepared_reports)

    print("[AUDIT] cache roots:", args.cache_roots, flush=True)
    cache_reports: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    for i, root_s in enumerate(args.cache_roots):
        root = Path(root_s).expanduser()
        rep = audit_cache_root(
            root,
            int(args.sample_size),
            int(args.seed) + i,
            int(args.progress_every),
            int(args.num_workers),
            int(args.chunk_size),
        )
        cache_reports.append(rep)
        all_rows.extend(rep.get("sample_rows", []))
        _write_json(out_dir / f"cache_audit_{root.name}.json", rep)

    # Keep the large row payload out of the compact per-root summary.
    compact_cache = []
    for r in cache_reports:
        rr = {k: v for k, v in r.items() if k != "sample_rows"}
        compact_cache.append(rr)
    _write_json(out_dir / "per_cache_root.json", compact_cache)
    write_sample_csv(out_dir / "cache_sample_metrics.csv", all_rows)

    prepared_cache_map = compare_prepared_to_cache(prepared_reports, cache_reports)
    prepared_cache_id_lists = write_prepared_cache_id_lists(out_dir, prepared_cache_map)
    _write_json(out_dir / "prepared_to_cache_coverage.json", prepared_cache_map)

    rec = build_recommendations(cache_reports, raw_reports, prepared_reports, prepared_cache_map)
    _write_json(out_dir / "summary.json", {
        "schema": "multiflowdock_full_pt_pipeline_audit_v1",
        "cache_roots": args.cache_roots,
        "prepared_roots": args.prepared_roots,
        "raw_roots": args.raw_roots,
        "sample_size": int(args.sample_size),
        "raw_sample_size": int(args.raw_sample_size),
        "recommendation": rec,
        "prepared_to_cache_coverage": prepared_cache_map,
        "prepared_cache_id_lists": prepared_cache_id_lists,
        "cache_reports_compact": compact_cache,
        "prepared_reports": prepared_reports,
        "raw_reports_compact": [{k: v for k, v in rr.items() if k != "rows"} for rr in raw_reports],
    })
    write_recommendations_md(out_dir / "recommendations.md", rec, cache_reports, raw_reports, prepared_reports, prepared_cache_map)

    print(json.dumps(rec, indent=2, ensure_ascii=False), flush=True)
    print(f"[AUDIT][DONE] reports written to: {out_dir}", flush=True)
    if int(args.strict) and rec.get("overall_status") == "critical":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
