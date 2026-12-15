#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
inspect_cache.py

Cache integrity & feature sanity checker for MultiFlowDock graph cache folders.

What it checks
- Folder structure: <cache_root>/<complex_id>/{meta.json,qc.json,graph.pt}
- qc.json ok/fail counts + key metrics distribution
- graph.pt loadability (torch.load weights_only=False)
- Required keys exist (v1.4.x compatible)
- Tensor/array shapes consistent with n_atom/n_res/n_anchor
- Indices in edge_index within bounds
- No NaN/Inf in float tensors (positions/features/weights)
- Basic feature non-triviality (not all zeros), prints feature dims

Outputs
- Writes a JSON report (default: <cache_root>/inspect_report.json)
- Optionally writes a CSV summary (default: <cache_root>/inspect_report.csv)

Usage
  python scripts/inspect_cache.py --cache_root /path/to/cache --n_jobs 4
  python scripts/inspect_cache.py --cache_root /path/to/cache --max_samples 200 --fast
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
except Exception as e:
    raise SystemExit(f"[FATAL] torch import failed: {e}")


# ----------------------------- utilities -----------------------------

def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())

def _is_finite_array(x: np.ndarray) -> bool:
    if x.size == 0:
        return True
    return np.isfinite(x).all()

def _to_np(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    if isinstance(x, (list, tuple)):
        return np.asarray(x)
    return np.asarray(x)

def _safe_float(x: Any, default: float = float("nan")) -> float:
    try:
        return float(x)
    except Exception:
        return default

def _quantiles(vals: List[float], qs=(0.0, 0.5, 0.9, 0.99, 1.0)) -> Dict[str, float]:
    if not vals:
        return {f"q{int(q*100):02d}": float("nan") for q in qs}
    a = np.asarray(vals, dtype=float)
    out = {}
    for q in qs:
        out[f"q{int(q*100):02d}"] = float(np.quantile(a, q))
    return out

def _shape(x: Any) -> Tuple[int, ...]:
    try:
        return tuple(x.shape)  # torch / numpy
    except Exception:
        try:
            return tuple(np.asarray(x).shape)
        except Exception:
            return tuple()

def _all_zero(x: np.ndarray) -> bool:
    if x.size == 0:
        return True
    # allow tiny numerical noise
    return bool(np.all(np.abs(x) < 1e-12))

def _edge_index_ok(edge_index: np.ndarray, n: int) -> Tuple[bool, str]:
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        return False, f"edge_index bad shape {edge_index.shape}, expected (2,E)"
    if edge_index.size == 0:
        return True, "empty"
    mn = int(edge_index.min())
    mx = int(edge_index.max())
    if mn < 0 or mx >= n:
        return False, f"indices out of range: min={mn}, max={mx}, n={n}"
    return True, "ok"

def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


# ----------------------------- expectations -----------------------------

REQUIRED_KEYS = [
    # counts
    "n_atom", "n_res", "n_anchor",
    # positions
    "lig_atom_pos_seed", "lig_atom_pos_crystal",
    "prot_res_pos", "anchor_pos",
    # features
    "lig_atom_feat", "prot_res_feat", "anchor_feat",
    # topology
    "lig_bond_edge_index", "lig_bond_edge_attr",
    "prot_res_edge_index",
]

OPTIONAL_KEYS = [
    "lig_atom_pos_proj",
    "prot_res_pos_centroid",
    "edge_anchor_res_index", "edge_anchor_res_weight",
    "rotatable_bonds", "torsion_groups", "torsion_dihedral_quads",
    "proj_rigid_R", "proj_rigid_t", "proj_torsion_angles_deg",
    "prot_res_bb_complete", "prot_res_chi1_valid", "prot_res_has_ca",
    "prot_res_edge_attr", "prot_res_edge_type",
    "prot_res_chain", "prot_res_resseq", "prot_res_resname",
    "prot_res_resname_raw", "prot_res_icode",
    "inter_mode",
]


# ----------------------------- report structures -----------------------------

@dataclass
class SampleIssue:
    complex_id: str
    code: str
    message: str

@dataclass
class SampleSummary:
    complex_id: str
    ok: bool
    code: str
    n_atom: int = 0
    n_res: int = 0
    n_anchor: int = 0
    n_torsion: int = 0
    graph_file: str = "graph.pt"
    graph_version: str = ""
    anchor_method: str = ""
    proj_rmsd: float = float("nan")
    rigid_only_rmsd: float = float("nan")
    atom_feat_dim: int = 0
    res_feat_dim: int = 0
    anchor_feat_dim: int = 0


@dataclass
class InspectReport:
    cache_root: str
    n_total: int
    n_ok: int
    n_fail: int
    issues: List[SampleIssue]
    summaries: List[SampleSummary]
    dist_n_anchor: Dict[str, float]
    dist_n_torsion: Dict[str, float]
    dist_proj_rmsd: Dict[str, float]
    dist_atom_max_coord: Dict[str, float]
    notes: List[str]


# ----------------------------- core checks -----------------------------

def load_graph_pt(path: Path) -> Dict[str, Any]:
    # We trust cache produced locally; weights_only=False is required for non-tensor objects
    return torch.load(path, map_location="cpu", weights_only=False)

def check_graph(g: Dict[str, Any], cid: str) -> Tuple[List[Tuple[str, str]], SampleSummary]:
    """
    Returns: (issues, summary)
      issues: list of (code, message)
    """
    issues: List[Tuple[str, str]] = []

    # key presence
    missing = [k for k in REQUIRED_KEYS if k not in g]
    if missing:
        issues.append(("MISSING_KEYS", f"missing required keys: {missing}"))

    # counts
    n_atom = int(_safe_float(g.get("n_atom", 0), 0))
    n_res = int(_safe_float(g.get("n_res", 0), 0))
    n_anchor = int(_safe_float(g.get("n_anchor", 0), 0))

    # torsion DOF count (T)
    n_torsion = 0
    if "rotatable_bonds" in g:
        rb_raw = _to_np(g.get("rotatable_bonds"))
        if rb_raw.ndim == 2 and rb_raw.shape[1] == 2:
            n_torsion = int(rb_raw.shape[0])
        elif rb_raw.ndim == 1 and rb_raw.size == 0:
            n_torsion = 0
        elif rb_raw.size % 2 == 0:
            n_torsion = int(rb_raw.size // 2)

    # basic shape checks
    def _chk_len(name: str, arr: Any, n_expected: int, axis0: int = 0):
        if name not in g:
            return
        x = _to_np(arr)
        if x.ndim == 0:
            issues.append(("BAD_SHAPE", f"{name} is scalar"))
            return
        if x.shape[axis0] != n_expected:
            issues.append(("BAD_SHAPE", f"{name} shape {x.shape} inconsistent with expected {n_expected} on axis {axis0}"))

    if n_atom > 0:
        _chk_len("lig_atom_feat", g.get("lig_atom_feat"), n_atom, 0)
        _chk_len("lig_atom_pos_seed", g.get("lig_atom_pos_seed"), n_atom, 0)
        _chk_len("lig_atom_pos_crystal", g.get("lig_atom_pos_crystal"), n_atom, 0)
        if "lig_atom_pos_proj" in g:
            _chk_len("lig_atom_pos_proj", g.get("lig_atom_pos_proj"), n_atom, 0)

    if n_res > 0:
        _chk_len("prot_res_feat", g.get("prot_res_feat"), n_res, 0)
        _chk_len("prot_res_pos", g.get("prot_res_pos"), n_res, 0)
        if "prot_res_pos_centroid" in g:
            _chk_len("prot_res_pos_centroid", g.get("prot_res_pos_centroid"), n_res, 0)

    if n_anchor > 0:
        _chk_len("anchor_feat", g.get("anchor_feat"), n_anchor, 0)
        _chk_len("anchor_pos", g.get("anchor_pos"), n_anchor, 0)

    # finite checks for floats
    for name in ["lig_atom_pos_seed", "lig_atom_pos_crystal", "lig_atom_pos_proj", "prot_res_pos", "anchor_pos",
                 "edge_anchor_res_weight", "lig_atom_feat", "prot_res_feat", "anchor_feat"]:
        if name not in g:
            continue
        x = _to_np(g[name])
        if x.dtype.kind in ("f", "c"):  # float/complex
            if not _is_finite_array(x):
                issues.append(("NAN_INF", f"{name} contains NaN/Inf"))
        # also ensure coords not insane
        if name.endswith("_pos") or "pos_" in name or name.endswith("_pos_seed") or name.endswith("_pos_crystal") or name.endswith("_pos_proj"):
            if x.size and x.ndim == 2 and x.shape[1] == 3:
                m = float(np.max(np.abs(x)))
                if m > 1e4:
                    issues.append(("BAD_COORD", f"{name} has unusually large |coord| max={m}"))

    # edge_index bounds
    if "lig_bond_edge_index" in g and n_atom > 0:
        ei = _to_np(g["lig_bond_edge_index"]).astype(np.int64, copy=False)
        ok, msg = _edge_index_ok(ei, n_atom)
        if not ok:
            issues.append(("BOND_INDEX", msg))
        # attr length
        if "lig_bond_edge_attr" in g:
            ea = _to_np(g["lig_bond_edge_attr"])
            if ea.ndim == 1:
                e_len = ea.shape[0]
            else:
                e_len = ea.shape[0]
            if ei.ndim == 2 and ei.shape[0] == 2 and e_len != ei.shape[1]:
                issues.append(("BOND_ATTR", f"lig_bond_edge_attr len {e_len} != num_edges {ei.shape[1]}"))

    if "prot_res_edge_index" in g and n_res > 0:
        ei = _to_np(g["prot_res_edge_index"]).astype(np.int64, copy=False)
        ok, msg = _edge_index_ok(ei, n_res)
        if not ok:
            issues.append(("RES_INDEX", msg))

    # anchor-res bipartite edges (optional)
    if "edge_anchor_res_index" in g and n_anchor > 0 and n_res > 0:
        ei = _to_np(g["edge_anchor_res_index"]).astype(np.int64, copy=False)
        if ei.ndim != 2 or ei.shape[0] != 2:
            issues.append(("ANCHOR_RES_INDEX", f"edge_anchor_res_index bad shape {ei.shape}, expected (2,E)"))
        else:
            ok_a, msg_a = _edge_index_ok(ei[[0], :], n_anchor)  # can't use helper directly; check manually
            ok_r, msg_r = _edge_index_ok(ei[[1], :], n_res)
            # helper expects (2,E), so do manual
            if ei.size:
                if int(ei[0].min()) < 0 or int(ei[0].max()) >= n_anchor:
                    issues.append(("ANCHOR_RES_INDEX", f"anchor index out of range: min={int(ei[0].min())}, max={int(ei[0].max())}, n_anchor={n_anchor}"))
                if int(ei[1].min()) < 0 or int(ei[1].max()) >= n_res:
                    issues.append(("ANCHOR_RES_INDEX", f"res index out of range: min={int(ei[1].min())}, max={int(ei[1].max())}, n_res={n_res}"))
            if "edge_anchor_res_weight" in g:
                w = _to_np(g["edge_anchor_res_weight"])
                if w.ndim != 1:
                    issues.append(("ANCHOR_RES_WEIGHT", f"edge_anchor_res_weight bad shape {w.shape}, expected (E,)"))
                else:
                    if ei.ndim == 2 and w.shape[0] != ei.shape[1]:
                        issues.append(("ANCHOR_RES_WEIGHT", f"edge_anchor_res_weight len {w.shape[0]} != num_edges {ei.shape[1]}"))
                    if w.size:
                        if float(np.min(w)) < -1e-6 or float(np.max(w)) > 1.000001:
                            issues.append(("ANCHOR_RES_WEIGHT", f"edge_anchor_res_weight out of [0,1] range: min={float(np.min(w))}, max={float(np.max(w))}"))

    # torsion structures (optional, but if present validate indices)
    # Cache schema (v1.4.5+ recommended):
    #   - rotatable_bonds: int [T,2] (oriented axis endpoints)
    #   - torsion_groups: list[list[int]] (rotating-side atom indices)
    # Legacy schema (still accepted):
    #   - torsion_groups: list[{"bond":[a,b], "group":[...]}]
    if "rotatable_bonds" in g and n_atom > 0:
        rb_raw = _to_np(g["rotatable_bonds"])
        if rb_raw.ndim == 1 and rb_raw.size == 0:
            rb = rb_raw.reshape(0, 2).astype(np.int64, copy=False)
        else:
            rb = rb_raw.astype(np.int64, copy=False)
            if rb.ndim != 2 or rb.shape[1] != 2:
                issues.append(("TORSION", f"rotatable_bonds bad shape {rb.shape}, expected (T,2)"))
                rb = rb.reshape(-1, 2) if rb.size % 2 == 0 else np.zeros((0, 2), dtype=np.int64)

        # torsion_groups validation (only if provided)
        if "torsion_groups" in g:
            tg = g["torsion_groups"]
            try:
                for i, grp in enumerate(tg):
                    if isinstance(grp, dict):
                        arr = np.asarray(grp.get("group", []), dtype=np.int64)
                    else:
                        arr = np.asarray(grp, dtype=np.int64)
                    if arr.size == 0:
                        continue
                    if int(arr.min()) < 0 or int(arr.max()) >= n_atom:
                        issues.append(("TORSION", f"torsion_groups[{i}] atom index out of range"))
            except Exception:
                issues.append(("TORSION", "torsion_groups format not iterable/parsable"))

    # feature non-triviality (soft checks) (soft checks)
    def _soft_feat(name: str, x: Any):
        if name not in g:
            return 0
        arr = _to_np(x)
        if arr.ndim >= 2:
            if _all_zero(arr.astype(float, copy=False)):
                issues.append(("ALL_ZERO", f"{name} appears all-zero"))
            return int(arr.shape[1])
        return 0

    atom_f = _soft_feat("lig_atom_feat", g.get("lig_atom_feat"))
    res_f = _soft_feat("prot_res_feat", g.get("prot_res_feat"))
    anc_f = _soft_feat("anchor_feat", g.get("anchor_feat"))

    # summary
    ss = SampleSummary(
        complex_id=cid,
        ok=(len([c for c, _ in issues if c in ("MISSING_KEYS", "BAD_SHAPE", "NAN_INF", "BOND_INDEX", "RES_INDEX")]) == 0),
        code="OK" if len(issues) == 0 else issues[0][0],
        n_atom=n_atom, n_res=n_res, n_anchor=n_anchor, n_torsion=n_torsion,
        atom_feat_dim=atom_f, res_feat_dim=res_f, anchor_feat_dim=anc_f,
    )
    return issues, ss


def inspect_cache(cache_root: Path, max_samples: int = 0, fast: bool = False) -> InspectReport:
    cache_root = cache_root.resolve()
    sample_dirs = sorted([p for p in cache_root.iterdir() if p.is_dir()])
    if max_samples and max_samples > 0:
        sample_dirs = sample_dirs[:max_samples]

    issues_all: List[SampleIssue] = []
    summaries: List[SampleSummary] = []

    # distributions
    n_anchor_vals: List[float] = []
    n_torsion_vals: List[float] = []
    proj_rmsd_vals: List[float] = []
    atom_max_coord_vals: List[float] = []

    notes: List[str] = []

    for sd in sample_dirs:
        cid = sd.name
        meta_path = sd / "meta.json"
        qc_path = sd / "qc.json"
        if not meta_path.exists() or not qc_path.exists():
            issues_all.append(SampleIssue(cid, "MISSING_FILES", "meta.json or qc.json missing"))
            summaries.append(SampleSummary(cid, False, "MISSING_FILES"))
            continue

        meta = _read_json(meta_path)
        qc = _read_json(qc_path)
        ok_qc = bool(qc.get("ok", False))
        code_qc = str(qc.get("code", ""))
        n_anchor = int(qc.get("n_anchor", 0) or 0)
        n_atom = int(qc.get("n_atom", 0) or 0)
        n_res = int(qc.get("n_res", 0) or 0)

        n_anchor_vals.append(float(n_anchor))
        n_torsion_vals.append(float(getattr(ss, 'n_torsion', 0)))
        proj_rmsd_vals.append(_safe_float(qc.get("proj_rmsd", float("nan"))))
        # coords magnitude from qc? not present; compute only when loading graph
        ss = SampleSummary(
            complex_id=cid,
            ok=ok_qc,
            code=code_qc if code_qc else ("OK" if ok_qc else "FAIL"),
            n_atom=n_atom, n_res=n_res, n_anchor=n_anchor, n_torsion=n_torsion,
            graph_file=str(meta.get("graph_file", "graph.pt")),
            graph_version=str(meta.get("graph_version", "")),
            anchor_method=str(meta.get("anchor_method", "")),
            proj_rmsd=_safe_float(qc.get("proj_rmsd", float("nan"))),
            rigid_only_rmsd=_safe_float(qc.get("rigid_only_rmsd", float("nan"))),
        )

        if fast:
            summaries.append(ss)
            if not ok_qc:
                issues_all.append(SampleIssue(cid, code_qc or "FAIL", str(qc.get("message", ""))[:500]))
            continue

        # load graph and validate more
        graph_path = sd / ss.graph_file
        if not graph_path.exists():
            issues_all.append(SampleIssue(cid, "MISSING_GRAPH", f"{ss.graph_file} not found"))
            ss.ok = False
            ss.code = "MISSING_GRAPH"
            summaries.append(ss)
            continue

        try:
            g = load_graph_pt(graph_path)
        except Exception as e:
            issues_all.append(SampleIssue(cid, "LOAD_FAIL", f"{type(e).__name__}: {e}"))
            ss.ok = False
            ss.code = "LOAD_FAIL"
            summaries.append(ss)
            continue

        g_issues, ss2 = check_graph(g, cid)
        # carry meta/qc fields
        ss2.graph_file = ss.graph_file
        ss2.graph_version = ss.graph_version
        ss2.anchor_method = ss.anchor_method
        ss2.proj_rmsd = ss.proj_rmsd
        ss2.rigid_only_rmsd = ss.rigid_only_rmsd

        # atom coord magnitude for distribution
        if "lig_atom_pos_crystal" in g:
            lig = _to_np(g["lig_atom_pos_crystal"])
            if lig.size and lig.ndim == 2 and lig.shape[1] == 3:
                atom_max_coord_vals.append(float(np.max(np.abs(lig))))

        summaries.append(ss2)

        if (not ok_qc) or g_issues:
            if not ok_qc:
                issues_all.append(SampleIssue(cid, code_qc or "QC_FAIL", str(qc.get("message", ""))[:500]))
            for c, m in g_issues:
                issues_all.append(SampleIssue(cid, c, m[:500]))

    n_ok = sum(1 for s in summaries if s.ok)
    n_fail = len(summaries) - n_ok

    if fast:
        notes.append("Ran in --fast mode: graph.pt was not loaded, only qc/meta validated.")

    # feature dims summary note
    dims = [(s.atom_feat_dim, s.res_feat_dim, s.anchor_feat_dim) for s in summaries if s.ok and s.atom_feat_dim and s.res_feat_dim and s.anchor_feat_dim]
    if dims:
        a = np.asarray(dims, dtype=int)
        notes.append(f"Feature dims (atom,res,anchor): most common ~ ({int(np.median(a[:,0]))},{int(np.median(a[:,1]))},{int(np.median(a[:,2]))})")

    report = InspectReport(
        cache_root=str(cache_root),
        n_total=len(summaries),
        n_ok=n_ok,
        n_fail=n_fail,
        issues=issues_all,
        summaries=summaries,
        dist_n_anchor=_quantiles(n_anchor_vals),
        dist_n_torsion=_quantiles(n_torsion_vals),
        dist_proj_rmsd=_quantiles([v for v in proj_rmsd_vals if not math.isnan(v)]),
        dist_atom_max_coord=_quantiles([v for v in atom_max_coord_vals if not math.isnan(v)]),
        notes=notes,
    )
    return report


def write_report(report: InspectReport, json_path: Path, csv_path: Optional[Path] = None) -> None:
    _ensure_parent(json_path)
    json_path.write_text(json.dumps(asdict(report), indent=2, ensure_ascii=False))

    if csv_path is None:
        return
    _ensure_parent(csv_path)

    # summaries CSV
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "complex_id","ok","code","n_atom","n_res","n_anchor",
            "graph_version","anchor_method",
            "proj_rmsd","rigid_only_rmsd",
            "atom_feat_dim","res_feat_dim","anchor_feat_dim",
        ])
        for s in report.summaries:
            w.writerow([
                s.complex_id, int(s.ok), s.code, s.n_atom, s.n_res, s.n_anchor,
                s.graph_version, s.anchor_method,
                s.proj_rmsd, s.rigid_only_rmsd,
                s.atom_feat_dim, s.res_feat_dim, s.anchor_feat_dim
            ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_root", type=str, required=True, help="Cache root, e.g. /path/to/MultiFlowDock_CASF2016_anchor512_poolfps")
    ap.add_argument("--max_samples", type=int, default=0, help="If >0, only inspect first N samples (sorted).")
    ap.add_argument("--fast", action="store_true", help="Only validate qc/meta, do not load graph.pt.")
    ap.add_argument("--out_json", type=str, default="", help="Output JSON path. Default: <cache_root>/inspect_report.json")
    ap.add_argument("--out_csv", type=str, default="", help="Output CSV path. Default: <cache_root>/inspect_report.csv")
    args = ap.parse_args()

    cache_root = Path(args.cache_root)
    if not cache_root.exists():
        raise SystemExit(f"[FATAL] cache_root not found: {cache_root}")

    report = inspect_cache(cache_root, max_samples=args.max_samples, fast=args.fast)

    out_json = Path(args.out_json) if args.out_json else (cache_root / "inspect_report.json")
    out_csv = Path(args.out_csv) if args.out_csv else (cache_root / "inspect_report.csv")
    write_report(report, out_json, out_csv)

    print(f"Cache: {report.cache_root}")
    print(f"Total: {report.n_total}  OK: {report.n_ok}  FAIL: {report.n_fail}")
    print(f"n_anchor quantiles: {report.dist_n_anchor}")
    print(f"n_torsion quantiles: {getattr(report, 'dist_n_torsion', {})}")
    print(f"proj_rmsd quantiles: {report.dist_proj_rmsd}")
    if not all(math.isnan(v) for v in report.dist_atom_max_coord.values()):
        print(f"atom |coord| max quantiles (from loaded graphs): {report.dist_atom_max_coord}")

    if report.notes:
        for n in report.notes:
            print(f"NOTE: {n}")

    # show top issues
    if report.issues:
        print("\nTop issues (first 30):")
        for it in report.issues[:30]:
            print(f"  [{it.code}] {it.complex_id}: {it.message}")

    print(f"\nWrote: {out_json}")
    print(f"Wrote: {out_csv}")

if __name__ == "__main__":
    main()
