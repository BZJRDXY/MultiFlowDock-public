#!/usr/bin/env python
"""Build an index for offline generated-pose repair training.

This tool scans USFM-Dock inference output directories that contain per-complex
``row_*`` subdirectories with ``per_pose_ranked.csv`` and generated SDF files
(``rank_001.sdf`` ... ``rank_030.sdf`` or ``upperbound_001.sdf`` ...). It writes
one CSV row per usable generated pose. The training code can then read this
index and use the generated SDF pose as an additional repair starting state.

The tool is intentionally external to the normal cache/PT pipeline: it does not
write graph.pt, sidecars, qc.json, or metadata in cache roots.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from multiflowdock.data.generated_pose_repair_index import (
    classify_generated_repair_candidate,
    compute_repair_priority,
    config_from_args,
)

try:
    import pandas as pd
except Exception:  # pragma: no cover
    pd = None

try:
    from rdkit import Chem
except Exception:  # pragma: no cover
    Chem = None


def _as_float(x: Any, default: float = math.nan) -> float:
    try:
        if x is None or x == "":
            return default
        return float(x)
    except Exception:
        return default


def _as_int(x: Any, default: int = 0) -> int:
    try:
        if x is None or x == "":
            return default
        return int(float(x))
    except Exception:
        return default


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _norm_path_str(x: Any) -> str:
    s = str(x or "").strip()
    if not s:
        return ""
    return re.sub(r"[\\/]+", "/", s).rstrip("/").lower()


def _split_path_parts(x: Any) -> List[str]:
    s = str(x or "").strip()
    if not s:
        return []
    return [p for p in re.split(r"[\\/]+", s) if p]


def _basename_no_ext(x: Any) -> str:
    parts = _split_path_parts(x)
    if not parts:
        return ""
    name = parts[-1]
    if "." in name:
        name = name.rsplit(".", 1)[0]
    return name


def _parent_name(x: Any) -> str:
    parts = _split_path_parts(x)
    if len(parts) < 2:
        return ""
    return parts[-2]


def _strip_known_suffixes(name: str) -> str:
    s = str(name or "").strip()
    if not s:
        return ""
    for suf in (
        "_ligand",
        "_protein",
        "_pocket",
        "_ref_ligand",
        "_runtime",
        "_clean",
    ):
        if s.endswith(suf):
            return s[: -len(suf)]
    return s


def _iter_candidate_complex_ids(
    *,
    row_complex_id: str,
    protein_input: str,
    ligand_input: str,
    ref_ligand_input: str,
) -> Iterable[Tuple[str, str]]:
    seen: Set[str] = set()

    def emit(cid: str, source: str) -> Iterable[Tuple[str, str]]:
        c = str(cid or "").strip()
        if not c or c in seen:
            return
        seen.add(c)
        yield c, source

    row_cid = str(row_complex_id or "").strip()
    if row_cid and not row_cid.startswith("row_"):
        yield from emit(row_cid, "row_complex_id")

    for key, path in (
        ("ref_ligand_input", ref_ligand_input),
        ("protein_input", protein_input),
        ("ligand_input", ligand_input),
    ):
        parent = _parent_name(path)
        if parent:
            yield from emit(parent, f"{key}:parent_dir")
        stem = _strip_known_suffixes(_basename_no_ext(path))
        if stem:
            yield from emit(stem, f"{key}:stem")


def _load_cache_complex_ids(cache_roots: Sequence[str]) -> Set[str]:
    out: Set[str] = set()
    for root_s in cache_roots:
        root = Path(root_s).expanduser()
        if not root.exists():
            continue
        try:
            for p in root.iterdir():
                if p.is_dir() and (p / "graph.pt").exists():
                    out.add(p.name)
        except Exception:
            continue
    return out


def _build_infer_csv_lookups(csv_paths: Sequence[str]) -> Dict[str, Dict[str, str]]:
    by_ref_lig: Dict[str, Set[str]] = {}
    by_prot: Dict[str, Set[str]] = {}
    by_lig_src: Dict[str, Set[str]] = {}

    def add(table: Dict[str, Set[str]], key: str, cid: str) -> None:
        if not key or not cid:
            return
        table.setdefault(key, set()).add(cid)

    for csv_s in csv_paths:
        csv_path = Path(csv_s).expanduser()
        if not csv_path.exists():
            continue
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                cid = str(row.get("complex_id", "") or "").strip()
                if not cid:
                    continue
                add(by_ref_lig, _norm_path_str(row.get("ref_ligand", "")), cid)
                add(by_prot, _norm_path_str(row.get("protein", "")), cid)
                add(by_lig_src, _norm_path_str(row.get("ligand_source_file", "")), cid)

    def finalize(table: Dict[str, Set[str]]) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for k, vals in table.items():
            if len(vals) == 1:
                out[k] = next(iter(vals))
        return out

    return {
        "ref_ligand": finalize(by_ref_lig),
        "protein": finalize(by_prot),
        "ligand_source_file": finalize(by_lig_src),
    }


def _resolve_complex_id(
    *,
    row_complex_id: str,
    protein_input: str,
    ligand_input: str,
    ref_ligand_input: str,
    infer_lookup: Dict[str, Dict[str, str]],
    cache_complex_ids: Set[str],
) -> Tuple[str, str]:
    seen: Set[str] = set()
    candidates: List[Tuple[str, str]] = []

    def add(cid: str, source: str) -> None:
        c = str(cid or "").strip()
        if not c or c in seen:
            return
        seen.add(c)
        candidates.append((c, source))

    ref_key = _norm_path_str(ref_ligand_input)
    prot_key = _norm_path_str(protein_input)
    lig_key = _norm_path_str(ligand_input)
    if ref_key:
        add(infer_lookup.get("ref_ligand", {}).get(ref_key, ""), "infer_csv:ref_ligand")
    if prot_key:
        add(infer_lookup.get("protein", {}).get(prot_key, ""), "infer_csv:protein")
    if lig_key:
        add(infer_lookup.get("ligand_source_file", {}).get(lig_key, ""), "infer_csv:ligand_source_file")

    for cid, source in _iter_candidate_complex_ids(
        row_complex_id=row_complex_id,
        protein_input=protein_input,
        ligand_input=ligand_input,
        ref_ligand_input=ref_ligand_input,
    ):
        add(cid, source)

    if cache_complex_ids:
        matched = [(cid, source) for cid, source in candidates if cid in cache_complex_ids]
        if len(matched) == 1:
            return matched[0]
        if len(matched) > 1:
            return "", f"ambiguous_cache_matches:{'|'.join([m[0] for m in matched])}"
        return "", "no_cache_match"

    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        return "", f"ambiguous_candidates:{'|'.join([c[0] for c in candidates])}"
    return "", "no_candidate"


def _iter_row_dirs(root: Path) -> Iterable[Path]:
    top = sorted([p for p in root.glob("row_*") if p.is_dir()])
    if top:
        yield from top
        return
    for p in sorted(root.glob("_mfd_gpu_workers/worker_*/*")):
        if p.is_dir() and p.name.startswith("row_"):
            yield p


def _passes_filter(row: Dict[str, Any], args: argparse.Namespace) -> tuple[bool, str]:
    cfg = config_from_args(args)
    keep, typ, reason = classify_generated_repair_candidate(row, cfg)
    return bool(keep), (typ if keep else reason)

def _read_ranked_rows(csv_path: Path) -> List[Dict[str, Any]]:
    if pd is not None:
        df = pd.read_csv(csv_path)
        return [dict(r) for _, r in df.iterrows()]
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _sdf_num_atoms(path: Path) -> int:
    if Chem is None or not path.exists():
        return 0
    try:
        suppl = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False)
        mol = suppl[0] if suppl is not None and len(suppl) > 0 else None
        return int(mol.GetNumAtoms()) if mol is not None else 0
    except Exception:
        return 0


def build_index(args: argparse.Namespace) -> List[Dict[str, Any]]:
    roots = [Path(x).expanduser().resolve() for x in args.output_roots]
    out_rows: List[Dict[str, Any]] = []
    sdf_prefix = "rank" if args.sdf_source == "rank" else "upperbound"
    infer_lookup = _build_infer_csv_lookups(getattr(args, "infer_csvs", []) or [])
    cache_complex_ids = _load_cache_complex_ids(getattr(args, "cache_roots", []) or [])
    n_unresolved = 0
    n_resolved = 0

    for root in roots:
        for row_dir in _iter_row_dirs(root):
            csv_path = row_dir / "per_pose_ranked.csv"
            if not csv_path.exists():
                continue
            summary = _load_json(row_dir / "summary.json")
            rows = _read_ranked_rows(csv_path)
            for pos, r in enumerate(rows, start=1):
                rank = _as_int(r.get("rank", pos), default=pos)
                if rank <= 0:
                    rank = pos
                if rank > int(args.max_rank):
                    continue
                sdf_path = row_dir / f"{sdf_prefix}_{rank:03d}.sdf"
                if not sdf_path.exists() and args.sdf_source == "upperbound":
                    alt = row_dir / f"rank_{rank:03d}.sdf"
                    if alt.exists():
                        sdf_path = alt
                if not sdf_path.exists() and args.sdf_source == "rank":
                    alt = row_dir / f"upperbound_{rank:03d}.sdf"
                    if alt.exists():
                        sdf_path = alt
                if not sdf_path.exists():
                    continue

                keep, reason = _passes_filter(r, args)
                if not keep:
                    continue
                repair_priority = compute_repair_priority(r, reason)

                rr: Dict[str, Any] = {}
                for k, v in r.items():
                    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                        rr[k] = ""
                    else:
                        rr[k] = v
                rr.update(
                    {
                        "candidate_sdf_path": str(sdf_path),
                        "candidate_n_atoms": _sdf_num_atoms(sdf_path),
                        "row_dir": str(row_dir),
                        "row_id": str(row_dir.name),
                        "source_output_root": str(root),
                        "sdf_source": str(args.sdf_source),
                        "repair_candidate": 1,
                        "repair_candidate_type": reason,
                        "repair_filter_reason": "ok",
                        "repair_priority": float(repair_priority),
                        "summary_json": str(row_dir / "summary.json"),
                        "protein_input": summary.get("protein_input", summary.get("input_protein", "")),
                        "ligand_input": summary.get("ligand_input", ""),
                        "ref_ligand_input": summary.get("ref_ligand_input", summary.get("ref_ligand", "")),
                    }
                )
                resolved_cid, resolved_src = _resolve_complex_id(
                    row_complex_id=str(r.get("complex_id", "") or ""),
                    protein_input=str(rr.get("protein_input", "") or ""),
                    ligand_input=str(rr.get("ligand_input", "") or ""),
                    ref_ligand_input=str(rr.get("ref_ligand_input", "") or ""),
                    infer_lookup=infer_lookup,
                    cache_complex_ids=cache_complex_ids,
                )
                if resolved_cid:
                    rr["complex_id"] = resolved_cid
                    rr["resolved_complex_id_source"] = resolved_src
                    n_resolved += 1
                else:
                    rr["resolved_complex_id_source"] = resolved_src
                    if not bool(getattr(args, "allow_unresolved_complex_id", False)):
                        n_unresolved += 1
                        continue
                out_rows.append(rr)

    if n_unresolved > 0:
        print(f"[INFO] skipped {n_unresolved} rows with unresolved complex_id", flush=True)
    if n_resolved > 0:
        print(f"[INFO] resolved complex_id for {n_resolved} rows", flush=True)
    out_rows.sort(key=lambda r: (str(r.get("complex_id", "")), float(_as_float(r.get("repair_priority", 1e9), 1e9)), int(_as_int(r.get("rank", r.get("upperbound_index", 999999)), 999999)), str(r.get("candidate_sdf_path", ""))))
    return out_rows


def main() -> None:
    p = argparse.ArgumentParser(description="Build generated-pose repair index from inference outputs.")
    p.add_argument("--output-roots", nargs="+", required=True, help="Inference output roots to scan.")
    p.add_argument("--out", required=True, help="Output CSV path.")
    p.add_argument("--infer-csvs", nargs="*", default=[], help="Optional inference input CSVs used to recover true training complex_id.")
    p.add_argument("--cache-roots", nargs="*", default=[], help="Optional cache roots; when provided, only complex_ids existing in these roots are accepted.")
    p.add_argument("--allow-unresolved-complex-id", type=int, default=0, choices=[0, 1], help="Keep rows even if a training complex_id cannot be recovered. Default: 0 (skip unresolved rows).")
    p.add_argument("--sdf-source", choices=["rank", "upperbound"], default="rank", help="Which per-row SDF family to index.")
    p.add_argument("--max-rank", type=int, default=30)
    p.add_argument("--filter-near-pocket", type=int, default=1, choices=[0, 1])
    p.add_argument("--min-pocket-center", type=float, default=0.8)
    p.add_argument("--max-pocket-center", type=float, default=6.0)
    p.add_argument("--min-true-rmsd", type=float, default=2.0)
    p.add_argument("--max-internal-conf-rmsd", type=float, default=3.5)
    p.add_argument("--max-bond-len-mae", type=float, default=0.08)
    p.add_argument("--max-severe-clash-pairs", type=float, default=20.0)
    p.add_argument("--min-torsion-mae", type=float, default=45.0)
    p.add_argument("--min-rotation-angle", type=float, default=45.0)
    p.add_argument("--require-rot-or-torsion-bad", type=int, default=1, choices=[0, 1])
    args = p.parse_args()

    rows = build_index(args)
    out = Path(args.out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    print(f"[OK] wrote {len(rows)} generated-pose repair rows to {out}")


if __name__ == "__main__":
    main()
