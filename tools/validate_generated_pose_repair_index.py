from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from multiflowdock.data.cache_dataset import CacheGraphDataset, list_complex_ids
from multiflowdock.chemistry.ligand import atom_features
from multiflowdock.io import read_ligand_sdf

try:
    from rdkit import Chem
except Exception:  # pragma: no cover
    Chem = None


def _safe_int(x: Any, default: int = 0) -> int:
    try:
        if x is None or x == "":
            return default
        return int(float(x))
    except Exception:
        return default


def _read_sdf_mol(path: str | Path):
    if Chem is None:
        raise RuntimeError("RDKit is required to validate generated SDF repair poses, but rdkit import failed.")
    return read_ligand_sdf(str(path))


def _mol_to_pose_and_feat(mol) -> Tuple[torch.Tensor, torch.Tensor]:
    conf = mol.GetConformer()
    arr = []
    for i in range(mol.GetNumAtoms()):
        pt = conf.GetAtomPosition(i)
        arr.append([float(pt.x), float(pt.y), float(pt.z)])
    coords = torch.tensor(arr, dtype=torch.float32)
    feat = torch.from_numpy(atom_features(mol)).to(torch.float32)
    return coords, feat


def _read_sdf_pose(path: str | Path) -> Tuple[torch.Tensor, torch.Tensor]:
    mol = _read_sdf_mol(path)
    return _mol_to_pose_and_feat(mol)


def _feature_match(candidate_feat: torch.Tensor, batch_feat: torch.Tensor, *, atol: float = 1e-6, rtol: float = 1e-6) -> bool:
    if candidate_feat.shape != batch_feat.shape:
        return False
    return bool(torch.allclose(candidate_feat.to(torch.float32), batch_feat.to(torch.float32), atol=atol, rtol=rtol))


def _enumerate_full_atom_mappings(candidate_mol, ref_mol, *, max_matches: int = 128) -> List[Tuple[int, ...]]:
    if candidate_mol is None or ref_mol is None:
        return []
    if int(candidate_mol.GetNumAtoms()) != int(ref_mol.GetNumAtoms()):
        return []
    found: List[Tuple[int, ...]] = []
    seen = set()
    for use_chirality in (True, False):
        try:
            matches = ref_mol.GetSubstructMatches(
                candidate_mol,
                uniquify=False,
                useChirality=use_chirality,
                maxMatches=max_matches,
            )
        except TypeError:
            matches = ref_mol.GetSubstructMatches(
                candidate_mol,
                uniquify=False,
                useChirality=use_chirality,
            )
        except Exception:
            matches = ()
        for match in matches:
            if len(match) != int(ref_mol.GetNumAtoms()):
                continue
            key = tuple(int(x) for x in match)
            if key in seen:
                continue
            seen.add(key)
            found.append(key)
            if len(found) >= max_matches:
                return found
    return found


def _inverse_ref_order(match: Tuple[int, ...], n_atoms: int) -> Optional[torch.Tensor]:
    inv = [-1] * int(n_atoms)
    for cand_idx, ref_idx in enumerate(match):
        ref_idx_i = int(ref_idx)
        if ref_idx_i < 0 or ref_idx_i >= int(n_atoms) or inv[ref_idx_i] != -1:
            return None
        inv[ref_idx_i] = int(cand_idx)
    if any(x < 0 for x in inv):
        return None
    return torch.tensor(inv, dtype=torch.long)


def _read_sdf_pose_aligned_to_reference(candidate_path: str | Path, ref_ligand_input: str | Path) -> Tuple[torch.Tensor, torch.Tensor, str]:
    candidate_mol = _read_sdf_mol(candidate_path)
    coords, feat = _mol_to_pose_and_feat(candidate_mol)

    ref_path = Path(str(ref_ligand_input or "")).expanduser()
    if not str(ref_path).strip() or not ref_path.exists():
        return coords, feat, "no_ref_ligand"

    try:
        ref_mol = _read_sdf_mol(ref_path)
    except Exception:
        return coords, feat, "ref_load_error"
    if int(candidate_mol.GetNumAtoms()) != int(ref_mol.GetNumAtoms()):
        return coords, feat, "ref_atom_count_mismatch"

    ref_feat = torch.from_numpy(atom_features(ref_mol)).to(torch.float32)
    if _feature_match(feat, ref_feat):
        return coords, feat, "already_ref_order"

    matches = _enumerate_full_atom_mappings(candidate_mol, ref_mol)
    for match in matches:
        inv = _inverse_ref_order(match, int(ref_mol.GetNumAtoms()))
        if inv is None:
            continue
        feat_reordered = feat.index_select(0, inv)
        if not _feature_match(feat_reordered, ref_feat):
            continue
        coords_reordered = coords.index_select(0, inv)
        return coords_reordered, feat_reordered, "reordered_to_ref"
    return coords, feat, "ref_reorder_failed"


def _load_index_rows(index_csv: Path) -> List[Dict[str, Any]]:
    with index_csv.open("r", encoding="utf-8", newline="") as f:
        rows = [dict(r) for r in csv.DictReader(f)]
    return rows


def _group_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    sample_per_complex: int,
    max_rows: int,
) -> List[Dict[str, Any]]:
    if sample_per_complex <= 0 and max_rows <= 0:
        return list(rows)
    by_cid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_cid[str(row.get("complex_id", "") or "")].append(row)
    picked: List[Dict[str, Any]] = []
    for cid in sorted(by_cid.keys()):
        grp = by_cid[cid]
        grp = sorted(grp, key=lambda r: (_safe_int(r.get("rank", r.get("upperbound_index", 0)), 0), str(r.get("candidate_sdf_path", ""))))
        if sample_per_complex > 0:
            grp = grp[:sample_per_complex]
        picked.extend(grp)
        if max_rows > 0 and len(picked) >= max_rows:
            return picked[:max_rows]
    return picked[:max_rows] if max_rows > 0 else picked


def _build_root_membership(cache_roots: Sequence[Path]) -> Dict[str, List[Path]]:
    membership: Dict[str, List[Path]] = defaultdict(list)
    for root in cache_roots:
        for cid in list_complex_ids(root):
            membership[cid].append(root)
    return membership


def _load_cache_graph(
    cache: Dict[Tuple[str, str], Dict[str, Any]],
    root: Path,
    complex_id: str,
) -> Dict[str, Any]:
    key = (str(root), complex_id)
    payload = cache.get(key)
    if payload is not None:
        return payload
    ds = CacheGraphDataset(root, ids=[complex_id], require_ok=False)
    item = ds[0]
    graph = item.graph
    payload = {
        "n_atom": int(graph.get("n_atom", graph["lig_atom_feat"].shape[0])),
        "lig_atom_feat": graph["lig_atom_feat"].detach().to("cpu", dtype=torch.float32),
    }
    cache[key] = payload
    return payload


def _validate_row(
    row: Dict[str, Any],
    *,
    membership: Dict[str, List[Path]],
    graph_cache: Dict[Tuple[str, str], Dict[str, Any]],
) -> Dict[str, Any]:
    cid = str(row.get("complex_id", "") or "")
    sdf_path = Path(str(row.get("candidate_sdf_path", "") or ""))
    result: Dict[str, Any] = {
        "complex_id": cid,
        "candidate_sdf_path": str(sdf_path),
        "rank": _safe_int(row.get("rank", row.get("upperbound_index", 0)), 0),
        "status": "",
        "ref_reorder_status": "",
        "cache_roots_with_cid": [],
        "feature_match_roots": [],
        "atom_count_match_roots": [],
        "details": "",
    }

    if not cid:
        result["status"] = "missing_complex_id"
        result["details"] = "row has empty complex_id"
        return result
    if not sdf_path.exists():
        result["status"] = "missing_sdf"
        result["details"] = "candidate_sdf_path does not exist"
        return result

    ref_ligand_input = str(
        row.get("ref_ligand_input", "")
        or row.get("ref_ligand", "")
        or row.get("ligand_source_file", "")
        or ""
    )
    try:
        coords, feat, reorder_status = _read_sdf_pose_aligned_to_reference(sdf_path, ref_ligand_input)
    except Exception as e:  # pragma: no cover - depends on local files
        result["status"] = "sdf_load_error"
        result["details"] = f"{type(e).__name__}: {e}"
        return result
    result["ref_reorder_status"] = str(reorder_status)

    n_atoms_sdf = int(coords.shape[0])
    result["candidate_n_atoms_sdf"] = n_atoms_sdf
    candidate_n_atoms = _safe_int(row.get("candidate_n_atoms", 0), 0)
    result["candidate_n_atoms_csv"] = candidate_n_atoms
    if candidate_n_atoms > 0 and candidate_n_atoms != n_atoms_sdf:
        result["status"] = "csv_sdf_atom_count_mismatch"
        result["details"] = f"csv={candidate_n_atoms} sdf={n_atoms_sdf}"
        return result

    roots = membership.get(cid, [])
    result["cache_roots_with_cid"] = [str(r) for r in roots]
    if not roots:
        result["status"] = "complex_missing_in_cache_roots"
        result["details"] = "complex_id not found under provided cache_roots"
        return result

    atom_count_match_roots: List[str] = []
    feature_match_roots: List[str] = []
    atom_count_mismatch_roots: List[str] = []
    feature_mismatch_roots: List[str] = []
    graph_load_errors: List[str] = []
    for root in roots:
        try:
            payload = _load_cache_graph(graph_cache, root, cid)
        except Exception as e:  # pragma: no cover - depends on local files
            graph_load_errors.append(f"{root}:{type(e).__name__}")
            continue
        n_atoms_graph = int(payload["n_atom"])
        if n_atoms_graph != n_atoms_sdf:
            atom_count_mismatch_roots.append(str(root))
            continue
        atom_count_match_roots.append(str(root))
        if _feature_match(feat, payload["lig_atom_feat"]):
            feature_match_roots.append(str(root))
        else:
            feature_mismatch_roots.append(str(root))

    result["atom_count_match_roots"] = atom_count_match_roots
    result["feature_match_roots"] = feature_match_roots
    result["graph_load_errors"] = graph_load_errors

    if graph_load_errors and not atom_count_match_roots and not atom_count_mismatch_roots:
        result["status"] = "graph_load_error"
        result["details"] = "; ".join(graph_load_errors)
        return result

    if not atom_count_match_roots:
        result["status"] = "atom_count_mismatch_all_cache_roots"
        result["details"] = f"sdf_atoms={n_atoms_sdf}; roots={len(roots)}"
        return result

    if len(feature_match_roots) == 1:
        result["status"] = "ok_unique_match"
        result["matched_cache_root"] = feature_match_roots[0]
        return result

    if len(feature_match_roots) > 1:
        result["status"] = "ambiguous_multiple_feature_matches"
        result["details"] = "; ".join(feature_match_roots)
        return result

    result["status"] = "feature_mismatch_all_atom_count_matches"
    result["details"] = "; ".join(feature_mismatch_roots)
    return result


def _summarize(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    status_counter = Counter(r.get("status", "unknown") for r in results)
    ok_rows = [r for r in results if r.get("status") == "ok_unique_match"]
    bad_rows = [r for r in results if r.get("status") != "ok_unique_match"]
    summary = {
        "n_rows_checked": int(len(results)),
        "n_ok_unique_match": int(len(ok_rows)),
        "n_bad": int(len(bad_rows)),
        "ok_fraction": (float(len(ok_rows)) / float(len(results))) if results else 0.0,
        "status_counts": dict(status_counter),
        "bad_examples": bad_rows[:20],
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate generated_pose_repair_index.csv against training cache roots.")
    ap.add_argument("--index", required=True, help="Path to generated_pose_repair_index.csv")
    ap.add_argument("--cache-roots", action="append", default=[], help="Training cache root(s). Repeat this flag.")
    ap.add_argument("--sample-per-complex", type=int, default=2, help="Validate at most this many rows per complex_id; 0 = all")
    ap.add_argument("--max-rows", type=int, default=0, help="Global cap on validated rows; 0 = all selected rows")
    ap.add_argument("--report-json", default="", help="Optional output JSON path")
    ap.add_argument("--report-csv", default="", help="Optional per-row CSV report path")
    args = ap.parse_args()

    index_csv = Path(args.index).expanduser().resolve()
    if not index_csv.exists():
        raise FileNotFoundError(f"index csv does not exist: {index_csv}")
    cache_roots = [Path(x).expanduser().resolve() for x in args.cache_roots if str(x).strip()]
    if not cache_roots:
        raise RuntimeError("at least one --cache-roots is required")

    rows = _load_index_rows(index_csv)
    rows = _group_rows(rows, sample_per_complex=max(0, int(args.sample_per_complex)), max_rows=max(0, int(args.max_rows)))
    membership = _build_root_membership(cache_roots)
    graph_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}

    results: List[Dict[str, Any]] = []
    for row in rows:
        results.append(_validate_row(row, membership=membership, graph_cache=graph_cache))

    summary = _summarize(results)
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.report_json:
        out_json = Path(args.report_json).expanduser().resolve()
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[OK] wrote json report: {out_json}")

    if args.report_csv:
        out_csv = Path(args.report_csv).expanduser().resolve()
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "complex_id",
            "candidate_sdf_path",
            "rank",
            "status",
            "matched_cache_root",
            "candidate_n_atoms_csv",
            "candidate_n_atoms_sdf",
            "ref_reorder_status",
            "details",
            "cache_roots_with_cid",
            "atom_count_match_roots",
            "feature_match_roots",
            "graph_load_errors",
        ]
        with out_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for row in results:
                out = dict(row)
                for k in ["cache_roots_with_cid", "atom_count_match_roots", "feature_match_roots", "graph_load_errors"]:
                    out[k] = ";".join(out.get(k, []) or [])
                w.writerow({k: out.get(k, "") for k in fieldnames})
        print(f"[OK] wrote csv report: {out_csv}")


if __name__ == "__main__":
    main()
