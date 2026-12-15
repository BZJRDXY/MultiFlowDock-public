#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
except Exception:  # pragma: no cover
    Chem = None
    rdMolDescriptors = None

try:
    from multiflowdock.io import read_ligand_sdf as robust_read_ligand_sdf
except Exception:  # pragma: no cover
    robust_read_ligand_sdf = None


PDB_APO_NAMES = ("receptor_apo_prot.pdb", "apo.pdb")
PDB_HOLO_NAMES = ("receptor_holo_prot.pdb", "holo.pdb")


def pick_first(root: Path, names: Iterable[str]) -> Path | None:
    for name in names:
        p = root / name
        if p.exists():
            return p
    return None


def pick_ligand_sdf(root: Path) -> Path | None:
    exact = root / "ligand.sdf"
    if exact.exists():
        return exact
    cands = sorted(root.glob("*.sdf"), key=lambda p: ("ligand" not in p.name.lower(), p.name))
    return cands[0] if cands else None


def is_sample_dir(path: Path) -> bool:
    return pick_first(path, PDB_APO_NAMES) is not None and pick_first(path, PDB_HOLO_NAMES) is not None and pick_ligand_sdf(path) is not None


def iter_sample_dirs(root: Path) -> list[Path]:
    root = root.expanduser().resolve()
    if is_sample_dir(root):
        return [root]
    if (root / "data_folder").is_dir():
        root = root / "data_folder"
    return sorted([p for p in root.iterdir() if p.is_dir() and is_sample_dir(p)], key=lambda p: p.name)


def read_valid_ids(root: Path) -> set[str]:
    p = root / "valid_ids.txt"
    if not p.exists():
        return set()
    return {x.strip() for x in p.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()}


def pdb_stats(path: Path | None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "exists": bool(path and path.exists()),
        "size": int(path.stat().st_size) if path and path.exists() else 0,
        "atom_n": 0,
        "hetatm_n": 0,
        "water_n": 0,
        "res_n": 0,
        "ca_n": 0,
        "chain_n": 0,
        "bad_coord_n": 0,
        "chains": "",
        "ca_keys": set(),
        "coords": [],
    }
    if not path or not path.exists():
        return out
    residues = set()
    chains = set()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        rec = line[:6].strip()
        if rec not in {"ATOM", "HETATM"}:
            continue
        resn = line[17:20].strip().upper()
        chain = line[21].strip() or "_"
        resi = line[22:26].strip()
        icode = line[26].strip() or "_"
        atom = line[12:16].strip()
        try:
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            if not all(math.isfinite(v) for v in xyz):
                raise ValueError
        except Exception:
            out["bad_coord_n"] += 1
            continue
        if rec == "ATOM":
            out["atom_n"] += 1
            out["coords"].append(xyz)
            residues.add((chain, resi, icode, resn))
            chains.add(chain)
            if atom == "CA":
                out["ca_n"] += 1
                out["ca_keys"].add((chain, resi, icode, resn))
        else:
            out["hetatm_n"] += 1
            if resn in {"HOH", "WAT"}:
                out["water_n"] += 1
    out["res_n"] = len(residues)
    out["chain_n"] = len(chains)
    out["chains"] = ",".join(sorted(chains))
    return out


def ligand_stats(path: Path | None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "exists": bool(path and path.exists()),
        "size": int(path.stat().st_size) if path and path.exists() else 0,
        "rdkit_ok": 0,
        "sanitize_ok": 0,
        "training_read_ok": 0,
        "training_read_error": "",
        "mol_n": 0,
        "heavy_n": 0,
        "atom_n": 0,
        "frag_n": 0,
        "rot_bond_n": -1,
        "has_3d": 0,
        "bad_coord_n": 0,
        "coords": [],
        "error": "",
    }
    if not path or not path.exists():
        return out
    if Chem is None:
        out["error"] = "rdkit_import_failed"
        return out
    if robust_read_ligand_sdf is not None:
        try:
            robust_mol = robust_read_ligand_sdf(str(path))
            out["training_read_ok"] = 1
            out["training_read_error"] = ""
            if int(out["atom_n"]) <= 0:
                out["atom_n"] = int(robust_mol.GetNumAtoms())
            if int(out["heavy_n"]) <= 0:
                out["heavy_n"] = int(sum(1 for a in robust_mol.GetAtoms() if a.GetAtomicNum() > 1))
        except Exception as e:
            out["training_read_error"] = f"{type(e).__name__}:{str(e)[:160]}"
    try:
        suppl = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False)
        mols = [m for m in suppl if m is not None]
        out["mol_n"] = len(mols)
        if not mols:
            out["error"] = "no_mol"
            return out
        mol = mols[0]
        out["rdkit_ok"] = 1
        sanitized = False
        try:
            Chem.SanitizeMol(mol)
            out["sanitize_ok"] = 1
            sanitized = True
        except Exception as e:
            out["error"] = "sanitize_fail:" + str(e)[:160]
        out["atom_n"] = int(mol.GetNumAtoms())
        out["heavy_n"] = int(sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() > 1))
        try:
            out["frag_n"] = int(len(Chem.GetMolFrags(mol)))
        except Exception:
            out["frag_n"] = -1
        if sanitized and rdMolDescriptors is not None:
            try:
                out["rot_bond_n"] = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
            except Exception:
                out["rot_bond_n"] = -1
        if mol.GetNumConformers() <= 0:
            out["error"] = (str(out["error"]) + ";no_conformer").strip(";")
            return out
        conf = mol.GetConformer()
        out["has_3d"] = 1 if conf.Is3D() else 0
        coords = []
        bad = 0
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() <= 1:
                continue
            p = conf.GetAtomPosition(atom.GetIdx())
            xyz = (float(p.x), float(p.y), float(p.z))
            if not all(math.isfinite(v) for v in xyz):
                bad += 1
            else:
                coords.append(xyz)
        out["coords"] = coords
        out["bad_coord_n"] = bad
    except Exception as e:
        out["error"] = f"read_fail:{type(e).__name__}:{str(e)[:160]}"
    return out


def center(coords: list[tuple[float, float, float]]) -> tuple[float, float, float]:
    if not coords:
        return (float("nan"), float("nan"), float("nan"))
    n = float(len(coords))
    return tuple(sum(c[i] for c in coords) / n for i in range(3))  # type: ignore[return-value]


def dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    if any(not math.isfinite(v) for v in (*a, *b)):
        return float("nan")
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def min_dist(a: list[tuple[float, float, float]], b: list[tuple[float, float, float]], max_pairs: int) -> float:
    if not a or not b:
        return float("nan")
    if len(a) * len(b) > max_pairs:
        step = max(1, len(b) // max(1, max_pairs // max(1, len(a))))
        b = b[::step]
    best = float("inf")
    for ax, ay, az in a:
        for bx, by, bz in b:
            r2 = (ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2
            if r2 < best:
                best = r2
    return math.sqrt(best) if math.isfinite(best) else float("nan")


def pct(vals: list[float], q: float) -> float | None:
    xs = sorted(float(x) for x in vals if math.isfinite(float(x)))
    if not xs:
        return None
    i = int(round((len(xs) - 1) * q))
    return xs[max(0, min(i, len(xs) - 1))]


def rate(rows: list[dict[str, Any]], key: str) -> float | None:
    if not rows:
        return None
    return sum(1 for r in rows if int(r.get(key, 0)) == 1) / len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Preflight audit raw apo/holo/ligand folders before full CoFlowDock PT production.")
    ap.add_argument("--roots", nargs="+", required=True, help="Raw dataset roots. Each sample may use receptor_apo_prot/receptor_holo_prot or apo/holo file names.")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--limit", type=int, default=0, help="Limit samples per root for smoke audits. 0 means all.")
    ap.add_argument("--max_dist_pairs", type=int, default=2_000_000)
    ap.add_argument("--lig_holo_far_cutoff", type=float, default=8.0)
    ap.add_argument("--center_far_cutoff", type=float, default=60.0)
    ap.add_argument("--ca_overlap_min", type=float, default=0.70)
    ap.add_argument("--huge_protein_atoms", type=int, default=80_000)
    ap.add_argument("--huge_ligand_heavy_atoms", type=int, default=150)
    ap.add_argument("--many_rotatable_bonds", type=int, default=64)
    ap.add_argument("--strict", type=int, default=0, choices=[0, 1], help="Exit non-zero if hard-fail flags are present.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for root_s in args.roots:
        root = Path(root_s).expanduser().resolve()
        samples = iter_sample_dirs(root)
        if int(args.limit) > 0:
            samples = samples[: int(args.limit)]
        valid_ids = read_valid_ids(root)
        print(f"[ROOT] {root} samples={len(samples)} valid_ids={len(valid_ids)}", flush=True)
        for i, sample in enumerate(samples, 1):
            apo_p = pick_first(sample, PDB_APO_NAMES)
            holo_p = pick_first(sample, PDB_HOLO_NAMES)
            lig_p = pick_ligand_sdf(sample)
            apo = pdb_stats(apo_p)
            holo = pdb_stats(holo_p)
            lig = ligand_stats(lig_p)

            ca_min = min(len(apo["ca_keys"]), len(holo["ca_keys"]))
            ca_overlap = len(apo["ca_keys"] & holo["ca_keys"]) / ca_min if ca_min > 0 else 0.0
            lig_holo_min = min_dist(lig["coords"], holo["coords"], int(args.max_dist_pairs))
            lig_center = center(lig["coords"])
            holo_center = center(holo["coords"])
            lig_holo_center_dist = dist(lig_center, holo_center)

            flags: list[str] = []
            if apo_p is None:
                flags.append("missing_apo")
            if holo_p is None:
                flags.append("missing_holo")
            if lig_p is None:
                flags.append("missing_ligand_sdf")
            if int(apo["atom_n"]) <= 0:
                flags.append("apo_no_atoms")
            if int(holo["atom_n"]) <= 0:
                flags.append("holo_no_atoms")
            if int(apo["bad_coord_n"]) > 0 or int(holo["bad_coord_n"]) > 0:
                flags.append("protein_bad_coords")
            if int(lig["rdkit_ok"]) != 1:
                flags.append("lig_rdkit_fail")
            if int(lig["rdkit_ok"]) == 1 and int(lig["sanitize_ok"]) != 1:
                flags.append("lig_sanitize_fail")
            if int(lig.get("training_read_ok", 0)) != 1:
                flags.append("lig_training_read_fail")
            if int(lig["heavy_n"]) <= 0:
                flags.append("lig_no_heavy_atoms")
            if int(lig["has_3d"]) != 1:
                flags.append("lig_no_3d")
            if int(lig["bad_coord_n"]) > 0:
                flags.append("lig_bad_coords")
            if int(lig["mol_n"]) != 1:
                flags.append("lig_mol_n_not_1")
            if int(lig["frag_n"]) not in {1, -1}:
                flags.append("lig_multi_fragment")
            if math.isfinite(lig_holo_min) and lig_holo_min > float(args.lig_holo_far_cutoff):
                flags.append("lig_far_from_holo")
            if math.isfinite(lig_holo_center_dist) and lig_holo_center_dist > float(args.center_far_cutoff):
                flags.append("lig_center_far")
            if ca_overlap < float(args.ca_overlap_min):
                flags.append("apo_holo_low_ca_key_overlap")
            if int(apo["atom_n"]) > int(args.huge_protein_atoms) or int(holo["atom_n"]) > int(args.huge_protein_atoms):
                flags.append("huge_protein")
            if int(lig["heavy_n"]) > int(args.huge_ligand_heavy_atoms):
                flags.append("huge_ligand")
            if int(lig["rot_bond_n"]) > int(args.many_rotatable_bonds):
                flags.append("many_rotatable_bonds")

            rows.append({
                "dataset_root": str(root),
                "dataset": root.name,
                "sample_id": sample.name,
                "in_valid_ids": 1 if (not valid_ids or sample.name in valid_ids) else 0,
                "apo_path": str(apo_p or ""),
                "holo_path": str(holo_p or ""),
                "ligand_sdf": str(lig_p or ""),
                "apo_atoms": apo["atom_n"],
                "holo_atoms": holo["atom_n"],
                "apo_res": apo["res_n"],
                "holo_res": holo["res_n"],
                "apo_ca": apo["ca_n"],
                "holo_ca": holo["ca_n"],
                "apo_chains": apo["chains"],
                "holo_chains": holo["chains"],
                "apo_holo_ca_key_overlap": ca_overlap,
                "lig_rdkit_ok": lig["rdkit_ok"],
                "lig_sanitize_ok": lig["sanitize_ok"],
                "lig_training_read_ok": lig.get("training_read_ok", 0),
                "lig_mol_n": lig["mol_n"],
                "lig_heavy_n": lig["heavy_n"],
                "lig_atom_n": lig["atom_n"],
                "lig_frag_n": lig["frag_n"],
                "lig_rot_bond_n": lig["rot_bond_n"],
                "lig_has_3d": lig["has_3d"],
                "lig_holo_min_dist": lig_holo_min,
                "lig_holo_center_dist": lig_holo_center_dist,
                "lig_error": lig["error"],
                "lig_training_read_error": lig.get("training_read_error", ""),
                "flags": ";".join(flags),
            })
            if i % 1000 == 0:
                print(f"  processed {root.name}: {i}", flush=True)

    fields = list(rows[0].keys()) if rows else []
    flag_rows = [r for r in rows if str(r.get("flags", ""))]
    with (out_dir / "raw_pt_preflight_all.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with (out_dir / "raw_pt_preflight_flags.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(flag_rows)

    hard_flags = {
        "missing_apo", "missing_holo", "missing_ligand_sdf", "apo_no_atoms", "holo_no_atoms",
        "protein_bad_coords", "lig_rdkit_fail", "lig_training_read_fail", "lig_no_heavy_atoms",
        "lig_no_3d", "lig_bad_coords", "lig_far_from_holo", "lig_center_far",
    }
    hard_flags_sorted = sorted(hard_flags)
    ok_ids: list[str] = []
    hard_fail_ids: list[str] = []
    flagged_ids: list[str] = []
    summary: dict[str, Any] = {
        "n": len(rows),
        "flagged_n": len(flag_rows),
        "flagged_frac": len(flag_rows) / len(rows) if rows else None,
        "ok_n": 0,
        "hard_fail_n": 0,
        "hard_flags": hard_flags_sorted,
        "ok_ids_file": "raw_pt_preflight_ok_ids.txt",
        "hard_fail_ids_file": "raw_pt_preflight_hard_fail_ids.txt",
        "flagged_ids_file": "raw_pt_preflight_flagged_ids.txt",
        "flag_counter": {},
        "by_dataset": {},
        "rdkit_available": Chem is not None,
    }
    flag_counter: Counter[str] = Counter()
    hard_fail_n = 0
    for r in rows:
        flags = [x for x in str(r.get("flags", "")).split(";") if x]
        flag_counter.update(flags)
        sample_id = str(r.get("sample_id", ""))
        if flags and sample_id:
            flagged_ids.append(sample_id)
        if any(x in hard_flags for x in flags):
            hard_fail_n += 1
            if sample_id:
                hard_fail_ids.append(sample_id)
        elif sample_id:
            ok_ids.append(sample_id)
    summary["ok_n"] = len(ok_ids)
    summary["hard_fail_n"] = hard_fail_n
    summary["flag_counter"] = dict(flag_counter)
    (out_dir / "raw_pt_preflight_ok_ids.txt").write_text(
        "\n".join(ok_ids) + ("\n" if ok_ids else ""),
        encoding="utf-8",
    )
    (out_dir / "raw_pt_preflight_hard_fail_ids.txt").write_text(
        "\n".join(hard_fail_ids) + ("\n" if hard_fail_ids else ""),
        encoding="utf-8",
    )
    (out_dir / "raw_pt_preflight_flagged_ids.txt").write_text(
        "\n".join(flagged_ids) + ("\n" if flagged_ids else ""),
        encoding="utf-8",
    )

    for ds in sorted({str(r["dataset"]) for r in rows}):
        ds_rows = [r for r in rows if r["dataset"] == ds]
        rot = [float(r["lig_rot_bond_n"]) for r in ds_rows if float(r["lig_rot_bond_n"]) >= 0]
        lig_min = [float(r["lig_holo_min_dist"]) for r in ds_rows if math.isfinite(float(r["lig_holo_min_dist"]))]
        overlap = [float(r["apo_holo_ca_key_overlap"]) for r in ds_rows if math.isfinite(float(r["apo_holo_ca_key_overlap"]))]
        ds_flags = [r for r in ds_rows if str(r.get("flags", ""))]
        summary["by_dataset"][ds] = {
            "n": len(ds_rows),
            "flagged_n": len(ds_flags),
            "flagged_frac": len(ds_flags) / len(ds_rows) if ds_rows else None,
            "lig_rdkit_ok_frac": rate(ds_rows, "lig_rdkit_ok"),
            "lig_sanitize_ok_frac": rate(ds_rows, "lig_sanitize_ok"),
            "lig_training_read_ok_frac": rate(ds_rows, "lig_training_read_ok"),
            "lig_3d_frac": rate(ds_rows, "lig_has_3d"),
            "rot_bond_mean": statistics.mean(rot) if rot else None,
            "rot_bond_p95": pct(rot, 0.95),
            "lig_holo_min_dist_mean": statistics.mean(lig_min) if lig_min else None,
            "lig_holo_min_dist_p95": pct(lig_min, 0.95),
            "apo_holo_ca_overlap_mean": statistics.mean(overlap) if overlap else None,
            "apo_holo_ca_overlap_p05": pct(overlap, 0.05),
        }

    (out_dir / "raw_pt_preflight_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if int(args.strict) and hard_fail_n > 0:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
