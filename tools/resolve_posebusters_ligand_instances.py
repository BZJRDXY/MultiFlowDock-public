#!/usr/bin/env python3
"""Resolve official PoseBusters ligand instances in raw complex structures.

This is a local, read-only preparation step.  It writes a JSONL evidence file
and never edits the supplied structures or the existing apo ledgers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multiflowdock.posebusters_targets import resolve_posebusters_ligand_instance


def _case_parts(path: Path) -> tuple[str, str]:
    stem = path.name[:-len("_ligand.sdf")]
    if "_" not in stem:
        raise ValueError(f"INVALID_OFFICIAL_LIGAND_NAME:{path.name}")
    pdb, ccd = stem.split("_", 1)
    return pdb.lower(), ccd.upper()


def _raw_path(raw_dir: Path, pdb_id: str, ccd_id: str) -> Path:
    case = f"{pdb_id}_{ccd_id}".lower()
    matches = sorted(p for p in raw_dir.rglob("*.pdb") if p.stem.lower() == case)
    if len(matches) == 1:
        return matches[0]
    if not matches:
        return raw_dir / f"{pdb_id}_MISSING.pdb"
    # PoseBusters raw files are keyed by PDB ID, but preserve ambiguity rather
    # than guessing when a caller has copied multiple versions locally.
    raise ValueError(f"RAW_COMPLEX_AMBIGUOUS:{pdb_id}:{[p.name for p in matches]}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case-id", action="append", default=[],
                        help="Optional case id such as 6YJA_2BA; repeatable")
    args = parser.parse_args()
    if not args.official_dir.is_dir() or not args.raw_dir.is_dir():
        parser.error("official-dir and raw-dir must exist")
    selected = {value.upper() for value in args.case_id}
    # Official PoseBusters keeps one directory per case.
    files = sorted(args.official_dir.rglob("*_ligand.sdf"))
    if selected:
        files = [path for path in files if path.name[:-len("_ligand.sdf")].upper() in selected]
    if not files:
        parser.error("NO_OFFICIAL_SINGULAR_LIGANDS")
    missing = selected - {p.name[:-len("_ligand.sdf")].upper() for p in files}
    if missing:
        parser.error(f"OFFICIAL_CASES_MISSING:{sorted(missing)}")
    failed = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        for index, ligand_path in enumerate(files, start=1):
            pdb_id, ccd_id = _case_parts(ligand_path)
            row: dict[str, Any] = {
                "case_id": f"{pdb_id.upper()}_{ccd_id}",
                "official_ligand_path": str(ligand_path.resolve()),
            }
            try:
                raw_path = _raw_path(args.raw_dir, pdb_id, ccd_id)
                row.update(resolve_posebusters_ligand_instance(raw_path, ligand_path, ccd_id))
            except Exception as exc:
                row.update({"status": "ERROR", "reason": f"{type(exc).__name__}:{exc}"})
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            stream.flush()
            failed += row["status"] != "EXACT"
            print(f"[INSTANCE_RESOLVE] {index}/{len(files)} {row['case_id']} {row['status']}", flush=True)
    print(f"[OUTPUT] {args.output}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
