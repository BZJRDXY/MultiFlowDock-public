"""Unify existing apo--holo pairs and PLINDER apo-link candidates.

This module inventories candidate evidence only.  It does not copy structures,
download mmCIF files, select a primary apo, or certify scientific suitability.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .plinder_apo_discovery import load_target_ids, normalize_pdb_id


PDB_HEADER_ID_RE = re.compile(r"^[0-9][A-Za-z0-9]{3}$")


def pdb_header_id(path: str | Path) -> str | None:
    """Read the official PDB HEADER idCode when present."""
    path = Path(path)
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle):
            if line.startswith("HEADER"):
                token = line[62:66].strip() if len(line) >= 66 else ""
                if PDB_HEADER_ID_RE.fullmatch(token):
                    return token.lower()
            if line_number >= 199:
                break
    return None


def _first_existing(paths: Iterable[Path]) -> Path | None:
    return next((path for path in paths if path.is_file()), None)


def _pair_row(
    *,
    target_pdb_id: str,
    source: str,
    raw_sample_id: str,
    sample_dir: Path,
    apo_path: Path | None,
    apo_alternate_path: Path | None,
    holo_path: Path | None,
    ligand_paths: Sequence[Path],
    holo_system_id: str | None,
) -> dict[str, Any]:
    complete = bool(
        apo_path is not None
        and apo_path.is_file()
        and holo_path is not None
        and holo_path.is_file()
        and len(ligand_paths) == 1
    )
    problems: list[str] = []
    if apo_path is None or not apo_path.is_file():
        problems.append("APO_FILE_MISSING")
    if holo_path is None or not holo_path.is_file():
        problems.append("HOLO_FILE_MISSING")
    if len(ligand_paths) == 0:
        problems.append("LIGAND_FILE_MISSING")
    elif len(ligand_paths) > 1:
        problems.append("MULTIPLE_LIGAND_FILES")
    return {
        "target_pdb_id": target_pdb_id,
        "source": source,
        "candidate_kind": "EXISTING_LOCAL_PAIR",
        "candidate_id": f"{source}:{raw_sample_id}",
        "raw_sample_id": raw_sample_id,
        "sample_dir": str(sample_dir.resolve()),
        "holo_system_id": holo_system_id,
        "reference_system_id": None,
        "apo_pdb_id_hint": pdb_header_id(apo_path) if apo_path else None,
        "apo_chain_id_hint": None,
        "apo_path": str(apo_path.resolve()) if apo_path and apo_path.is_file() else None,
        "apo_alternate_path": (
            str(apo_alternate_path.resolve())
            if apo_alternate_path and apo_alternate_path.is_file()
            else None
        ),
        "holo_path": str(holo_path.resolve()) if holo_path and holo_path.is_file() else None,
        "ligand_path": str(ligand_paths[0].resolve()) if len(ligand_paths) == 1 else None,
        "existing_local_structure": True,
        "raw_pair_complete": complete,
        "problems": problems,
        "validation_state": (
            "EXISTING_PAIR_FILES_COMPLETE_SCIENTIFIC_VALIDATION_PENDING"
            if complete
            else "EXISTING_PAIR_FILES_INCOMPLETE"
        ),
        "primary_apo_selected": False,
    }


def inventory_apobind_pairs(
    root: str | Path, target_ids: Sequence[str]
) -> list[dict[str, Any]]:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"APOBIND_ROOT_NOT_DIRECTORY:{root}")
    sample_root = root / "v2019-other-PL" if (root / "v2019-other-PL").is_dir() else root
    targets = set(target_ids)
    rows: list[dict[str, Any]] = []
    for sample_dir in sorted((p for p in sample_root.iterdir() if p.is_dir()), key=lambda p: p.name):
        target = normalize_pdb_id(sample_dir.name)
        if target not in targets:
            continue
        raw_id = sample_dir.name
        apo_original = sample_dir / f"{raw_id}_apo.pdb"
        apo_added = sample_dir / f"{raw_id}_apo_added.pdb"
        apo = _first_existing((apo_original, apo_added))
        alternate = apo_added if apo == apo_original and apo_added.is_file() else apo_original if apo == apo_added and apo_original.is_file() else None
        holo = _first_existing(
            (sample_dir / f"{raw_id}_protein_nowat.pdb", sample_dir / f"{raw_id}_protein.pdb")
        )
        ligand = sample_dir / f"{raw_id}_ligand.sdf"
        rows.append(
            _pair_row(
                target_pdb_id=target,
                source="APOBIND_RAW",
                raw_sample_id=raw_id,
                sample_dir=sample_dir,
                apo_path=apo,
                apo_alternate_path=alternate,
                holo_path=holo,
                ligand_paths=[ligand] if ligand.is_file() else [],
                holo_system_id=None,
            )
        )
    return rows


def inventory_apo2mol_pairs(
    root: str | Path, target_ids: Sequence[str]
) -> list[dict[str, Any]]:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"APO2MOL_ROOT_NOT_DIRECTORY:{root}")
    sample_root = root / "data_folder" if (root / "data_folder").is_dir() else root
    targets = set(target_ids)
    rows: list[dict[str, Any]] = []
    for sample_dir in sorted((p for p in sample_root.iterdir() if p.is_dir()), key=lambda p: p.name):
        target = normalize_pdb_id(sample_dir.name.split("__", 1)[0])
        if target not in targets:
            continue
        ligands = sorted(
            p for p in sample_dir.glob("*.sdf") if p.is_file() and not p.name.startswith(".")
        )
        rows.append(
            _pair_row(
                target_pdb_id=target,
                source="APO2MOL_RAW",
                raw_sample_id=sample_dir.name,
                sample_dir=sample_dir,
                apo_path=_first_existing((sample_dir / "receptor_apo_prot.pdb",)),
                apo_alternate_path=None,
                holo_path=_first_existing((sample_dir / "receptor_holo_prot.pdb",)),
                ligand_paths=ligands,
                holo_system_id=sample_dir.name,
            )
        )
    return rows


def load_plinder_candidates(
    report_dir: str | Path, target_ids: Sequence[str]
) -> list[dict[str, Any]]:
    report_dir = Path(report_dir)
    path = report_dir / "apo_candidates.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"PLINDER_APO_CANDIDATES_NOT_FOUND:{path}")
    targets = set(target_ids)
    rows: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw_line.strip():
            continue
        payload = json.loads(raw_line)
        target = normalize_pdb_id(payload.get("target_pdb_id"))
        if target is None:
            raise ValueError(f"PLINDER_CANDIDATE_TARGET_INVALID:{path}:{line_number}")
        if target not in targets:
            continue
        apo_pdb = normalize_pdb_id(payload.get("apo_pdb_id"))
        chain = str(payload.get("apo_chain_id") or "").strip() or None
        rows.append(
            {
                "target_pdb_id": target,
                "source": "PLINDER_APO_LINK",
                "candidate_kind": "REMOTE_STRUCTURE_CANDIDATE",
                "candidate_id": (
                    f"PLINDER_APO_LINK:{payload.get('reference_system_id')}:"
                    f"{payload.get('link_id')}"
                ),
                "raw_sample_id": None,
                "sample_dir": None,
                "holo_system_id": payload.get("reference_system_id"),
                "reference_system_id": payload.get("reference_system_id"),
                "apo_pdb_id_hint": apo_pdb,
                "apo_chain_id_hint": chain,
                "apo_path": None,
                "apo_alternate_path": None,
                "holo_path": None,
                "ligand_path": None,
                "existing_local_structure": False,
                "raw_pair_complete": False,
                "problems": [],
                "validation_state": "DOWNLOAD_AND_SCIENTIFIC_VALIDATION_PENDING",
                "primary_apo_selected": False,
                "plinder_link_fields": payload.get("link_fields", {}),
            }
        )
    return rows


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def build_experimental_apo_candidate_ledger(
    *,
    ids_path: str | Path,
    apobind_root: str | Path,
    apo2mol_root: str | Path,
    plinder_report_dir: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"OUTPUT_ALREADY_EXISTS:{output_dir}")
    inventory = load_target_ids(ids_path)
    if inventory.invalid_records:
        raise ValueError(f"TARGET_ID_LIST_HAS_INVALID_ROWS:{len(inventory.invalid_records)}")
    targets = list(inventory.unique_ids)
    existing = inventory_apobind_pairs(apobind_root, targets) + inventory_apo2mol_pairs(
        apo2mol_root, targets
    )
    plinder = load_plinder_candidates(plinder_report_dir, targets)
    rows = sorted(
        existing + plinder,
        key=lambda row: (str(row["target_pdb_id"]), str(row["source"]), str(row["candidate_id"])),
    )
    by_target: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_target[str(row["target_pdb_id"])].append(row)

    target_rows: list[dict[str, Any]] = []
    for target in targets:
        candidates = by_target.get(target, [])
        complete_existing = [
            row for row in candidates if row["candidate_kind"] == "EXISTING_LOCAL_PAIR" and row["raw_pair_complete"]
        ]
        plinder_rows = [row for row in candidates if row["source"] == "PLINDER_APO_LINK"]
        sources = sorted({str(row["source"]) for row in candidates})
        if complete_existing:
            state = "EXISTING_PAIR_AVAILABLE_VALIDATION_PENDING"
        elif plinder_rows:
            state = "PLINDER_CANDIDATE_AVAILABLE_DOWNLOAD_PENDING"
        else:
            state = "NO_CANDIDATE_FROM_CURRENT_SOURCES"
        target_rows.append(
            {
                "target_pdb_id": target,
                "source_names": ";".join(sources),
                "apobind_complete_pair_n": sum(
                    row["source"] == "APOBIND_RAW" and row["raw_pair_complete"] for row in candidates
                ),
                "apo2mol_complete_pair_n": sum(
                    row["source"] == "APO2MOL_RAW" and row["raw_pair_complete"] for row in candidates
                ),
                "existing_complete_pair_n": len(complete_existing),
                "plinder_link_n": len(plinder_rows),
                "unique_plinder_apo_pdb_chain_n": len(
                    {
                        (row["apo_pdb_id_hint"], row["apo_chain_id_hint"])
                        for row in plinder_rows
                        if row["apo_pdb_id_hint"] and row["apo_chain_id_hint"]
                    }
                ),
                "candidate_n": len(candidates),
                "ledger_state": state,
            }
        )

    state_counts = Counter(row["ledger_state"] for row in target_rows)
    summary = {
        "contract": "pdbbind-timesplit-experimental-apo-candidate-ledger-v1",
        "read_only": True,
        "primary_apo_selected": False,
        "target_n": len(targets),
        "candidate_n": len(rows),
        "existing_pair_candidate_n": len(existing),
        "existing_complete_pair_candidate_n": sum(row["raw_pair_complete"] for row in existing),
        "plinder_link_candidate_n": len(plinder),
        "target_with_existing_complete_pair_n": state_counts[
            "EXISTING_PAIR_AVAILABLE_VALIDATION_PENDING"
        ],
        "target_with_only_plinder_candidate_n": state_counts[
            "PLINDER_CANDIDATE_AVAILABLE_DOWNLOAD_PENDING"
        ],
        "target_without_current_candidate_n": state_counts[
            "NO_CANDIDATE_FROM_CURRENT_SOURCES"
        ],
        "inputs": {
            "ids_path": str(Path(ids_path).resolve()),
            "apobind_root": str(Path(apobind_root).resolve()),
            "apo2mol_root": str(Path(apo2mol_root).resolve()),
            "plinder_report_dir": str(Path(plinder_report_dir).resolve()),
        },
        "limitations": [
            "Existing files are paired-dataset evidence, not a completed sequence/pocket/occupancy validation.",
            "PLINDER links require raw mmCIF download and scientific validation.",
            "No primary apo is selected and no source structure is modified.",
        ],
    }
    output_dir.mkdir(parents=True)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_jsonl(output_dir / "candidate_ledger.jsonl", rows)
    _write_jsonl(output_dir / "existing_pair_candidates.jsonl", existing)
    _write_jsonl(output_dir / "plinder_apo_candidates.jsonl", plinder)
    fields = tuple(target_rows[0].keys()) if target_rows else ("target_pdb_id",)
    with (output_dir / "target_summary.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(target_rows)
    return summary
