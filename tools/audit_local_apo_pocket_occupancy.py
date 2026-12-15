#!/usr/bin/env python3
"""Recompute pocket mapping and site occupancy for downloaded apo candidates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import gemmi
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multiflowdock import experimental_apo_validation as val
from multiflowdock.posebusters_targets import (
    _sdf_heavy_atoms,
    resolve_posebusters_ligand_instance,
)
from tools.expand_experimental_apo_candidates import review_entry


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _protein_residue_rows(structure: gemmi.Structure, model_index: int = 1) -> dict[str, list[dict[str, Any]]]:
    chains: dict[str, list[dict[str, Any]]] = {}
    for chain in structure[model_index - 1]:
        rows: list[dict[str, Any]] = []
        for residue in chain:
            info = gemmi.find_tabulated_residue(residue.name)
            if not info.is_amino_acid():
                continue
            for atom in residue:
                rows.append(
                    {
                        "auth_chain": chain.name,
                        "label_chain": chain.name,
                        "auth_seq_id": str(residue.seqid.num),
                        "ins_code": residue.seqid.icode.strip(),
                        "comp_id": residue.name,
                        "atom_name": atom.name,
                        "is_protein": True,
                        "alt_id": atom.altloc.replace("\x00", ""),
                        "model": str(model_index),
                        "occupancy": atom.occ,
                        "element": atom.element.name,
                        "x": atom.pos.x,
                        "y": atom.pos.y,
                        "z": atom.pos.z,
                    }
                )
        if rows:
            chains[chain.name] = rows
    return chains


def _load_posebusters_holo(
    path: Path, preferred_protein_chain: str | None,
    official_ligand_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    structure = gemmi.read_structure(str(path))
    if not structure:
        raise ValueError(f"POSEBUSTERS_COMPLEX_EMPTY:{path}")
    ligand_code = path.stem.split("_", 1)[1].upper()
    canonical_instance = None
    if official_ligand_path is not None:
        canonical_instance = resolve_posebusters_ligand_instance(path, official_ligand_path, ligand_code)
        if canonical_instance["status"] != "EXACT":
            raise ValueError(f"POSEBUSTERS_CANONICAL_INSTANCE_NOT_EXACT:{canonical_instance['reason']}")
    model_index = canonical_instance["model"] if canonical_instance else 1
    ligand_instances: list[tuple[str, str, np.ndarray]] = []
    for chain in structure[model_index - 1]:
        for residue in chain:
            if residue.name.upper() != ligand_code:
                continue
            xyz = np.asarray(
                [
                    [atom.pos.x, atom.pos.y, atom.pos.z]
                    for atom in residue
                    if atom.element.name.upper() not in {"H", "D"}
                ],
                dtype=np.float64,
            )
            if len(xyz):
                ligand_instances.append((chain.name, str(residue.seqid), xyz))
    protein_rows = _protein_residue_rows(structure, model_index)
    chains = {chain_id: val._protein_residues(rows) for chain_id, rows in protein_rows.items()}
    if not chains:
        raise ValueError(f"POSEBUSTERS_PROTEIN_EMPTY:{path}")
    selected_protein_chain = preferred_protein_chain
    protein_chain_fallback = False
    if selected_protein_chain not in protein_rows and len(protein_rows) == 1:
        selected_protein_chain = next(iter(protein_rows))
        protein_chain_fallback = True
    if selected_protein_chain not in protein_rows:
        raise ValueError(
            f"POSEBUSTERS_HOLO_PROTEIN_CHAIN_NOT_FOUND:{path}:"
            f"requested={preferred_protein_chain}:available={sorted(protein_rows)}"
        )
    protein_xyz = np.asarray(
        [
            [float(row[axis]) for axis in ("x", "y", "z")]
            for row in protein_rows[selected_protein_chain]
            if str(row["element"]).upper() not in {"H", "D"}
        ]
    )
    tree = cKDTree(protein_xyz)
    if official_ligand_path is not None:
        if canonical_instance.get("status") != "EXACT":
            raise ValueError(
                f"POSEBUSTERS_CANONICAL_INSTANCE_NOT_EXACT:{path}:{official_ligand_path}:"
                f"{canonical_instance.get('status')}:{canonical_instance.get('reason')}")
        ligand_chain = str(canonical_instance["auth_chain_id"])
        ligand_residue = str(canonical_instance["auth_residue_id"])
        # The official singular SDF is the authoritative coordinate frame.
        # Raw-coordinate resolution above proves which instance it belongs to.
        elements, coords = _sdf_heavy_atoms(official_ligand_path)
        ligand_xyz = np.asarray(coords, dtype=np.float64)
        ligand_instances = [(ligand_chain, ligand_residue, ligand_xyz)]
    ranked = sorted(
        (
            float(np.min(tree.query(xyz)[0])),
            chain,
            residue,
            xyz,
        )
        for chain, residue, xyz in ligand_instances
    )
    if not ranked:
        raise ValueError(f"POSEBUSTERS_LIGAND_INSTANCE_MISSING:{path}:{ligand_code}")
    min_distance, ligand_chain, ligand_residue, ligand_xyz = ranked[0]
    if len(ranked) > 1 and abs(ranked[1][0] - min_distance) < 1e-6:
        raise ValueError(
            f"POSEBUSTERS_LIGAND_INSTANCE_DISTANCE_TIE:{path}:{ligand_code}:"
            f"{[(distance, chain, residue) for distance, chain, residue, _ in ranked]}"
        )
    metadata = {
            "ligand_code": ligand_code,
            "ligand_chain": ligand_chain,
            "ligand_residue": ligand_residue,
            "selected_protein_chain": selected_protein_chain,
            "protein_chain_fallback_used": protein_chain_fallback,
            "ligand_to_selected_protein_min_distance_a": min_distance,
            "ligand_instance_candidates": [
                {"min_distance_a": distance, "chain": chain, "residue": residue}
                for distance, chain, residue, _ in ranked
            ],
        }
    if canonical_instance is not None:
        metadata["canonical_instance_resolution"] = canonical_instance
        contact_chains = canonical_instance["contact_polymer_chains"]
        if selected_protein_chain not in contact_chains:
            raise ValueError(f"CANDIDATE_HOLO_CHAIN_OUTSIDE_OFFICIAL_SITE:{selected_protein_chain}:{contact_chains}")
        chains = {key: value for key, value in chains.items() if key in contact_chains}
    return (
        {
            "chains": chains,
            "model_index": model_index,
            "ligand_xyz": ligand_xyz,
            "protein_path": str(path),
            "ligand_path": str(official_ligand_path or path),
        },
        metadata,
    )


def _load_holo(
    target: dict[str, Any], requested_holo_chain: str | None,
    official_ligand_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    local = target["raw_local"]
    if target["dataset"] == "PoseBustersV2":
        return _load_posebusters_holo(
            Path(local["complex_pdb"]), requested_holo_chain, official_ligand_path)
    protein = Path(local["protein_pdb"])
    ligand = Path(local["ligand_sdf"])
    # Parse the V2000 coordinate block directly.  This avoids RDKit's Windows
    # non-ASCII path limitation and keeps the geometry audit independent from
    # molecule sanitisation, which is irrelevant to the transferred pocket.
    lines = ligand.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 4 or "V2000" not in lines[3]:
        raise ValueError(f"PDBBIND_LIGAND_V2000_REQUIRED:{ligand}")
    try:
        atom_n = int(lines[3][0:3])
    except ValueError as exc:
        raise ValueError(f"PDBBIND_LIGAND_COUNTS_UNREADABLE:{ligand}") from exc
    atoms: list[list[float]] = []
    for line in lines[4 : 4 + atom_n]:
        element = line[31:34].strip().upper()
        if element in {"H", "D"}:
            continue
        atoms.append([float(line[0:10]), float(line[10:20]), float(line[20:30])])
    xyz = np.asarray(atoms, dtype=np.float64)
    if not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError(f"PDBBIND_LIGAND_COORDINATES_INVALID:{ligand}")
    structure = gemmi.read_structure(str(protein))
    chains = {
        chain_id: val._protein_residues(rows)
        for chain_id, rows in _protein_residue_rows(structure).items()
    }
    if not chains:
        raise ValueError(f"PDBBIND_PROTEIN_EMPTY:{protein}")
    return {
        "chains": chains,
        "ligand_xyz": xyz,
        "protein_path": str(protein),
        "ligand_path": str(ligand),
    }, {}


def _candidate_match(
    reviewed: list[dict[str, Any]], row: dict[str, Any], holo: dict[str, Any]
) -> tuple[dict[str, Any] | None, bool]:
    fields = str(row["candidate_id"]).split(":")
    requested_holo = fields[-1]
    label = str(row.get("apo_label_chain_id") or "")
    fallback = False
    holo_chain = requested_holo
    if holo_chain not in holo["chains"] and len(holo["chains"]) == 1:
        holo_chain = next(iter(holo["chains"]))
        fallback = True
    matches = [
        candidate
        for candidate in reviewed
        if str(candidate.get("apo_label_chain_id") or "") == label
        and str(candidate.get("selected_holo_author_chain_id") or "") == holo_chain
    ]
    if len(matches) == 1:
        return matches[0], fallback
    return None, fallback


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--priority", type=Path, required=True)
    parser.add_argument("--target-ledger", type=Path, required=True)
    parser.add_argument("--apo-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-rank", type=int, default=1)
    parser.add_argument(
        "--posebusters-official-dir", type=Path,
        help="Official PoseBusters case root; fixes multi-instance target selection",
    )
    args = parser.parse_args()

    targets = {
        (row["dataset"], row["target_id"]): row
        for row in _read_jsonl(args.target_ledger)
    }
    priority = [
        row
        for row in _read_jsonl(args.priority)
        if int(row.get("priority_rank", 999)) <= args.max_rank
    ]
    if any(row["dataset"] == "PoseBustersV2" for row in priority) and args.posebusters_official_dir is None:
        parser.error("--posebusters-official-dir is required for PoseBusters records")
    holo_cache: dict[tuple[str, ...], tuple[dict[str, Any], dict[str, Any]]] = {}
    entry_cache: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    official_ligands: dict[str, Path] = {}
    if args.posebusters_official_dir is not None:
        if not args.posebusters_official_dir.is_dir():
            raise FileNotFoundError(args.posebusters_official_dir)
        official_ligands = {
            p.name[:-len("_ligand.sdf")].lower(): p
            for p in args.posebusters_official_dir.rglob("*_ligand.sdf")
        }
    output: list[dict[str, Any]] = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stream = args.output.open("w", encoding="utf-8")
    for index, row in enumerate(priority, start=1):
        print(
            f"[LOCAL_APO_AUDIT] {index}/{len(priority)} "
            f"{row['dataset']} {row['target_id']} {row['candidate_id']}",
            flush=True,
        )
        key = (row["dataset"], row["target_id"])
        result: dict[str, Any] = {
            "dataset": row["dataset"],
            "target_id": row["target_id"],
            "priority_rank": row.get("priority_rank"),
            "candidate_id": row["candidate_id"],
            "apo_pdb_id": row["apo_pdb_id"],
            "status": "OK",
            "errors": [],
        }
        try:
            apo_path = args.apo_dir / f"{str(row['apo_pdb_id']).lower()}.cif"
            if not apo_path.is_file():
                raise FileNotFoundError(apo_path)
            requested_holo_chain = str(row["candidate_id"]).rsplit(":", 1)[-1]
            holo_key = (row["dataset"], row["target_id"], requested_holo_chain)
            official_ligand_path = None
            if row["dataset"] == "PoseBustersV2":
                local_case = Path(targets[key]["raw_local"]["complex_pdb"]).stem.lower()
                official_ligand_path = official_ligands.get(local_case)
                if official_ligand_path is None:
                    raise FileNotFoundError(
                        f"POSEBUSTERS_OFFICIAL_LIGAND_MISSING:{local_case}")
            holo_key = (row["dataset"], row["target_id"], requested_holo_chain,
                        str(official_ligand_path or ""))
            if holo_key not in holo_cache:
                holo_cache[holo_key] = _load_holo(targets[key], requested_holo_chain, official_ligand_path)
            holo, holo_meta = holo_cache[holo_key]
            review_key = (row["dataset"], row["target_id"], str(apo_path))
            reviewed = entry_cache.get(review_key)
            if reviewed is None:
                reviewed = review_entry(
                    apo_path,
                    str(row["apo_pdb_id"]).lower(),
                    row["target_id"],
                    holo,
                )
                entry_cache[review_key] = reviewed
            candidate, fallback = _candidate_match(reviewed, row, holo)
            if candidate is None:
                raise ValueError("EXACT_CANDIDATE_CHAIN_COMPARISON_NOT_FOUND")
            result.update(candidate)
            result["priority_rank"] = row.get("priority_rank")
            result["requested_candidate_id"] = row["candidate_id"]
            result["holo_chain_fallback_used"] = fallback
            result["local_holo_metadata"] = holo_meta
            if "canonical_instance_resolution" in holo_meta:
                result["holo_target_instance_confirmed"] = True
                result["holo_contact_chains"] = holo_meta["canonical_instance_resolution"]["contact_polymer_chains"]
                # Holo instance identity does not establish apo assembly identity.
                result["apo_contact_chain_mapping_complete"] = None
        except Exception as exc:
            result["status"] = "ERROR"
            result["errors"].append(f"{type(exc).__name__}:{exc}")
        output.append(result)
        stream.write(json.dumps(result, ensure_ascii=False) + "\n")
        stream.flush()
    stream.close()
    ok = [row for row in output if row["status"] == "OK"]
    print("[ROWS]", len(output))
    print("[OK]", len(ok))
    print("[ERROR]", len(output) - len(ok))
    print(
        "[SCREEN_EMPTY]",
        sum(
            row.get("comparison", {}).get("occupancy_status")
            == "NONE_NEAR_TRANSFERRED_LIGAND"
            for row in ok
        ),
    )
    print("[OUTPUT]", args.output)
    return 1 if len(ok) != len(output) else 0


if __name__ == "__main__":
    raise SystemExit(main())
