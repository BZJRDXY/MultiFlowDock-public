#!/usr/bin/env python3
"""Census official RNP v6 and discover exact-system PLINDER apo candidates.

This stage never admits a pair, creates a pseudo apo, trains, or publishes PT.
Native AHoJ identities are recovered from deposited labels and named-atom
geometry, not the renumbered author fields in RNP's system.cif.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import gemmi
import numpy as np
from rdkit import Chem
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")


def write_jsonl(path, rows):
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False, default=str) + "\n")


def read_rnp_structure(path, derived_dir):
    """Repair evidenced multiline quoted metadata, never atom coordinates.

    Some official files wrap _chem_comp names inside double quotes, which is
    illegal CIF syntax. Join only those physical lines; preserve original files.
    """
    try:
        return gemmi.read_structure(str(path)), path, None
    except ValueError as original_error:
        text = path.read_text()
        lines, pending, joins, in_multiline = [], [], 0, False
        for line in text.splitlines():
            if not pending and line.startswith(";"):
                in_multiline = not in_multiline
            if in_multiline or line.startswith(";"):
                lines.append(line)
                continue
            if pending:
                pending.append(line)
                if sum(v.count('"') for v in pending) % 2 == 0:
                    lines.append(" ".join(pending))
                    joins += len(pending) - 1
                    pending = []
            elif line.count('"') % 2:
                if line.startswith(("ATOM ", "HETATM ", "_atom_site")):
                    raise original_error
                pending = [line]
            else:
                lines.append(line)
        if pending or not joins:
            raise original_error
        repaired = "\n".join(lines) + "\n"
        block = gemmi.cif.read_string(repaired).sole_block()
        # This narrowly scoped lexical repair must leave the atom loop verbatim.
        def atom_loop(content):
            pos = content.index("_atom_site.")
            tail = content[pos:]
            return tail.split("\n#", 1)[0]
        if atom_loop(text) != atom_loop(repaired):
            raise ValueError("CIF_METADATA_REPAIR_CHANGED_ATOM_LOOP")
        st = gemmi.make_structure_from_block(block)
        derived_dir.mkdir(parents=True, exist_ok=True)
        derived = derived_dir / path.name
        derived.write_text(repaired)
        evidence = dict(policy="quoted_metadata_line_join_atom_loop_verbatim_v1", joined_lines=joins,
            source=str(path), derived=str(derived),
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            derived_sha256=hashlib.sha256(derived.read_bytes()).hexdigest())
        return st, derived, evidence


def census(raw, out):
    inputs = json.loads((raw / "inputs.json").read_text())
    with (raw / "annotations.csv").open(newline="") as stream:
        annotations = list(csv.DictReader(stream))
    annotation_by_key = {}
    for row in annotations:
        key = (row["system_id"], row["ligand_instance_chain"])
        if key in annotation_by_key:
            raise ValueError("DUPLICATE_OFFICIAL_INSTANCE:" + str(key))
        annotation_by_key[key] = row
    truth = raw / "extracted/ground_truth"
    systems = {p.name: p for p in truth.iterdir() if p.is_dir()}
    if set(systems) != set(inputs):
        raise ValueError("INPUTS_GROUND_TRUTH_SYSTEM_SET_MISMATCH")
    targets = []
    for system, directory in sorted(systems.items()):
        for name in ("receptor.cif", "system.cif", "sequences.fasta"):
            if not (directory / name).is_file():
                raise FileNotFoundError(directory / name)
        structure_error = None
        try:
            st, system_path, system_repair = read_rnp_structure(directory / "system.cif", out / "normalized_cif" / system)
            receptor, receptor_path, receptor_repair = read_rnp_structure(directory / "receptor.cif", out / "normalized_cif" / system)
        except Exception as exc:
            structure_error = f"{type(exc).__name__}:{exc}"
        for sdf in sorted((directory / "ligand_files").glob("*.sdf")):
            chain = sdf.stem
            annotation = annotation_by_key.get((system, chain))
            row = dict(case_id=system + "__" + chain, system_id=system,
                pdb_id=system.split("__")[0], ligand_instance_chain=chain,
                official_ligand=str(sdf), official_processed_receptor=str(directory / "receptor.cif"),
                official_system=str(directory / "system.cif"), annotation=annotation,
                annotation_status="ANNOTATED" if annotation else "UNANNOTATED_REVIEW",
                proper=annotation["ligand_is_proper"].lower() == "true" if annotation else None,
                status="TARGET_NEEDS_REVIEW")
            try:
                if structure_error:
                    raise ValueError("OFFICIAL_CIF_PARSE_REVIEW:" + structure_error)
                mols = list(Chem.SDMolSupplier(str(sdf), removeHs=False))
                if len(mols) != 1 or mols[0] is None:
                    raise ValueError("SDF_NOT_ONE_VALID_MOLECULE")
                mol = mols[0]
                if mol.GetNumConformers() != 1 or len(st) != 1:
                    raise ValueError("COORDINATE_MODEL_COUNT")
                atom_ids = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
                xyz = mol.GetConformer().GetPositions()[atom_ids]
                elements = [mol.GetAtomWithIdx(i).GetSymbol().upper() for i in atom_ids]
                residues = [r for c in st[0] if c.name == chain for r in c]
                atoms = [a for r in residues for a in r if a.element.name.upper() not in {"H", "D"}]
                if not atoms or len(atoms) != len(xyz) or not np.isfinite(xyz).all():
                    raise ValueError("SDF_SYSTEM_HEAVY_ATOM_COVERAGE")
                distances, indices = cKDTree([list(a.pos) for a in atoms]).query(xyz)
                if max(distances) > .02 or len(set(indices)) != len(atoms):
                    raise ValueError("SDF_SYSTEM_COORDINATE_IDENTITY")
                if any(elements[i] != atoms[int(j)].element.name.upper() for i, j in enumerate(indices)):
                    raise ValueError("SDF_SYSTEM_ELEMENT_MISMATCH")
                row.update(status="EXPERIMENTAL_TARGET_LOCATED", heavy_atom_n=len(atoms),
                    sdf_system_max_coordinate_error_a=float(max(distances)),
                    components=[dict(ccd=r.name, seqid=str(r.seqid), label_chain=r.subchain) for r in residues],
                    receptor_chains=[c.name for c in receptor[0]], system_path=str(system_path),
                    receptor_path=str(receptor_path), cif_syntax_repairs=[e for e in (system_repair,receptor_repair) if e],
                    chemistry_status="SDF_PARSED_NOT_CCD_STEREOCHEMISTRY_ADMITTED")
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}:{exc}"
            targets.append(row)
        if len(targets) % 200 == 0:
            print("[CENSUS]", len(targets), flush=True)
    missing = sorted(set(annotation_by_key) - {(r["system_id"], r["ligand_instance_chain"]) for r in targets})
    summary = dict(systems=len(systems), annotations=len(annotations), sdf_instances=len(targets),
        proper_annotations=sum(r["ligand_is_proper"].lower() == "true" for r in annotations),
        annotation_instances_missing_sdf=missing,
        unannotated_instances=sum(r["annotation"] is None for r in targets),
        unannotated_systems=sorted(set(systems) - {r["system_id"] for r in annotations}),
        target_status=dict(Counter(r["status"] for r in targets)),
        proper_located=sum(r["proper"] is True and r["status"] == "EXPERIMENTAL_TARGET_LOCATED" for r in targets),
        pt_count=0, training=False)
    write_jsonl(out / "targets.jsonl", targets)
    write_json(out / "census.json", summary)
    if missing:
        raise ValueError("ANNOTATION_INSTANCE_MISSING_SDF")
    return targets, summary


def plinder_discover(targets, plinder, out):
    from multiflowdock.plinder_apo_discovery import read_filtered_parquet, parquet_schema_names, select_link_optional_columns
    path = plinder / "links/apo_links.parquet"
    cols = ["reference_system_id", "id"] + select_link_optional_columns(parquet_schema_names(path))
    eligible = [r for r in targets if r["proper"] and r["status"] == "EXPERIMENTAL_TARGET_LOCATED"]
    links = read_filtered_parquet(path, columns=cols, filter_column="reference_system_id",
                                  filter_values=[r["system_id"] for r in eligible])
    by_system = defaultdict(list)
    for link in links:
        if link.get("kind", "apo") == "apo":
            by_system[link["reference_system_id"]].append(link)
    rows = []
    for row in eligible:
        for link in by_system[row["system_id"]]:
            if str(link["id"])[:4].lower() == row["pdb_id"].lower():
                continue
            rows.append(dict(case_id=row["case_id"], system_id=row["system_id"],
                apo_id=link["id"], source="PLINDER_EXACT_SYSTEM", metadata=link,
                status="CANDIDATE_REQUIRES_SITE_CHAIN_ASSEMBLY_CHEMISTRY_VALIDATION"))
    write_jsonl(out / "plinder_links.jsonl", links)
    write_jsonl(out / "apo_candidates.jsonl", rows)
    summary = dict(eligible_targets=len(eligible), linked_systems=sum(bool(v) for v in by_system.values()),
        candidate_rows=len(rows), targets_with_candidates=len({r["case_id"] for r in rows}),
        pt_count=0, status="DISCOVERY_ONLY_NOT_ADMISSION")
    write_json(out / "plinder_summary.json", summary)
    return rows, summary


def native_queries(pdb, targets, out):
    from tools.prepare_dockgen_apo_comparison import download
    from multiflowdock.coflowdock.apo2mol import _kabsch_mobile_to_target
    path = out / "raw_mmcif" / (pdb + ".cif")
    try:
        download("https://files.rcsb.org/download/" + pdb.upper() + ".cif", path)
        st = gemmi.read_structure(str(path))
        if gemmi.cif.as_string(gemmi.cif.read(str(path)).sole_block().find_value("_entry.id")).lower() != pdb:
            raise ValueError("DEPOSITED_ENTRY_ID_MISMATCH")
    except Exception as exc:
        return [dict(case_id=r["case_id"], status="NATIVE_QUERY_RETRY_REQUIRED", error=str(exc)) for r in targets]
    result = []
    for row in targets:
        record = dict(case_id=row["case_id"], status="NATIVE_QUERY_REVIEW", raw_mmcif=str(path), ahoj_query=None)
        try:
            # RNP/PLINDER tokens encode assembly copy + source label chain.
            # Author IDs/positions are accepted only after unique native identity proof.
            match = re.fullmatch(r"[0-9]+\.(.+)", row["ligand_instance_chain"])
            if match is None or len(row["components"]) != 1:
                raise ValueError("MULTICOMPONENT_OR_NONSTANDARD_CHAIN_TOKEN")
            source_label = match.group(1)
            comp = row["components"][0]["ccd"]
            rs = [(c, r) for c in st[0] for r in c if r.subchain == source_label and r.name == comp]
            if len(rs) != 1:
                raise ValueError("NATIVE_LABEL_CCD_INSTANCE_NOT_UNIQUE")
            chain, residue = rs[0]
            processed = gemmi.read_structure(row["system_path"])
            target = [r for c in processed[0] if c.name == row["ligand_instance_chain"] for r in c][0]
            def atom_map(res):
                alts = sorted({a.altloc for a in res if a.altloc not in {"\x00", " "}})
                alt = max(alts, key=lambda x: (sum(a.occ for a in res if a.altloc == x), -ord(x))) if alts else "\x00"
                atoms = [a for a in res if a.element.name.upper() not in {"H", "D"} and a.altloc in {"\x00", " ", alt}]
                mapping = {(a.name, a.element.name.upper()): list(a.pos) for a in atoms}
                if len(mapping) != len(atoms):
                    raise ValueError("NAMED_ATOM_NOT_UNIQUE")
                return mapping
            native, mapped = atom_map(residue), atom_map(target)
            if native.keys() != mapped.keys():
                raise ValueError("NATIVE_PROCESSED_NAMED_ATOM_COVERAGE")
            keys = sorted(native)
            x, y = np.array([native[k] for k in keys]), np.array([mapped[k] for k in keys])
            rotation, translation, rmsd = _kabsch_mobile_to_target(x, y)
            error = float(np.max(np.linalg.norm(x @ rotation.T + translation - y, axis=1)))
            if error > .03:
                raise ValueError("NATIVE_PROCESSED_GEOMETRY_NOT_SAME_INSTANCE")
            position = str(residue.seqid)
            if not re.fullmatch(r"-?\d+", position) or not chain.name.isalnum():
                raise ValueError("NATIVE_QUERY_INSERTION_OR_CHAIN_NOT_EXPRESSIBLE")
            record.update(status="NATIVE_QUERY_RESOLVED", source_label_chain=source_label,
                source_author_chain=chain.name, source_author_residue=position, ccd=comp,
                native_processed_named_atom_fit_rmsd_a=float(rmsd), named_atom_max_error_a=error,
                ahoj_query=f"{pdb} {chain.name} {comp} {position}",
                scope="Native source site discovery only; RNP biological assembly still requires independent validation")
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}:{exc}"
        result.append(record)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--plinder-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--native-workers", type=int, default=4)
    p.add_argument("--native-limit", type=int, default=0, help="0: all proper located targets")
    args = p.parse_args()
    if not 1 <= args.native_workers <= 8 or args.native_limit < 0:
        p.error("invalid bounded worker/count budget")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    out = args.output_dir
    write_json(out / "status.json", dict(status="CENSUS_RUNNING", args=vars(args)))
    targets, summary = census(args.raw_root, out)
    candidates, links = plinder_discover(targets, args.plinder_root, out)
    print("[RNP_CENSUS]", json.dumps(summary), flush=True)
    print("[RNP_PLINDER]", json.dumps(links), flush=True)
    eligible = [r for r in targets if r["proper"] and r["status"] == "EXPERIMENTAL_TARGET_LOCATED"]
    if args.native_limit:
        eligible = eligible[:args.native_limit]
    groups = defaultdict(list)
    for row in eligible:
        groups[row["pdb_id"]].append(row)
    write_json(out / "status.json", dict(status="NATIVE_INSTANCE_RESOLUTION_RUNNING", pdb_entries=len(groups)))
    records = []
    with (out / "native_query_attempts.jsonl").open("w") as ledger, ThreadPoolExecutor(args.native_workers) as pool:
        pending = {pool.submit(native_queries, pdb, rows, out): pdb for pdb, rows in groups.items()}
        for i, future in enumerate(as_completed(pending), 1):
            batch = future.result()
            records.extend(batch)
            for record in batch:
                ledger.write(json.dumps(record) + "\n")
            ledger.flush()
            if i % 25 == 0 or i == len(pending):
                print("[RNP_NATIVE]", i, "/", len(pending), dict(Counter(r["status"] for r in records)), flush=True)
    write_jsonl(out / "native_queries.jsonl", sorted(records, key=lambda r: r["case_id"]))
    write_json(out / "status.json", dict(status="DISCOVERY_PREPARED_NOT_PT", census=summary,
        plinder=links, native_queries=dict(Counter(r["status"] for r in records)), pt_count=0,
        next_action="Validate candidate apo pairs and run native AHoJ discovery; no training launched"))


if __name__ == "__main__":
    main()
