#!/usr/bin/env python3
"""Concurrent PB candidate validation, bounded fallback search, and replacement review."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import threading
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.expand_experimental_apo_candidates import (
    review_entry, search_sequence, entry_ids, _download_one_entry,
    RCSB_ENTRY_MMCIF_BASE_URL, _quality_sort_key, val,
)
from multiflowdock.experimental_apo_selection import is_site_candidate_selectable
from multiflowdock.plinder_apo_discovery import write_json, write_jsonl


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def contact_sequences(holo):
    from scipy.spatial import cKDTree
    tree = cKDTree(holo["ligand_xyz"])
    return sorted({val._sequence(rs) for rs in holo["chains"].values()
        if any(r["atoms"] and min(tree.query(list(r["atoms"].values()))[0]) <= 6 for r in rs)})


def replacement_review(row):
    """Inspect known 7D6O->8J79 provenance; never silently substitute coordinates."""
    import gemmi
    old_dir = Path(row["protein_path"]).parent.parent / "7D6O_MTE"
    evidence = {"new_target": "8j79", "old_benchmark_target": "7d6o",
        "replacement_source": "https://github.com/degrado-lab/PoseBusters-Benchmark",
        "old_official_files": {suffix: str(old_dir / f"7D6O_MTE_{suffix}")
            for suffix in ("protein.pdb", "ligand.sdf")
            if (old_dir / f"7D6O_MTE_{suffix}").is_file()},
        "status": "REFERENCE_INSTANCE_RECONCILIATION_REQUIRED",
        "coordinates_substituted": False}
    structure = gemmi.read_structure(row["membership_file"])
    evidence["membership_mte_instances"] = [
        {"chain": chain.name, "residue": str(res.seqid), "atom_n": len(res)}
        for chain in (structure[0] if len(structure) else []) for res in chain if res.name == "MTE"]
    # Old benchmark coordinates are a different authority. Their availability alone
    # cannot justify assigning them to 8J79 or selecting an arbitrary MTE copy.
    return evidence


def process_target(row, links, get_entry, output, budget):
    target = row["target_pdb_id"]
    folder = output / "targets" / target
    folder.mkdir(parents=True)
    errors, reviewed, searches = [], [], []
    if row["issues"]:
        replacement = replacement_review(row) if target == "8j79" else None
        if replacement:
            write_json(folder / "replacement_review.json", replacement)
        return {"target_pdb_id": target, "selected": None,
                "state": "TARGET_REFERENCE_REVIEW_REQUIRED", "errors": [],
                "reference_issues": row["issues"], "replacement_review": replacement}
    holo = val.load_holo_files(Path(row["protein_path"]), Path(row["ligand_path"]))
    known = sorted({r["apo_pdb_id"] for r in links if r.get("apo_pdb_id")}
                   - {target})
    sources = {entry: "PLINDER" for entry in known}

    def review(entries):
        for entry in entries:
            try:
                values = review_entry(get_entry(entry), entry, target, holo)
                for item in values:
                    item["discovery_source"] = sources[entry]
                    item["benchmark_case_id"] = row["case_id"]
                reviewed.extend(values)
            except Exception as exc:
                errors.append(f"{entry}:{type(exc).__name__}:{exc}")

    review(known)
    # Search all targets lacking links, and those whose known candidates did not
    # yield a sequence/pocket-eligible, screen-empty receptor.
    if not any(r["sequence_pocket_eligible"] and
               not r["component_screen"]["component_review_required"] for r in reviewed):
        sequences = contact_sequences(holo)
        if not sequences:
            errors.append("NO_CONTACT_CHAIN_SEQUENCE:cannot_run_sequence_search")
        for sequence in sequences:
            try:
                searches.append(search_sequence(sequence, budget + len(known) + 1))
            except Exception as exc:
                errors.append(f"{type(exc).__name__}:{exc}")
        # Do not spend the new-entry budget on already reviewed PLINDER entries.
        filtered = [{**s, "result_set": [r for r in s.get("result_set", [])
                     if r["identifier"].lower() not in known]} for s in searches]
        entries = entry_ids(filtered, target, budget)
        sources.update({entry: "RCSB_SEQUENCE_SEARCH" for entry in entries})
        review(entries)
    eligible = [r for r in reviewed if is_site_candidate_selectable(r)]
    chosen = min(eligible, key=_quality_sort_key) if eligible else None
    write_jsonl(folder / "searches.jsonl", searches)
    write_jsonl(folder / "reviewed_candidates.jsonl", reviewed)
    return {"target_pdb_id": target, "selected": chosen, "errors": errors,
            "known_entry_n": len(known), "reviewed_row_n": len(reviewed),
            "state": "PROVISIONAL_SELECTED" if chosen else
                "INCOMPLETE_ERRORS" if errors else "NO_ELIGIBLE_IN_BOUNDED_POOL"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discovery-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reuse-mmcif-dir", type=Path, action="append", default=[])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-entries-per-target", type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8 or not 1 <= args.max_entries_per_target <= 100:
        parser.error("workers 1..8, entry budget 1..100 required")
    rows = read_rows(args.discovery_dir / "posebusters_targets.jsonl")
    if len(rows) != 308 or len({r["target_pdb_id"] for r in rows}) != 308:
        raise ValueError("EXPECTED_308_UNIQUE_TARGETS")
    links = defaultdict(list)
    for row in read_rows(args.discovery_dir / "discovery/apo_candidates.jsonl"):
        links[row["target_pdb_id"]].append(row)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    mutex, locks = threading.Lock(), {}

    def get_entry(entry):
        with mutex:
            lock = locks.setdefault(entry, threading.Lock())
        with lock:
            for directory in args.reuse_mmcif_dir:
                path = directory / f"{entry}.cif.gz"
                if path.is_file():
                    val._load_entry(path, entry)  # read-only; never repair 363 files
                    return path
            path = output / "candidate_mmcif" / f"{entry}.cif.gz"
            _download_one_entry(entry_id=entry, destination=path,
                base_url=RCSB_ENTRY_MMCIF_BASE_URL, timeout_sec=60, retries=3,
                opener=urllib.request.urlopen)
            return path

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(process_target, row, links[row["target_pdb_id"]], get_entry,
                            output, args.max_entries_per_target): row for row in rows}
        for job in as_completed(jobs):
            row = jobs[job]
            try:
                result = job.result()
            except Exception as exc:
                result = {"target_pdb_id": row["target_pdb_id"], "selected": None,
                          "state": "PROCESSING_FAILED", "errors": [f"{type(exc).__name__}:{exc}"]}
            results.append(result)
            folder = output / "targets" / row["target_pdb_id"]
            folder.mkdir(parents=True, exist_ok=True)
            write_json(folder / "result.json", result)
            print(f"[PB_APO] done={len(results)}/308 target={row['target_pdb_id']} state={result['state']}", flush=True)
    results.sort(key=lambda r: r["target_pdb_id"])
    selected = [r["selected"] for r in results if r["selected"]]
    write_jsonl(output / "target_results.jsonl", results)
    write_jsonl(output / "provisional_primary_pairs.jsonl", selected)
    summary = {"target_n": 308, "provisional_primary_n": len(selected),
        "screen_empty_n": sum(not r["component_screen"]["component_review_required"] for r in selected),
        "targets_with_errors_n": sum(bool(r["errors"]) for r in results),
        "reference_review_n": sum(r["state"] == "TARGET_REFERENCE_REVIEW_REQUIRED" for r in results),
        "semantics": "Provisional ASU site screening, not final apo admission; no Boltz; no model/PT changes",
        "historical_pair_pool": "Not yet separately queried; PLINDER and RCSB used"}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    return 1 if summary["targets_with_errors_n"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
