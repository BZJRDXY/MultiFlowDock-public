from __future__ import annotations

import csv
import hashlib
import json
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from multiflowdock.data_v2_candidate.apobind_authority_sources import (
    RCSB_ENTRY_MMCIF_BASE_URL,
    _download_one_entry,
)


_LEDGER_FILES = (
    "summary.json",
    "target_summary.tsv",
    "plinder_apo_candidates.jsonl",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError(f"JSONL_OBJECT_REQUIRED:{path}:line={line_no}")
            rows.append(row)
    return rows


def select_plinder_only_apo_entries(
    ledger_dir: str | Path,
    *, include_existing_targets: bool = False,
) -> list[dict[str, Any]]:
    """Select unique apo PDB entries for targets lacking a local apo pair.

    This deliberately does not rank links or select a primary apo. All PLINDER
    candidates for the relevant targets remain traceable in ``links``.
    """

    ledger = Path(ledger_dir).expanduser().resolve()
    target_summary = ledger / "target_summary.tsv"
    candidates_path = ledger / "plinder_apo_candidates.jsonl"
    if not target_summary.is_file():
        raise FileNotFoundError(target_summary)
    if not candidates_path.is_file():
        raise FileNotFoundError(candidates_path)

    selected_targets: set[str] = set()
    with target_summary.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            target_id = str(row.get("target_pdb_id", "")).strip().lower()
            existing_n = int(row.get("existing_complete_pair_n", 0) or 0)
            plinder_n = int(row.get("plinder_link_n", 0) or 0)
            if plinder_n > 0 and (include_existing_targets or existing_n == 0):
                selected_targets.add(target_id)

    grouped: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl(candidates_path):
        target_id = str(row.get("target_pdb_id", "")).strip().lower()
        if target_id not in selected_targets:
            continue
        apo_id = str(row.get("apo_pdb_id_hint", "")).strip().lower()
        if len(apo_id) != 4 or not apo_id[0].isdigit() or not apo_id.isalnum():
            raise ValueError(f"INVALID_PLINDER_APO_PDB_ID:{apo_id!r}")
        link = {
            "target_pdb_id": target_id,
            "reference_system_id": str(row.get("reference_system_id", "")),
            "apo_chain_id_hint": str(row.get("apo_chain_id_hint", "")),
            "candidate_id": str(row.get("candidate_id", "")),
        }
        entry = grouped.setdefault(
            apo_id,
            {
                "apo_pdb_id": apo_id,
                "links": [],
            },
        )
        if link not in entry["links"]:
            entry["links"].append(link)

    covered_targets = {
        link["target_pdb_id"]
        for entry in grouped.values()
        for link in entry["links"]
    }
    if covered_targets != selected_targets:
        missing = sorted(selected_targets - covered_targets)
        raise ValueError("PLINDER_ONLY_TARGETS_MISSING_LINK_ROWS:" + ",".join(missing))

    result = []
    for apo_id in sorted(grouped):
        entry = grouped[apo_id]
        entry["links"] = sorted(
            entry["links"],
            key=lambda item: (
                item["target_pdb_id"],
                item["reference_system_id"],
                item["apo_chain_id_hint"],
                item["candidate_id"],
            ),
        )
        entry["target_n"] = len({item["target_pdb_id"] for item in entry["links"]})
        result.append(entry)
    return result


def _snapshot_ledger(source: Path, destination: Path) -> dict[str, str]:
    destination.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for name in _LEDGER_FILES:
        src = source / name
        dst = destination / name
        if not src.is_file():
            raise FileNotFoundError(src)
        source_hash = _sha256(src)
        if dst.exists():
            if _sha256(dst) != source_hash:
                raise FileExistsError(f"LEDGER_SNAPSHOT_CONTENT_MISMATCH:{dst}")
        else:
            shutil.copy2(src, dst)
        hashes[name] = source_hash
    return hashes


def download_plinder_only_apo_entries(
    *,
    ledger_dir: str | Path,
    output_root: str | Path,
    workers: int = 16,
    timeout_sec: float = 60.0,
    retries: int = 3,
    base_url: str = RCSB_ENTRY_MMCIF_BASE_URL,
    opener: Callable[..., Any] = urllib.request.urlopen,
    include_existing_targets: bool = False,
    reuse_mmcif_dir: str | Path | None = None,
) -> dict[str, Any]:
    ledger = Path(ledger_dir).expanduser().resolve()
    root = Path(output_root).expanduser().resolve()
    workers = int(workers)
    retries = int(retries)
    if workers < 1 or workers > 24:
        raise ValueError("workers must be in [1, 24]")
    if retries < 1:
        raise ValueError("retries must be >= 1")

    entries = select_plinder_only_apo_entries(ledger, include_existing_targets=include_existing_targets)
    if not entries:
        raise ValueError("NO_PLINDER_ONLY_APO_ENTRIES_SELECTED")
    root.mkdir(parents=True, exist_ok=True)
    source_hashes = _snapshot_ledger(ledger, root / "source_ledger")

    manifest_path = root / "plinder_only_candidate_manifest.jsonl"
    manifest_text = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in entries
    )
    if manifest_path.exists():
        if manifest_path.read_text(encoding="utf-8") != manifest_text:
            raise FileExistsError(f"CANDIDATE_MANIFEST_CONTENT_MISMATCH:{manifest_path}")
    else:
        manifest_path.write_text(manifest_text, encoding="utf-8")

    mmcif_root = root / "candidate_mmcif"
    mmcif_root.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, Any]] = {}

    def run_one(entry: dict[str, Any]) -> dict[str, Any]:
        apo_id = entry["apo_pdb_id"]
        try:
            destination = mmcif_root / f"{apo_id}.cif.gz"
            if reuse_mmcif_dir is not None and not destination.exists():
                previous = Path(reuse_mmcif_dir) / destination.name
                if previous.is_file():
                    shutil.copy2(previous, destination)
            downloaded = _download_one_entry(
                entry_id=apo_id,
                destination=destination,
                base_url=base_url,
                timeout_sec=float(timeout_sec),
                retries=retries,
                opener=opener,
            )
            return {
                "apo_pdb_id": apo_id,
                "status": "READY",
                "target_n": entry["target_n"],
                **downloaded,
            }
        except Exception as exc:
            return {
                "apo_pdb_id": apo_id,
                "status": "FAILED",
                "target_n": entry["target_n"],
                "error": f"{type(exc).__name__}:{exc}",
            }

    with ThreadPoolExecutor(max_workers=min(workers, len(entries))) as pool:
        futures = {pool.submit(run_one, entry): entry["apo_pdb_id"] for entry in entries}
        for future in as_completed(futures):
            result = future.result()
            results[result["apo_pdb_id"]] = result

    results_path = root / "download_results.jsonl"
    results_text = "".join(
        json.dumps(results[apo_id], ensure_ascii=False, sort_keys=True) + "\n"
        for apo_id in sorted(results)
    )
    results_path.write_text(results_text, encoding="utf-8")

    failed = [row for row in results.values() if row["status"] != "READY"]
    target_ids = {
        link["target_pdb_id"] for entry in entries for link in entry["links"]
    }
    summary = {
        "contract": "coflowdock-experimental-apo-raw-download-v1",
        "scope": ("all_targets_with_plinder_candidates" if include_existing_targets else
                  "targets_without_existing_complete_pair_and_with_plinder_candidates"),
        "primary_apo_selected": False,
        "target_n": len(target_ids),
        "unique_apo_pdb_entry_n": len(entries),
        "ready_n": len(entries) - len(failed),
        "failed_n": len(failed),
        "failed_apo_pdb_ids": sorted(row["apo_pdb_id"] for row in failed),
        "source_ledger_sha256": source_hashes,
        "candidate_manifest_sha256": _sha256(manifest_path),
        "candidate_mmcif_dir": str(mmcif_root),
    }
    (root / "download_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary
