from __future__ import annotations

import argparse
import csv
import json
import os
import uuid
from pathlib import Path
from typing import Any

from multiflowdock.data_v2.aidocking import load_authority_manifest
from multiflowdock.data_v2.apobind_authority import _ligand_decision_for_closure
from multiflowdock.data_v2_candidate.identity import sha256_file
from multiflowdock.data_v2_candidate.selection import load_fixed_sample_manifest


MERGE_CONTRACT = "coflowdock-apobind-authority-repair-merge-v1"
MERGE_TRUST_CONTRACT = "coflowdock-apobind-authority-trust-chain-v1"


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _unique_by(rows: list[dict[str, Any]], key: str, *, label: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        value = str(row.get(key, "")).strip()
        if not value or value in result:
            raise ValueError(f"{label}_EMPTY_OR_DUPLICATE_ID:{value!r}")
        result[value] = row
    return result


def _atomic_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def merge_authority_repair(
    *,
    base_manifest: str | Path,
    base_failures: str | Path,
    repair_manifest: str | Path,
    repair_failures: str | Path,
    repair_fixed_manifest: str | Path,
    historical_closure_tsv: str | Path,
    output_root: str | Path,
) -> dict[str, Any]:
    base_manifest = Path(base_manifest).expanduser().resolve()
    base_failures = Path(base_failures).expanduser().resolve()
    repair_manifest = Path(repair_manifest).expanduser().resolve()
    repair_failures = Path(repair_failures).expanduser().resolve()
    repair_fixed_manifest = Path(repair_fixed_manifest).expanduser().resolve()
    historical_closure_tsv = Path(historical_closure_tsv).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()
    for path in (
        base_manifest,
        base_failures,
        repair_manifest,
        repair_failures,
        repair_fixed_manifest,
        historical_closure_tsv,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    if output_root.exists():
        raise FileExistsError(f"APOBIND_REPAIR_MERGE_OUTPUT_EXISTS:{output_root}")

    # Validate all authority rows and all referenced artifacts before merging.
    base_loaded = load_authority_manifest(base_manifest)
    repair_loaded = load_authority_manifest(repair_manifest)
    base_rows = _unique_by(_jsonl(base_manifest), "raw_sample_id", label="BASE_AUTHORITY")
    repair_rows = _unique_by(
        _jsonl(repair_manifest), "raw_sample_id", label="REPAIR_AUTHORITY"
    )
    if set(base_rows) != set(base_loaded) or set(repair_rows) != set(repair_loaded):
        raise RuntimeError("AUTHORITY_LOADER_AND_RAW_ROWS_DISAGREE")
    overlap = sorted(set(base_rows) & set(repair_rows))
    if overlap:
        raise ValueError(f"BASE_REPAIR_AUTHORITY_OVERLAP:{overlap[:10]}")

    base_failure_rows = _unique_by(
        _jsonl(base_failures), "sample_id", label="BASE_FAILURE"
    )
    repair_failure_rows = _unique_by(
        _jsonl(repair_failures), "sample_id", label="REPAIR_FAILURE"
    )
    repair_ids, repair_fixed_sha = load_fixed_sample_manifest(repair_fixed_manifest)
    repair_id_set = set(repair_ids)
    if not repair_id_set <= set(base_failure_rows):
        raise ValueError("REPAIR_FIXED_IDS_NOT_SUBSET_OF_BASE_FAILURES")
    repair_outcome_ids = set(repair_rows) | set(repair_failure_rows)
    if repair_outcome_ids != repair_id_set:
        raise ValueError(
            "REPAIR_OUTCOME_COVERAGE_MISMATCH:"
            f"missing={sorted(repair_id_set - repair_outcome_ids)}:"
            f"extra={sorted(repair_outcome_ids - repair_id_set)}"
        )

    final_rows = dict(base_rows)
    final_rows.update(repair_rows)
    final_failures = {
        sample_id: row
        for sample_id, row in base_failure_rows.items()
        if sample_id not in repair_id_set
    }
    final_failures.update(repair_failure_rows)
    with historical_closure_tsv.open("r", encoding="utf-8", newline="") as handle:
        closure_rows = list(csv.DictReader(handle, delimiter="\t"))
    closure = _unique_by(closure_rows, "sample_id", label="HISTORICAL_CLOSURE")
    for sample_id, row in final_failures.items():
        if sample_id not in closure:
            raise ValueError(f"FINAL_FAILURE_MISSING_FROM_HISTORICAL_CLOSURE:{sample_id}")
        source = closure[sample_id]
        row["p0_status"] = str(source.get("p0_status", ""))
        row["p05_status"] = str(source.get("p05_status", ""))
        row["component_code"] = str(source.get("component_code", ""))
        row["historical_component_instance_uid"] = str(
            source.get("component_instance_uid", "")
        )
        row["ligand_decision_status"] = _ligand_decision_for_closure(source)
    if set(final_rows) & set(final_failures):
        raise RuntimeError("FINAL_AUTHORITY_FAILURE_OVERLAP")
    original_universe = set(base_rows) | set(base_failure_rows)
    if (set(final_rows) | set(final_failures)) != original_universe:
        raise RuntimeError("FINAL_AUTHORITY_UNIVERSE_CHANGED")

    output_root.mkdir(parents=True)
    authority_path = output_root / "authority_manifest.jsonl"
    failures_path = output_root / "failures.jsonl"
    _atomic_text(
        authority_path,
        "".join(
            json.dumps(final_rows[sample_id], sort_keys=True) + "\n"
            for sample_id in sorted(final_rows)
        ),
    )
    _atomic_text(
        failures_path,
        "".join(
            json.dumps(final_failures[sample_id], sort_keys=True) + "\n"
            for sample_id in sorted(final_failures)
        ),
    )
    loaded_final = load_authority_manifest(authority_path)
    if set(loaded_final) != set(final_rows):
        raise RuntimeError("FINAL_AUTHORITY_POSTWRITE_VALIDATION_FAILED")

    conflict_ids = sorted(
        sample_id
        for sample_id, row in final_failures.items()
        if str(row.get("stereo_disposition", "")) == "CONFLICT"
    )
    unresolved_ids = sorted(set(final_failures) - set(conflict_ids))
    _atomic_text(
        output_root / "excluded_stereo_conflict_ids.txt",
        "".join(f"{sample_id}\n" for sample_id in conflict_ids),
    )
    _atomic_text(
        output_root / "unresolved_ids.txt",
        "".join(f"{sample_id}\n" for sample_id in unresolved_ids),
    )
    disposition_lines = ["sample_id\tstatus\tstereo_disposition\treason"]
    for sample_id in sorted(original_universe):
        if sample_id in final_rows:
            disposition_lines.append(f"{sample_id}\tPASS\tPASS\t")
        else:
            row = final_failures[sample_id]
            disposition_lines.append(
                "\t".join(
                    [
                        sample_id,
                        "FAIL",
                        str(row.get("stereo_disposition", "")),
                        str(row.get("reason", "")).replace("\t", " ").replace("\n", " "),
                    ]
                )
            )
    _atomic_text(output_root / "final_disposition.tsv", "\n".join(disposition_lines) + "\n")

    status = "PASS" if not final_failures else "PASS_WITH_EXCLUSIONS"
    summary = {
        "contract_version": MERGE_CONTRACT,
        "status": status,
        "original_selected_n": len(original_universe),
        "base_pass_n": len(base_rows),
        "base_fail_n": len(base_failure_rows),
        "repair_selected_n": len(repair_id_set),
        "repair_pass_n": len(repair_rows),
        "repair_fail_n": len(repair_failure_rows),
        "final_pass_n": len(final_rows),
        "final_fail_n": len(final_failures),
        "excluded_stereo_conflict_n": len(conflict_ids),
        "unresolved_n": len(unresolved_ids),
        "repair_fixed_manifest_sha256": repair_fixed_sha,
        "base_manifest_sha256": sha256_file(base_manifest),
        "base_failures_sha256": sha256_file(base_failures),
        "repair_manifest_sha256": sha256_file(repair_manifest),
        "repair_failures_sha256": sha256_file(repair_failures),
        "historical_closure_tsv_sha256": sha256_file(historical_closure_tsv),
        "authority_manifest": str(authority_path),
        "authority_manifest_sha256": sha256_file(authority_path),
        "failures": str(failures_path),
        "failures_sha256": sha256_file(failures_path),
    }
    summary_path = output_root / "summary.json"
    _atomic_text(summary_path, json.dumps(summary, indent=2, sort_keys=True) + "\n")
    evidence = {
        path.name: sha256_file(path)
        for path in sorted(output_root.iterdir())
        if path.is_file() and path.name != "evidence_hashes.json"
    }
    _atomic_text(
        output_root / "evidence_hashes.json",
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
    )
    trust_manifest = {
        "contract_version": MERGE_TRUST_CONTRACT,
        "producer_contract": MERGE_CONTRACT,
        "status": status,
        "original_selected_n": len(original_universe),
        "final_pass_n": len(final_rows),
        "final_fail_n": len(final_failures),
        "coverage_ok": len(final_rows) + len(final_failures) == len(original_universe),
        "authority_manifest": authority_path.name,
        "authority_manifest_sha256": sha256_file(authority_path),
        "summary": summary_path.name,
        "summary_sha256": sha256_file(summary_path),
        "evidence_hashes": "evidence_hashes.json",
        "evidence_hashes_sha256": sha256_file(output_root / "evidence_hashes.json"),
    }
    _atomic_text(
        output_root / "authority_merge_manifest.json",
        json.dumps(trust_manifest, indent=2, sort_keys=True) + "\n",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Merge a bounded APObind authority repair into an immutable base run."
    )
    parser.add_argument("--base-manifest", required=True)
    parser.add_argument("--base-failures", required=True)
    parser.add_argument("--repair-manifest", required=True)
    parser.add_argument("--repair-failures", required=True)
    parser.add_argument("--repair-fixed-manifest", required=True)
    parser.add_argument("--historical-closure-tsv", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    summary = merge_authority_repair(
        base_manifest=args.base_manifest,
        base_failures=args.base_failures,
        repair_manifest=args.repair_manifest,
        repair_failures=args.repair_failures,
        repair_fixed_manifest=args.repair_fixed_manifest,
        historical_closure_tsv=args.historical_closure_tsv,
        output_root=args.output_root,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
