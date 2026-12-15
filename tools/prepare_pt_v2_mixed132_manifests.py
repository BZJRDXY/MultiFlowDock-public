#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


FIXED4 = ("3bwf", "3cst", "3fy0", "3zp9")


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON_OBJECT_REQUIRED:{path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        value = json.loads(text)
        if not isinstance(value, dict):
            raise TypeError(f"JSONL_OBJECT_REQUIRED:{path}:line={line_number}")
        rows.append(dict(value))
    return rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_jsonl(path: Path, rows: list[Mapping[str, Any]]) -> None:
    payload = "".join(
        json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n"
        for row in rows
    )
    path.write_text(payload, encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze V7 positive64 + negative64 build controls and retain the "
            "four metal-coordination Torsion controls as explicit seed-unsupported evidence."
        )
    )
    parser.add_argument("--v7-evidence-dir", required=True)
    parser.add_argument("--aidocking-root", action="append", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    evidence = Path(args.v7_evidence_dir).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    roots = [Path(value).expanduser().resolve() for value in args.aidocking_root]
    if len(roots) != 2:
        raise ValueError(f"MIXED132_REQUIRES_EXACTLY_TWO_AIDOCKING_ROOTS:{len(roots)}")
    positive_path = evidence / "mixed_smoke_manifest.jsonl"
    negative_path = evidence / "mixed_smoke_negative_controls.jsonl"
    verification_path = evidence / "root_verification.json"
    for path in (positive_path, negative_path, verification_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    positive = _read_jsonl(positive_path)
    negative = _read_jsonl(negative_path)
    if len(positive) != 64 or len(negative) != 64:
        raise ValueError(
            f"V7_MIXED_MANIFEST_SIZE_MISMATCH:positive={len(positive)}:negative={len(negative)}"
        )
    positive_keys = {
        (str(row.get("root_build_uid", "")), str(row.get("raw_sample_id", "")))
        for row in positive
    }
    negative_keys = {
        (str(row.get("root_build_uid", "")), str(row.get("raw_sample_id", "")))
        for row in negative
    }
    if len(positive_keys) != len(positive) or len(negative_keys) != len(negative):
        raise ValueError("V7_MIXED_MANIFEST_DUPLICATE_ROWS")
    if positive_keys & negative_keys:
        raise ValueError("V7_POSITIVE_NEGATIVE_MANIFEST_OVERLAP")

    verification = _read_json(verification_path)
    verification_rows = verification.get("roots")
    if not isinstance(verification_rows, list):
        raise TypeError("V7_ROOT_VERIFICATION_ROWS_REQUIRED")
    verified_by_uid = {
        str(row.get("root_build_uid", "")): dict(row)
        for row in verification_rows
        if isinstance(row, Mapping)
    }

    root_records: list[dict[str, Any]] = []
    root_samples_by_id: dict[
        str, list[tuple[int, int, dict[str, Any], str]]
    ] = {}
    for root_index, root in enumerate(roots):
        manifest_path = root / "root_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        manifest = _read_json(manifest_path)
        root_uid = str(manifest.get("root_build_uid", ""))
        if not root_uid or root_uid not in verified_by_uid:
            raise ValueError(f"AIDOCKING_ROOT_NOT_BOUND_TO_V7_EVIDENCE:{root}")
        manifest_sha = _sha256(manifest_path)
        verified = verified_by_uid[root_uid]
        expected_hashes = {
            str(verified.get("root_manifest_sha256_before", "")),
            str(verified.get("root_manifest_sha256_after", "")),
            str(verified.get("root_manifest_sha256", "")),
        }
        expected_hashes.discard("")
        if expected_hashes and manifest_sha not in expected_hashes:
            raise ValueError(
                f"AIDOCKING_ROOT_MANIFEST_CHANGED_SINCE_V7:{root}:{manifest_sha}"
            )
        samples = manifest.get("samples")
        if not isinstance(samples, list):
            raise TypeError(f"AIDOCKING_ROOT_SAMPLES_REQUIRED:{root}")
        for source_index, row in enumerate(samples):
            if not isinstance(row, Mapping):
                raise TypeError(f"AIDOCKING_ROOT_SAMPLE_ROW_REQUIRED:{root}:{source_index}")
            raw_id = str(row.get("raw_sample_id", ""))
            sample_uid = str(row.get("sample_uid", ""))
            if not raw_id or not sample_uid:
                raise ValueError(f"AIDOCKING_ROOT_SAMPLE_IDENTITY_MISSING:{root}:{source_index}")
            root_samples_by_id.setdefault(raw_id, []).append(
                (root_index, source_index, dict(row), root_uid)
            )
        root_records.append(
            {
                "root_index": root_index,
                "root": str(root),
                "root_build_uid": root_uid,
                "root_manifest_sha256": manifest_sha,
                "dataset": str(manifest.get("dataset", "")),
                "release": str(manifest.get("release", "")),
            }
        )

    unsupported_rows: list[dict[str, Any]] = []
    for raw_id in FIXED4:
        matches = root_samples_by_id.get(raw_id, [])
        if not matches:
            raise ValueError(f"TORSION_FIXED4_NOT_FOUND:{raw_id}")
        if len(matches) != 1:
            raise ValueError(f"TORSION_FIXED4_AMBIGUOUS_ACROSS_ROOTS:{raw_id}")
        root_index, source_index, source_row, root_uid = matches[0]
        key = (root_uid, raw_id)
        if key in positive_keys or key in negative_keys:
            raise ValueError(f"TORSION_FIXED4_ALREADY_IN_V7_MIXED128:{raw_id}")
        root_record = root_records[root_index]
        unsupported_rows.append(
            {
                "dataset": root_record["dataset"],
                "release": root_record["release"],
                "raw_sample_id": raw_id,
                "sample_uid": str(source_row["sample_uid"]),
                "root_build_uid": root_uid,
                "root_index": root_index,
                "source_index": source_index,
                "smoke_role": "TORSION_V3_FIXED4_TOPOLOGY_PASS_SEED_UNSUPPORTED",
                "preflight_pt_builder_admission": "FULL_PT_UNSUPPORTED_SEED_CHEMISTRY",
                "would_fail_current_pt_builder": True,
                "would_fail_current_pt_builder_reasons": [
                    "UNSUPPORTED_METAL_COORDINATION_SEED_CHEMISTRY"
                ],
                "bucket_memberships": [
                    "TORSION:V3_FIXED4_REGRESSION",
                    "SEED:UNSUPPORTED_METAL_COORDINATION",
                ],
            }
        )

    if len(unsupported_rows) != 4:
        raise AssertionError(len(unsupported_rows))
    output.mkdir(parents=True, exist_ok=False)
    _write_jsonl(output / "positive64_all_roots.jsonl", positive)
    _write_jsonl(output / "negative64_all_roots.jsonl", negative)
    _write_jsonl(output / "unsupported_seed_chemistry4.jsonl", unsupported_rows)
    per_root_counts: list[dict[str, int]] = []
    for record in root_records:
        root_uid = str(record["root_build_uid"])
        positive_shard = [
            row
            for row in positive
            if str(row.get("root_build_uid", "")) == root_uid
        ]
        negative_shard = [
            row
            for row in negative
            if str(row.get("root_build_uid", "")) == root_uid
        ]
        if not positive_shard or not negative_shard:
            raise ValueError(
                "MIXED132_EMPTY_ROOT_SHARD:"
                f"root={record['root_index']}:positive={len(positive_shard)}:"
                f"negative={len(negative_shard)}"
            )
        _write_jsonl(
            output / f"positive64_root{record['root_index']}.jsonl",
            positive_shard,
        )
        _write_jsonl(
            output / f"negative64_root{record['root_index']}.jsonl",
            negative_shard,
        )
        per_root_counts.append(
            {
                "root_index": int(record["root_index"]),
                "n_positive": len(positive_shard),
                "n_negative": len(negative_shard),
            }
        )
    summary = {
        "contract": "coflowdock-pt-v2-mixed128-plus4-unsupported-selection-v2",
        "v7_evidence_dir": str(evidence),
        "v7_positive_manifest_sha256": _sha256(positive_path),
        "v7_negative_manifest_sha256": _sha256(negative_path),
        "n_positive_v7": len(positive),
        "n_torsion_fixed4_seed_unsupported": len(unsupported_rows),
        "n_positive_build": len(positive),
        "n_negative_fail_closed": len(negative),
        "n_total_evidence_rows": len(positive) + len(negative) + len(unsupported_rows),
        "fixed4": list(FIXED4),
        "roots": root_records,
        "per_root_counts": per_root_counts,
    }
    if summary["n_total_evidence_rows"] != 132:
        raise AssertionError(summary)
    summary_path = output / "selection_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        "[PASS] PT V2 selection frozen positive_build=64 negative=64 "
        "seed_unsupported=4 evidence_total=132"
    )
    print(f"[OUTPUT] {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
