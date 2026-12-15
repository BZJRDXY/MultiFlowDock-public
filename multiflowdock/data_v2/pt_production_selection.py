from __future__ import annotations

import json
import os
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from multiflowdock.data_v2_candidate.identity import (
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
)
from multiflowdock.data_v2.publication_paths import SERVER_PT_CACHE_PARENT


PT_V2_PRODUCTION_SELECTION_CONTRACT = (
    "coflowdock-pt-v2-production-selection-v1"
)
V7_PREFLIGHT_CONTRACT = "coflowdock-aidocking-v2-pt-preflight-v7-lightweight"
FROZEN_V7_CONTENT_TREE_SHA256 = (
    "c42ec4d4ac7923edabc4e2286976bd9ff5325c6d1ff1b50e2fa9ecd38e186662"
)
PT_V2_PRODUCTION_ADMISSION_PROFILE = (
    "generator-training-full-flex-manifest5-v1"
)
FIXED_UNSUPPORTED_SEED_CHEMISTRY = ("3bwf", "3cst", "3fy0", "3zp9")


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON_OBJECT_REQUIRED:{path}")
    return dict(value)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        value = json.loads(text)
        if not isinstance(value, Mapping):
            raise TypeError(f"JSONL_OBJECT_REQUIRED:{path}:line={line_number}")
        rows.append(dict(value))
    return rows


def _json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
        + b"\n"
    )


def _jsonl_bytes(rows: Sequence[Mapping[str, object]]) -> bytes:
    return b"".join(canonical_json_bytes(dict(row)) + b"\n" for row in rows)


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _require_output_root(
    path: Path,
    *,
    allow_nonserver_output: bool,
) -> Path:
    path = path.expanduser().resolve()
    if path.exists():
        raise FileExistsError(f"PT_V2_PRODUCTION_OUTPUT_ALREADY_EXISTS:{path}")
    if not allow_nonserver_output and os.name != "nt":
        parent = SERVER_PT_CACHE_PARENT.resolve()
        try:
            relative = path.relative_to(parent)
        except ValueError as exc:
            raise ValueError(
                f"PT_V2_PRODUCTION_OUTPUT_OUTSIDE_CACHE:{path}"
            ) from exc
        if len(relative.parts) != 1:
            raise ValueError(
                "PT_V2_PRODUCTION_OUTPUT_MUST_BE_DIRECT_CACHE_CHILD:"
                f"{path}"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _validate_v7_evidence(evidence_dir: Path) -> dict[str, Any]:
    summary_path = evidence_dir / "summary.json"
    audit_path = evidence_dir / "sample_audit.jsonl"
    roots_path = evidence_dir / "root_verification.json"
    hashes_path = evidence_dir / "evidence_hashes.json"
    for path in (summary_path, audit_path, roots_path, hashes_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    summary = _read_json(summary_path)
    evidence_hashes = _read_json(hashes_path)
    if str(summary.get("contract", "")) != V7_PREFLIGHT_CONTRACT:
        raise ValueError("PT_V2_PRODUCTION_V7_SUMMARY_CONTRACT_MISMATCH")
    if str(evidence_hashes.get("contract", "")) != V7_PREFLIGHT_CONTRACT:
        raise ValueError("PT_V2_PRODUCTION_V7_HASH_CONTRACT_MISMATCH")
    semantic_hashes = evidence_hashes.get("semantic_file_sha256")
    if not isinstance(semantic_hashes, Mapping):
        raise TypeError("PT_V2_PRODUCTION_V7_SEMANTIC_HASHES_REQUIRED")
    normalized_hashes = {
        str(name): str(digest) for name, digest in semantic_hashes.items()
    }
    for required in ("summary.json", "sample_audit.jsonl", "root_verification.json"):
        if required not in normalized_hashes:
            raise ValueError(f"PT_V2_PRODUCTION_V7_HASH_MISSING:{required}")
    for name, expected in normalized_hashes.items():
        path = evidence_dir / name
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(
                "PT_V2_PRODUCTION_V7_SEMANTIC_HASH_MISMATCH:"
                f"{name}:expected={expected}:actual={actual}"
            )
    tree_hash = sha256_bytes(canonical_json_bytes(normalized_hashes))
    if tree_hash != str(
        evidence_hashes.get("deterministic_content_tree_sha256", "")
    ):
        raise ValueError("PT_V2_PRODUCTION_V7_CONTENT_TREE_HASH_MISMATCH")
    if not bool(summary.get("audit_inventory_complete")):
        raise ValueError("PT_V2_PRODUCTION_REQUIRES_COMPLETE_V7_INVENTORY")
    if str(summary.get("execution_scope", "")) != "FULL_INVENTORY":
        raise ValueError("PT_V2_PRODUCTION_REQUIRES_FULL_V7_SCOPE")
    if int(summary.get("sample_fail_count", -1)) != 0:
        raise ValueError("PT_V2_PRODUCTION_V7_SAMPLE_FAILURES_PRESENT")
    return {
        "summary": summary,
        "rows": _read_jsonl(audit_path),
        "root_verification": _read_json(roots_path),
        "evidence_hashes": evidence_hashes,
        "evidence_hashes_sha256": sha256_file(hashes_path),
        "deterministic_content_tree_sha256": tree_hash,
    }


def _load_bound_roots(
    roots: Sequence[Path],
    verification: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    verification_rows = verification.get("roots")
    if not isinstance(verification_rows, list):
        raise TypeError("PT_V2_PRODUCTION_V7_ROOT_ROWS_REQUIRED")
    verified_by_uid = {
        str(row.get("root_build_uid", "")): dict(row)
        for row in verification_rows
        if isinstance(row, Mapping) and str(row.get("root_build_uid", ""))
    }
    if len(verified_by_uid) != len(verification_rows):
        raise ValueError("PT_V2_PRODUCTION_V7_ROOT_UID_INVALID_OR_DUPLICATE")
    root_records: list[dict[str, Any]] = []
    source_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for root_index, root in enumerate(roots):
        root = root.expanduser().resolve()
        manifest_path = root / "root_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        manifest = _read_json(manifest_path)
        root_uid = str(manifest.get("root_build_uid", ""))
        if not root_uid or root_uid not in verified_by_uid:
            raise ValueError(f"PT_V2_PRODUCTION_ROOT_NOT_BOUND_TO_V7:{root}")
        manifest_hash = sha256_file(manifest_path)
        verified = verified_by_uid[root_uid]
        accepted_hashes = {
            str(verified.get(name, ""))
            for name in (
                "root_manifest_sha256",
                "root_manifest_sha256_before",
                "root_manifest_sha256_after",
            )
            if str(verified.get(name, ""))
        }
        if accepted_hashes != {manifest_hash}:
            raise ValueError(
                "PT_V2_PRODUCTION_AIDOCKING_ROOT_CHANGED_SINCE_V7:"
                f"{root}:{manifest_hash}"
            )
        samples = manifest.get("samples")
        if not isinstance(samples, list):
            raise TypeError(f"PT_V2_PRODUCTION_ROOT_SAMPLES_REQUIRED:{root}")
        for source_index, row in enumerate(samples):
            if not isinstance(row, Mapping):
                raise TypeError(
                    f"PT_V2_PRODUCTION_ROOT_SAMPLE_ROW_REQUIRED:{root}:{source_index}"
                )
            raw_id = str(row.get("raw_sample_id", ""))
            sample_uid = str(row.get("sample_uid", ""))
            key = (root_uid, raw_id)
            if not raw_id or not sample_uid or key in source_by_key:
                raise ValueError(
                    f"PT_V2_PRODUCTION_ROOT_SAMPLE_IDENTITY_INVALID:{root}:{raw_id}"
                )
            source_by_key[key] = {
                "dataset": str(manifest.get("dataset", "")),
                "release": str(manifest.get("release", "")),
                "root_index": root_index,
                "source_index": source_index,
                "raw_sample_id": raw_id,
                "sample_uid": sample_uid,
                "root_build_uid": root_uid,
            }
        root_records.append(
            {
                "dataset": str(manifest.get("dataset", "")),
                "release": str(manifest.get("release", "")),
                "root_index": root_index,
                "root": str(root),
                "root_build_uid": root_uid,
                "root_manifest_sha256": manifest_hash,
                "n_samples": len(samples),
            }
        )
    if len(root_records) != len(verified_by_uid):
        raise ValueError(
            "PT_V2_PRODUCTION_ROOT_SET_DOES_NOT_CLOSE_V7:"
            f"provided={len(root_records)}:verified={len(verified_by_uid)}"
        )
    return root_records, source_by_key


def _compile_selection(
    *,
    audit_rows: Sequence[Mapping[str, Any]],
    root_records: Sequence[Mapping[str, Any]],
    source_by_key: Mapping[tuple[str, str], Mapping[str, Any]],
    expected_total: int,
    expected_lightweight_blockers: int,
    expected_seed_unsupported: int,
    expected_admitted: int,
) -> dict[str, Any]:
    if len(audit_rows) != expected_total or len(source_by_key) != expected_total:
        raise ValueError(
            "PT_V2_PRODUCTION_TOTAL_COUNT_MISMATCH:"
            f"audit={len(audit_rows)}:root={len(source_by_key)}:"
            f"expected={expected_total}"
        )
    audit_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in audit_rows:
        root_uid = str(row.get("root_build_uid", ""))
        raw_id = str(row.get("raw_sample_id", ""))
        key = (root_uid, raw_id)
        if not root_uid or not raw_id or key in audit_by_key:
            raise ValueError(f"PT_V2_PRODUCTION_V7_ROW_IDENTITY_INVALID:{key}")
        source = source_by_key.get(key)
        if source is None:
            raise ValueError(f"PT_V2_PRODUCTION_V7_ROW_NOT_IN_ROOT:{key}")
        if str(row.get("sample_uid", "")) != str(source["sample_uid"]):
            raise ValueError(f"PT_V2_PRODUCTION_SAMPLE_UID_MISMATCH:{key}")
        if str(row.get("audit_status", "")) != "PASS":
            raise ValueError(f"PT_V2_PRODUCTION_NONPASS_V7_ROW:{key}")
        audit_by_key[key] = dict(row)
    if set(audit_by_key) != set(source_by_key):
        raise ValueError("PT_V2_PRODUCTION_V7_AND_ROOT_UNIVERSE_MISMATCH")

    per_root: dict[str, dict[str, list[dict[str, Any]]]] = {
        str(record["root_build_uid"]): {"admitted": [], "excluded": []}
        for record in root_records
    }
    fixed4_seen: dict[str, tuple[str, str]] = {}
    lightweight_n = 0
    seed_unsupported_n = 0
    for key, source in source_by_key.items():
        row = audit_by_key[key]
        base = {
            "dataset": source["dataset"],
            "release": source["release"],
            "raw_sample_id": source["raw_sample_id"],
            "sample_uid": source["sample_uid"],
            "root_build_uid": source["root_build_uid"],
            "source_index": source["source_index"],
        }
        if type(row.get("would_fail_current_pt_builder")) is not bool:
            raise ValueError(f"PT_V2_PRODUCTION_V7_DISPOSITION_MISSING:{key}")
        reasons = [
            str(value)
            for value in row.get("would_fail_current_pt_builder_reasons", [])
        ]
        is_lightweight_blocker = bool(row.get("would_fail_current_pt_builder"))
        if is_lightweight_blocker != bool(reasons):
            raise ValueError(f"PT_V2_PRODUCTION_V7_REASON_FLAG_MISMATCH:{key}")
        raw_id = str(source["raw_sample_id"])
        if is_lightweight_blocker:
            if raw_id in FIXED_UNSUPPORTED_SEED_CHEMISTRY:
                raise ValueError(
                    f"PT_V2_PRODUCTION_FIXED4_ALREADY_LIGHTWEIGHT_BLOCKED:{raw_id}"
                )
            lightweight_n += 1
            per_root[str(source["root_build_uid"])]["excluded"].append(
                {
                    **base,
                    "disposition": "EXCLUDED",
                    "exclusion_code": "FULL_FLEX_PROFILE_LIGHTWEIGHT_BLOCKER",
                    "exclusion_reasons": reasons,
                    "source_contract": V7_PREFLIGHT_CONTRACT,
                }
            )
        elif raw_id in FIXED_UNSUPPORTED_SEED_CHEMISTRY:
            if raw_id in fixed4_seen:
                raise ValueError(
                    f"PT_V2_PRODUCTION_FIXED4_AMBIGUOUS_ACROSS_ROOTS:{raw_id}"
                )
            fixed4_seen[raw_id] = key
            seed_unsupported_n += 1
            per_root[str(source["root_build_uid"])]["excluded"].append(
                {
                    **base,
                    "disposition": "EXCLUDED",
                    "exclusion_code": "FULL_PT_UNSUPPORTED_SEED_CHEMISTRY",
                    "exclusion_reasons": [
                        "UNSUPPORTED_METAL_COORDINATION_SEED_CHEMISTRY"
                    ],
                    "source_contract": PT_V2_PRODUCTION_SELECTION_CONTRACT,
                }
            )
        else:
            per_root[str(source["root_build_uid"])]["admitted"].append(
                {
                    **base,
                    "disposition": "ADMITTED",
                    "admission_profile": PT_V2_PRODUCTION_ADMISSION_PROFILE,
                }
            )

    if set(fixed4_seen) != set(FIXED_UNSUPPORTED_SEED_CHEMISTRY):
        raise ValueError(
            "PT_V2_PRODUCTION_FIXED4_COVERAGE_MISMATCH:"
            f"actual={sorted(fixed4_seen)}"
        )
    admitted_n = sum(len(rows["admitted"]) for rows in per_root.values())
    excluded_n = sum(len(rows["excluded"]) for rows in per_root.values())
    actual = {
        "total": len(source_by_key),
        "lightweight_blockers": lightweight_n,
        "seed_unsupported": seed_unsupported_n,
        "admitted": admitted_n,
        "excluded": excluded_n,
    }
    expected = {
        "total": expected_total,
        "lightweight_blockers": expected_lightweight_blockers,
        "seed_unsupported": expected_seed_unsupported,
        "admitted": expected_admitted,
        "excluded": expected_lightweight_blockers + expected_seed_unsupported,
    }
    if actual != expected or admitted_n + excluded_n != expected_total:
        raise ValueError(
            f"PT_V2_PRODUCTION_SELECTION_CLOSURE_MISMATCH:"
            f"actual={actual}:expected={expected}"
        )
    for rows in per_root.values():
        rows["admitted"].sort(key=lambda row: int(row["source_index"]))
        rows["excluded"].sort(key=lambda row: int(row["source_index"]))
    return {"per_root": per_root, "counts": actual}


def freeze_pt_v2_production_manifests(
    *,
    v7_evidence_dir: str | Path,
    aidocking_roots: Sequence[str | Path],
    output_roots: Sequence[str | Path],
    producer_sha256: str,
    expected_total: int = 35_104,
    expected_lightweight_blockers: int = 219,
    expected_seed_unsupported: int = 4,
    expected_admitted: int = 34_881,
    expected_v7_tree_sha256: str | None = None,
    allow_nonserver_output: bool = False,
) -> dict[str, Any]:
    if len(aidocking_roots) != 2 or len(output_roots) != 2:
        raise ValueError("PT_V2_PRODUCTION_REQUIRES_EXACTLY_TWO_ROOTS")
    evidence_dir = Path(v7_evidence_dir).expanduser().resolve()
    evidence = _validate_v7_evidence(evidence_dir)
    if (
        expected_v7_tree_sha256 is not None
        and evidence["deterministic_content_tree_sha256"] != expected_v7_tree_sha256
    ):
        raise ValueError("PT_V2_PRODUCTION_V7_FROZEN_TREE_MISMATCH")
    summary = evidence["summary"]
    expected_summary = {
        "sample_count": expected_total,
        "sample_pass_count": expected_total,
        "would_fail_current_pt_builder_count": expected_lightweight_blockers,
        "mixed_smoke_eligible_pool_count": (
            expected_total - expected_lightweight_blockers
        ),
    }
    mismatch = {
        key: {"expected": value, "actual": summary.get(key)}
        for key, value in expected_summary.items()
        if int(summary.get(key, -1)) != int(value)
    }
    if mismatch:
        raise ValueError(f"PT_V2_PRODUCTION_V7_SUMMARY_COUNT_MISMATCH:{mismatch}")

    roots = [Path(value).expanduser().resolve() for value in aidocking_roots]
    if len(set(roots)) != len(roots):
        raise ValueError("PT_V2_PRODUCTION_DUPLICATE_AIDOCKING_ROOT")
    outputs = [
        _require_output_root(
            Path(value), allow_nonserver_output=allow_nonserver_output
        )
        for value in output_roots
    ]
    if len(set(outputs)) != len(outputs):
        raise ValueError("PT_V2_PRODUCTION_DUPLICATE_OUTPUT_ROOT")
    root_records, source_by_key = _load_bound_roots(
        roots, evidence["root_verification"]
    )
    compiled = _compile_selection(
        audit_rows=evidence["rows"],
        root_records=root_records,
        source_by_key=source_by_key,
        expected_total=expected_total,
        expected_lightweight_blockers=expected_lightweight_blockers,
        expected_seed_unsupported=expected_seed_unsupported,
        expected_admitted=expected_admitted,
    )

    stages: list[Path] = []
    committed: list[Path] = []
    reports: list[dict[str, Any]] = []
    created_at = datetime.now().astimezone().isoformat()
    try:
        for record, output in zip(root_records, outputs):
            stage = output.with_name(f".{output.name}.{uuid.uuid4().hex}.staging")
            stage.mkdir(parents=False, exist_ok=False)
            stages.append(stage)
            root_uid = str(record["root_build_uid"])
            admitted = compiled["per_root"][root_uid]["admitted"]
            excluded = compiled["per_root"][root_uid]["excluded"]
            manifest_path = stage / "production_manifest.jsonl"
            exclusions_path = stage / "exclusion_ledger.jsonl"
            _atomic_write(manifest_path, _jsonl_bytes(admitted))
            _atomic_write(exclusions_path, _jsonl_bytes(excluded))
            manifest_hash = sha256_file(manifest_path)
            exclusion_hash = sha256_file(exclusions_path)
            _atomic_write(
                stage / "production_manifest.sha256",
                f"{manifest_hash}  production_manifest.jsonl\n".encode("utf-8"),
            )
            provenance = {
                "contract": PT_V2_PRODUCTION_SELECTION_CONTRACT,
                "status": "FROZEN",
                "created_at": created_at,
                "producer": "tools/freeze_pt_v2_production_manifests.py",
                "producer_sha256": str(producer_sha256),
                "selection_core_sha256": sha256_file(Path(__file__).resolve()),
                "admission_profile": PT_V2_PRODUCTION_ADMISSION_PROFILE,
                "dataset": record["dataset"],
                "release": record["release"],
                "aidocking_root": record["root"],
                "aidocking_root_build_uid": root_uid,
                "aidocking_root_manifest_sha256": record[
                    "root_manifest_sha256"
                ],
                "aidocking_root_sample_count": record["n_samples"],
                "production_manifest": "production_manifest.jsonl",
                "production_manifest_sha256": manifest_hash,
                "exclusion_ledger": "exclusion_ledger.jsonl",
                "exclusion_ledger_sha256": exclusion_hash,
                "n_admitted": len(admitted),
                "n_excluded": len(excluded),
                "global_counts": compiled["counts"],
                "selection_rules": {
                    "lightweight_blocker_source": V7_PREFLIGHT_CONTRACT,
                    "lightweight_blockers_already_removed_from_positive_pool": True,
                    "fixed_seed_unsupported": list(
                        FIXED_UNSUPPORTED_SEED_CHEMISTRY
                    ),
                    "fixed_seed_unsupported_code": (
                        "FULL_PT_UNSUPPORTED_SEED_CHEMISTRY"
                    ),
                },
                "v7_evidence": {
                    "source_path": str(evidence_dir),
                    "source_path_is_durable_dependency": False,
                    "contract": V7_PREFLIGHT_CONTRACT,
                    "evidence_hashes_sha256": evidence[
                        "evidence_hashes_sha256"
                    ],
                    "deterministic_content_tree_sha256": evidence[
                        "deterministic_content_tree_sha256"
                    ],
                    "semantic_file_sha256": evidence["evidence_hashes"][
                        "semantic_file_sha256"
                    ],
                },
            }
            _atomic_write(
                stage / "production_manifest_provenance.json",
                _json_bytes(provenance),
            )
            reports.append(
                {
                    "dataset": record["dataset"],
                    "output_root": str(output),
                    "root_build_uid": root_uid,
                    "n_admitted": len(admitted),
                    "n_excluded": len(excluded),
                    "production_manifest_sha256": manifest_hash,
                    "exclusion_ledger_sha256": exclusion_hash,
                }
            )
        for stage, output in zip(stages, outputs):
            os.replace(stage, output)
            committed.append(output)
        for report, output, aidocking in zip(reports, outputs, roots):
            report["verification"] = verify_pt_v2_production_manifest_root(
                output, aidocking
            )
    except Exception:
        for stage in stages:
            if stage.exists():
                shutil.rmtree(stage)
        for output in committed:
            if output.exists():
                shutil.rmtree(output)
        raise
    return {
        "contract": PT_V2_PRODUCTION_SELECTION_CONTRACT,
        "status": "FROZEN",
        "counts": compiled["counts"],
        "roots": reports,
    }


def verify_pt_v2_production_manifest_root(
    production_root: str | Path,
    aidocking_root: str | Path,
) -> dict[str, Any]:
    root = Path(production_root).expanduser().resolve()
    aidocking = Path(aidocking_root).expanduser().resolve()
    manifest_path = root / "production_manifest.jsonl"
    sidecar_path = root / "production_manifest.sha256"
    exclusions_path = root / "exclusion_ledger.jsonl"
    provenance_path = root / "production_manifest_provenance.json"
    for path in (manifest_path, sidecar_path, exclusions_path, provenance_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    provenance = _read_json(provenance_path)
    if provenance.get("contract") != PT_V2_PRODUCTION_SELECTION_CONTRACT:
        raise ValueError("PT_V2_PRODUCTION_SELECTION_CONTRACT_MISMATCH")
    source_manifest_path = aidocking / "root_manifest.json"
    source_manifest = _read_json(source_manifest_path)
    checks = {
        "aidocking_root_build_uid": str(source_manifest.get("root_build_uid", "")),
        "aidocking_root_manifest_sha256": sha256_file(source_manifest_path),
        "production_manifest_sha256": sha256_file(manifest_path),
        "exclusion_ledger_sha256": sha256_file(exclusions_path),
    }
    mismatch = {
        key: {"expected": value, "actual": provenance.get(key)}
        for key, value in checks.items()
        if str(provenance.get(key, "")) != value
    }
    if mismatch:
        raise ValueError(f"PT_V2_PRODUCTION_SELECTION_HASH_MISMATCH:{mismatch}")
    sidecar = sidecar_path.read_text(encoding="utf-8").strip()
    expected_sidecar = f"{checks['production_manifest_sha256']}  production_manifest.jsonl"
    if sidecar != expected_sidecar:
        raise ValueError("PT_V2_PRODUCTION_SELECTION_SIDECAR_MISMATCH")
    admitted = _read_jsonl(manifest_path)
    excluded = _read_jsonl(exclusions_path)
    if len(admitted) != int(provenance.get("n_admitted", -1)):
        raise ValueError("PT_V2_PRODUCTION_ADMITTED_COUNT_MISMATCH")
    if len(excluded) != int(provenance.get("n_excluded", -1)):
        raise ValueError("PT_V2_PRODUCTION_EXCLUDED_COUNT_MISMATCH")
    admitted_keys = {
        (str(row.get("root_build_uid", "")), str(row.get("raw_sample_id", "")))
        for row in admitted
    }
    excluded_keys = {
        (str(row.get("root_build_uid", "")), str(row.get("raw_sample_id", "")))
        for row in excluded
    }
    if (
        len(admitted_keys) != len(admitted)
        or len(excluded_keys) != len(excluded)
        or admitted_keys & excluded_keys
    ):
        raise ValueError("PT_V2_PRODUCTION_SELECTION_DUPLICATE_OR_OVERLAP")
    source_rows = source_manifest.get("samples")
    if not isinstance(source_rows, list):
        raise ValueError("PT_V2_PRODUCTION_SOURCE_SAMPLES_REQUIRED")
    root_uid = checks["aidocking_root_build_uid"]
    source_by_key = {
        (root_uid, str(row.get("raw_sample_id", ""))): row
        for row in source_rows
    }
    if len(source_by_key) != len(source_rows):
        raise ValueError("PT_V2_PRODUCTION_SOURCE_SAMPLE_DUPLICATE")
    if admitted_keys | excluded_keys != set(source_by_key):
        raise ValueError("PT_V2_PRODUCTION_SELECTION_SOURCE_CLOSURE_MISMATCH")
    for disposition, rows in (("ADMITTED", admitted), ("EXCLUDED", excluded)):
        for row in rows:
            key = (str(row.get("root_build_uid", "")), str(row.get("raw_sample_id", "")))
            if (
                row.get("disposition") != disposition
                or row.get("sample_uid") != source_by_key[key].get("sample_uid")
            ):
                raise ValueError(f"PT_V2_PRODUCTION_SELECTION_ROW_MISMATCH:{key}")
    if provenance.get("admission_profile") != PT_V2_PRODUCTION_ADMISSION_PROFILE:
        raise ValueError("PT_V2_PRODUCTION_ADMISSION_PROFILE_MISMATCH")
    return {
        "contract": PT_V2_PRODUCTION_SELECTION_CONTRACT,
        "status": "PASS",
        "production_root": str(root),
        "aidocking_root": str(aidocking),
        "n_admitted": len(admitted),
        "n_excluded": len(excluded),
        **checks,
    }
