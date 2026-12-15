from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path, PurePosixPath
from typing import Sequence

from multiflowdock.data_v2.aidocking import load_authority_manifest
from multiflowdock.data_v2_candidate.identity import sha256_file


AUTHORITY_MATERIALIZATION_CONTRACT = (
    "coflowdock-data-v2-authority-materialization-v1"
)
AUTHORITY_TRUST_CONTRACT = "coflowdock-apobind-authority-trust-chain-v1"

_PATH_FIELDS = (
    "identity_sdf",
    "raw_ligand_sdf",
    "apo_pdb",
    "holo_pdb",
    "ligand_target_sdf",
    "entry_mmcif",
    "ccd_cif",
)
_BUNDLE_FIELDS = frozenset(
    {"identity_sdf", "ligand_target_sdf", "entry_mmcif", "ccd_cif"}
)


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _json_text(value: object) -> str:
    return json.dumps(value, indent=2, sort_keys=True) + "\n"


def _suffixes(path: Path) -> str:
    suffix = "".join(path.suffixes)
    return suffix if suffix else ".bin"


def _candidate_suffixes(value: str) -> tuple[tuple[str, ...], ...]:
    parts = tuple(
        part
        for part in PurePosixPath(value.replace("\\", "/")).parts
        if part not in {"/", ""}
    )
    return tuple(parts[index:] for index in range(len(parts)))


def _resolve_source_path(
    *,
    value: str,
    field: str,
    raw_sample_id: str,
    manifest_parent: Path,
    relocation_roots: Sequence[Path],
    raw_root: Path | None,
) -> tuple[Path, str]:
    requested = Path(value).expanduser()
    direct = requested if requested.is_absolute() else manifest_parent / requested
    if direct.is_file():
        return direct.resolve(), "DIRECT"

    scored: list[tuple[int, Path, str]] = []
    suffixes = _candidate_suffixes(value)
    for root in relocation_roots:
        for suffix in suffixes:
            candidate = root.joinpath(*suffix)
            if candidate.is_file():
                scored.append((len(suffix), candidate.resolve(), str(root)))

    if raw_root is not None and field in {"raw_ligand_sdf", "apo_pdb", "holo_pdb"}:
        candidate = raw_root / raw_sample_id / requested.name
        if candidate.is_file():
            scored.append((10_000, candidate.resolve(), "RAW_ROOT_SAMPLE"))

    if not scored:
        raise FileNotFoundError(
            "AUTHORITY_MATERIALIZATION_SOURCE_MISSING:"
            f"sample={raw_sample_id}:field={field}:path={value}"
        )

    best_score = max(score for score, _, _ in scored)
    best = [(path, origin) for score, path, origin in scored if score == best_score]
    by_path = {str(path): (path, origin) for path, origin in best}
    unique = list(by_path.values())
    if len(unique) > 1:
        hashes = {sha256_file(path) for path, _ in unique}
        if len(hashes) != 1:
            raise ValueError(
                "AUTHORITY_MATERIALIZATION_SOURCE_AMBIGUOUS:"
                f"sample={raw_sample_id}:field={field}:"
                f"candidates={[str(path) for path, _ in unique]}"
            )
    selected, origin = sorted(unique, key=lambda item: str(item[0]))[0]
    return selected, f"RELOCATED:{origin}:suffix_parts={best_score}"


def _load_json_object(path: Path, *, label: str) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{label}_NOT_JSON_OBJECT:{path}")
    return value


def materialize_authority_bundle(
    *,
    authority_manifest: str | Path,
    output_root: str | Path,
    relocation_roots: Sequence[str | Path],
    expected_authority_sha256: str,
    summary_path: str | Path | None = None,
    evidence_hashes_path: str | Path | None = None,
    raw_root: str | Path | None = None,
    progress_every: int = 100,
) -> dict[str, object]:
    """Publish a self-contained authority bundle from a stale-path manifest.

    Relocation is deterministic: an existing path wins; otherwise only exact
    path suffixes below explicitly supplied roots are considered.  Candidate
    collisions with different content hashes fail closed.  The final authority
    loader recomputes every evidence UID before the bundle becomes visible.
    """

    source_manifest = Path(authority_manifest).expanduser().resolve()
    final_root = Path(output_root).expanduser().resolve()
    expected_hash = str(expected_authority_sha256).strip().lower()
    if not source_manifest.is_file():
        raise FileNotFoundError(source_manifest)
    if len(expected_hash) != 64 or any(c not in "0123456789abcdef" for c in expected_hash):
        raise ValueError("EXPECTED_AUTHORITY_SHA256_INVALID")
    actual_hash = sha256_file(source_manifest)
    if actual_hash != expected_hash:
        raise ValueError(
            "AUTHORITY_SOURCE_SHA256_MISMATCH:"
            f"expected={expected_hash}:actual={actual_hash}:path={source_manifest}"
        )
    if final_root.exists():
        raise FileExistsError(final_root)

    roots = tuple(Path(value).expanduser().resolve() for value in relocation_roots)
    if not roots:
        raise ValueError("AUTHORITY_RELOCATION_ROOT_REQUIRED")
    for root in roots:
        if not root.is_dir():
            raise NotADirectoryError(root)
    resolved_raw_root = (
        Path(raw_root).expanduser().resolve() if raw_root is not None else None
    )
    if resolved_raw_root is not None and not resolved_raw_root.is_dir():
        raise NotADirectoryError(resolved_raw_root)

    source_summary = (
        Path(summary_path).expanduser().resolve()
        if summary_path is not None
        else source_manifest.parent / "summary.json"
    )
    source_evidence = (
        Path(evidence_hashes_path).expanduser().resolve()
        if evidence_hashes_path is not None
        else source_manifest.parent / "evidence_hashes.json"
    )
    if not source_summary.is_file():
        raise FileNotFoundError(source_summary)
    if not source_evidence.is_file():
        raise FileNotFoundError(source_evidence)

    rows = [
        json.loads(line)
        for line in source_manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError("AUTHORITY_SOURCE_MANIFEST_EMPTY")

    print(
        "[AUTHORITY_MATERIALIZATION_START] "
        f"rows={len(rows)} output={final_root} roots={len(roots)}",
        flush=True,
    )

    final_root.parent.mkdir(parents=True, exist_ok=True)
    stage = final_root.parent / f".{final_root.name}.staging-{uuid.uuid4().hex}"
    stage.mkdir(parents=False, exist_ok=False)
    try:
        materialized_rows: list[dict[str, object]] = []
        report_rows: list[dict[str, object]] = []
        for completed, row in enumerate(rows, 1):
            if not isinstance(row, dict):
                raise ValueError("AUTHORITY_SOURCE_ROW_NOT_OBJECT")
            raw_sample_id = str(row.get("raw_sample_id", "")).strip()
            if not raw_sample_id:
                raise ValueError("AUTHORITY_SOURCE_ROW_MISSING_SAMPLE_ID")
            materialized = dict(row)
            for field in _PATH_FIELDS:
                value = str(row.get(field, "")).strip()
                if not value:
                    if field in {"apo_pdb", "holo_pdb"}:
                        continue
                    raise ValueError(
                        f"AUTHORITY_SOURCE_FIELD_EMPTY:{raw_sample_id}:{field}"
                    )
                source, resolution = _resolve_source_path(
                    value=value,
                    field=field,
                    raw_sample_id=raw_sample_id,
                    manifest_parent=source_manifest.parent,
                    relocation_roots=roots,
                    raw_root=resolved_raw_root,
                )
                source_hash = sha256_file(source)
                published_value = str(source)
                if field in _BUNDLE_FIELDS:
                    relative = (
                        Path("payload")
                        / raw_sample_id
                        / f"{field}{_suffixes(source)}"
                    )
                    target = stage / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
                    if sha256_file(target) != source_hash:
                        raise IOError(
                            "AUTHORITY_MATERIALIZATION_COPY_HASH_MISMATCH:"
                            f"{raw_sample_id}:{field}"
                        )
                    published_value = relative.as_posix()
                materialized[field] = published_value
                report_rows.append(
                    {
                        "raw_sample_id": raw_sample_id,
                        "field": field,
                        "requested_path": value,
                        "resolved_source": str(source),
                        "resolution": resolution,
                        "sha256": source_hash,
                        "published_path": published_value,
                    }
                )
            materialized_rows.append(materialized)
            if int(progress_every) > 0 and (
                completed % int(progress_every) == 0 or completed == len(rows)
            ):
                print(
                    "[AUTHORITY_MATERIALIZATION_PROGRESS] "
                    f"completed={completed}/{len(rows)}",
                    flush=True,
                )

        manifest_path = stage / "authority_manifest.jsonl"
        _atomic_text(
            manifest_path,
            "".join(
                json.dumps(row, sort_keys=True) + "\n" for row in materialized_rows
            ),
        )
        loaded = load_authority_manifest(manifest_path)
        if len(loaded) != len(rows):
            raise RuntimeError(
                "AUTHORITY_MATERIALIZATION_ROW_COUNT_MISMATCH:"
                f"source={len(rows)}:loaded={len(loaded)}"
            )
        print(
            "[AUTHORITY_MATERIALIZATION_EVIDENCE_UID_PASS] "
            f"rows={len(loaded)}",
            flush=True,
        )

        report_path = stage / "materialization_report.jsonl"
        _atomic_text(
            report_path,
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in report_rows),
        )
        source_evidence_root = stage / "source_evidence"
        source_evidence_root.mkdir(parents=True, exist_ok=False)
        for source, name in (
            (source_manifest, "authority_manifest.jsonl"),
            (source_summary, "summary.json"),
            (source_evidence, "evidence_hashes.json"),
        ):
            shutil.copy2(source, source_evidence_root / name)

        source_summary_obj = _load_json_object(source_summary, label="SOURCE_SUMMARY")
        status = str(source_summary_obj.get("status", ""))
        if status not in {"PASS", "PASS_WITH_EXCLUSIONS"}:
            raise ValueError(f"AUTHORITY_SOURCE_STATUS_INVALID:{status}")
        original_n = int(source_summary_obj.get("original_selected_n", -1))
        pass_n = int(source_summary_obj.get("final_pass_n", -1))
        fail_n = int(source_summary_obj.get("final_fail_n", -1))
        if pass_n != len(loaded):
            raise ValueError(
                "AUTHORITY_SOURCE_PASS_COUNT_MISMATCH:"
                f"summary={pass_n}:manifest={len(loaded)}"
            )
        if original_n < 0 or fail_n < 0 or pass_n + fail_n != original_n:
            raise ValueError("AUTHORITY_SOURCE_COVERAGE_INVALID")

        summary = dict(source_summary_obj)
        summary.update(
            {
                "materialization_contract": AUTHORITY_MATERIALIZATION_CONTRACT,
                "source_authority_manifest": str(source_manifest),
                "source_authority_manifest_sha256": actual_hash,
                "authority_manifest": manifest_path.name,
                "authority_manifest_sha256": sha256_file(manifest_path),
                "materialized_rows": len(loaded),
                "relocation_roots": [str(root) for root in roots],
            }
        )
        published_summary = stage / "summary.json"
        _atomic_text(published_summary, _json_text(summary))
        evidence = {
            manifest_path.name: sha256_file(manifest_path),
            published_summary.name: sha256_file(published_summary),
            report_path.name: sha256_file(report_path),
            "source_evidence/authority_manifest.jsonl": sha256_file(
                source_evidence_root / "authority_manifest.jsonl"
            ),
            "source_evidence/summary.json": sha256_file(
                source_evidence_root / "summary.json"
            ),
            "source_evidence/evidence_hashes.json": sha256_file(
                source_evidence_root / "evidence_hashes.json"
            ),
        }
        evidence_path = stage / "evidence_hashes.json"
        _atomic_text(evidence_path, _json_text(evidence))
        trust = {
            "contract_version": AUTHORITY_TRUST_CONTRACT,
            "producer_contract": AUTHORITY_MATERIALIZATION_CONTRACT,
            "status": status,
            "original_selected_n": original_n,
            "final_pass_n": pass_n,
            "final_fail_n": fail_n,
            "coverage_ok": True,
            "authority_manifest": manifest_path.name,
            "authority_manifest_sha256": sha256_file(manifest_path),
            "summary": published_summary.name,
            "summary_sha256": sha256_file(published_summary),
            "evidence_hashes": evidence_path.name,
            "evidence_hashes_sha256": sha256_file(evidence_path),
        }
        trust_path = stage / "authority_merge_manifest.json"
        _atomic_text(trust_path, _json_text(trust))
        os.replace(stage, final_root)

        final_manifest = final_root / manifest_path.name
        final_loaded = load_authority_manifest(final_manifest)
        if len(final_loaded) != pass_n:
            raise RuntimeError("PUBLISHED_AUTHORITY_POSTMOVE_VALIDATION_FAILED")
        print(
            "[AUTHORITY_MATERIALIZATION_PUBLISH_PASS] "
            f"rows={len(final_loaded)} output={final_root}",
            flush=True,
        )
        return {
            "contract_version": AUTHORITY_MATERIALIZATION_CONTRACT,
            "status": "PASS",
            "source_authority_manifest": str(source_manifest),
            "source_authority_manifest_sha256": actual_hash,
            "authority_manifest": str(final_manifest),
            "authority_manifest_sha256": sha256_file(final_manifest),
            "authority_trust_manifest": str(
                final_root / "authority_merge_manifest.json"
            ),
            "n": len(final_loaded),
            "output_root": str(final_root),
        }
    except Exception:
        if stage.exists():
            shutil.rmtree(stage)
        raise
