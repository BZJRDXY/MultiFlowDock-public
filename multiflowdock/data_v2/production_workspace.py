from __future__ import annotations

import concurrent.futures
import importlib
import json
import os
import re
import shutil
import sys
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from rdkit import RDLogger

from multiflowdock.data_v2.aidocking import (
    AuthorityRecord,
    IdentitySdfSerializationRoundtripUnsupported,
    LigandDecisionStatus,
    _read_single_sdf_molecule,
    load_authority_manifest,
    read_admitted_ligand_pair,
    validate_identity_sdf_serialization_roundtrip,
)
from multiflowdock.data_v2_candidate.discovery import (
    CandidateRecord,
    DiscoveryReason,
    iter_candidate_records,
)
from multiflowdock.data_v2_candidate.identity import (
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
)
from multiflowdock.data_v2.contracts import resolved_within
from multiflowdock.data_v2.publication_paths import SERVER_DATASET_PARENT


PRODUCTION_WORKSPACE_CONTRACT = "coflowdock-data-v2-production-workspace-v2"
PRODUCTION_SELECTION_PROTOCOL = (
    "coflowdock-data-v2-production-selection-"
    "strict-admission-identity-sdf-roundtrip-v3"
)
SERVER_LEGACY_EVIDENCE_ROOTS = (
    Path("/srv/multiflowdock/outputs"),
    Path("/srv/multiflowdock/tmp"),
)
_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


@dataclass(frozen=True)
class CandidateDisposition:
    raw_sample_id: str
    status: str
    reason: str
    ligand_decision_status: str
    sample_uid: str
    source_snapshot_uid: str
    docking_capability: str
    protein_input_state: str
    ligand_sha256: str
    apo_sha256: str
    holo_sha256: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temp.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def _json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ).encode("utf-8") + b"\n"


def _jsonl_bytes(rows: Iterable[Mapping[str, object]]) -> bytes:
    return b"".join(canonical_json_bytes(dict(row)) + b"\n" for row in rows)


def _classify_candidate(
    payload: tuple[CandidateRecord, AuthorityRecord | None],
) -> CandidateDisposition:
    record, authority_record = payload
    has_authority = authority_record is not None
    RDLogger.DisableLog("rdApp.*")
    if record.reason_code != DiscoveryReason.OK.value:
        return CandidateDisposition(
            raw_sample_id=record.raw_sample_id,
            status="EXCLUDED",
            reason=f"RAW_DISCOVERY_{record.reason_code}",
            ligand_decision_status="",
            sample_uid=record.sample_uid,
            source_snapshot_uid=record.source_snapshot_uid,
            docking_capability=record.docking_capability,
            protein_input_state=record.protein_input_state,
            ligand_sha256=record.ligand_sha256,
            apo_sha256=record.apo_sha256,
            holo_sha256=record.holo_sha256,
        )
    try:
        strict_mol = _read_single_sdf_molecule(
            Path(record.ligand_target_candidate),
            sanitize=True,
        )
    except Exception as exc:
        strict_mol = None
        strict_reason = f"{type(exc).__name__}:{exc}"
    else:
        strict_reason = "STRICT_PARSE_RETURNED_NONE" if strict_mol is None else ""
    if strict_mol is not None:
        if has_authority:
            raise ValueError(
                "AUTHORITY_RECOVERY_FOR_STRICT_VALID_RAW_IS_FORBIDDEN:"
                f"{record.raw_sample_id}"
            )
        try:
            identity_mol, identity, _target_mol, _target_identity = (
                read_admitted_ligand_pair(
                    Path(record.ligand_identity_candidate),
                    Path(record.ligand_target_candidate),
                )
            )
            validate_identity_sdf_serialization_roundtrip(
                identity_mol,
                expected_identity=identity,
            )
        except IdentitySdfSerializationRoundtripUnsupported as exc:
            status = "EXCLUDED"
            reason = str(exc)
            decision = ""
        except Exception as exc:
            status = "EXCLUDED"
            reason = (
                "RAW_STRICT_VALID_BUT_NOT_BUILD_ADMISSIBLE:"
                f"{type(exc).__name__}:{exc}"
            )
            decision = ""
        else:
            status = "SELECTED"
            reason = "RAW_STRICT_VALID"
            decision = LigandDecisionStatus.RAW_PRESERVED_STRICT_VALID.value
    elif has_authority:
        assert authority_record is not None
        try:
            identity_mol, identity, _target_mol, _target_identity = (
                read_admitted_ligand_pair(
                    Path(authority_record.identity_sdf),
                    Path(authority_record.ligand_target_sdf),
                )
            )
            validate_identity_sdf_serialization_roundtrip(
                identity_mol,
                expected_identity=identity,
            )
        except IdentitySdfSerializationRoundtripUnsupported as exc:
            status = "EXCLUDED"
            reason = str(exc)
            decision = ""
        except Exception as exc:
            raise ValueError(
                "AUTHORITY_ROW_NOT_BUILD_ADMISSIBLE:"
                f"{record.raw_sample_id}:{type(exc).__name__}:{exc}"
            ) from exc
        else:
            status = "SELECTED"
            reason = "STRICT_INVALID_WITH_VERIFIED_AUTHORITY"
            decision = "AUTHORITY_MANIFEST"
    else:
        status = "EXCLUDED"
        reason = f"STRICT_INVALID_WITHOUT_VERIFIED_AUTHORITY:{strict_reason}"
        decision = ""
    return CandidateDisposition(
        raw_sample_id=record.raw_sample_id,
        status=status,
        reason=reason,
        ligand_decision_status=decision,
        sample_uid=record.sample_uid,
        source_snapshot_uid=record.source_snapshot_uid,
        docking_capability=record.docking_capability,
        protein_input_state=record.protein_input_state,
        ligand_sha256=record.ligand_sha256,
        apo_sha256=record.apo_sha256,
        holo_sha256=record.holo_sha256,
    )


def _copy_exact(source: Path, target: Path) -> str:
    digest = sha256_file(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if not target.is_file() or sha256_file(target) != digest:
            raise ValueError(f"FROZEN_AUTHORITY_TARGET_COLLISION:{target}")
        return digest
    shutil.copy2(source, target)
    if sha256_file(target) != digest:
        raise IOError(f"FROZEN_AUTHORITY_COPY_HASH_MISMATCH:{source}:{target}")
    return digest


def _validate_authority_trust_manifest(
    trust_path: Path,
    authority_manifest_path: Path,
    *,
    expected_pass_n: int,
) -> dict[str, object]:
    """Validate the merge producer's non-circular authority trust chain."""

    trust_path = trust_path.expanduser().resolve()
    authority_manifest_path = authority_manifest_path.expanduser().resolve()
    if not trust_path.is_file():
        raise FileNotFoundError(trust_path)
    if not authority_manifest_path.is_file():
        raise FileNotFoundError(authority_manifest_path)
    obj = json.loads(trust_path.read_text(encoding="utf-8"))
    if obj.get("contract_version") != "coflowdock-apobind-authority-trust-chain-v1":
        raise ValueError("AUTHORITY_TRUST_CONTRACT_MISMATCH")
    status = str(obj.get("status", ""))
    if status not in {"PASS", "PASS_WITH_EXCLUSIONS"}:
        raise ValueError(f"AUTHORITY_TRUST_STATUS_INVALID:{status}")
    original_n = int(obj.get("original_selected_n", -1))
    pass_n = int(obj.get("final_pass_n", -1))
    fail_n = int(obj.get("final_fail_n", -1))
    if original_n < 0 or pass_n < 0 or fail_n < 0:
        raise ValueError("AUTHORITY_TRUST_COUNTS_INVALID")
    if pass_n + fail_n != original_n or not bool(obj.get("coverage_ok")):
        raise ValueError("AUTHORITY_TRUST_COVERAGE_INVALID")
    if pass_n != int(expected_pass_n):
        raise ValueError(
            "AUTHORITY_TRUST_PASS_COUNT_MISMATCH:"
            f"actual={pass_n}:expected={expected_pass_n}"
        )
    if str(obj.get("authority_manifest", "")) != authority_manifest_path.name:
        raise ValueError("AUTHORITY_TRUST_AUTHORITY_FILENAME_MISMATCH")
    if sha256_file(authority_manifest_path) != str(
        obj.get("authority_manifest_sha256", "")
    ):
        raise ValueError("AUTHORITY_TRUST_AUTHORITY_HASH_MISMATCH")
    summary_path = trust_path.parent / str(obj.get("summary", "summary.json"))
    evidence_path = trust_path.parent / str(
        obj.get("evidence_hashes", "evidence_hashes.json")
    )
    if not resolved_within(trust_path.parent, summary_path) or not resolved_within(
        trust_path.parent, evidence_path
    ):
        raise ValueError("AUTHORITY_TRUST_SIBLING_PATH_ESCAPES_ROOT")
    if sha256_file(summary_path) != str(obj.get("summary_sha256", "")):
        raise ValueError("AUTHORITY_TRUST_SUMMARY_HASH_MISMATCH")
    if sha256_file(evidence_path) != str(obj.get("evidence_hashes_sha256", "")):
        raise ValueError("AUTHORITY_TRUST_EVIDENCE_HASHES_MISMATCH")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if int(summary.get("final_pass_n", -1)) != pass_n or int(
        summary.get("final_fail_n", -1)
    ) != fail_n:
        raise ValueError("AUTHORITY_TRUST_SUMMARY_COUNTS_MISMATCH")
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    if not isinstance(evidence, dict):
        raise ValueError("AUTHORITY_TRUST_EVIDENCE_HASHES_INVALID")
    if evidence.get(authority_manifest_path.name) != sha256_file(authority_manifest_path):
        raise ValueError("AUTHORITY_TRUST_EVIDENCE_AUTHORITY_HASH_MISMATCH")
    if evidence.get(summary_path.name) != sha256_file(summary_path):
        raise ValueError("AUTHORITY_TRUST_EVIDENCE_SUMMARY_HASH_MISMATCH")
    return {
        "path": str(trust_path),
        "sha256": sha256_file(trust_path),
        "n_original": original_n,
        "n_pass": pass_n,
        "n_fail": fail_n,
        "status": status,
    }


def _freeze_authority_trust_manifest(
    *,
    source_path: Path,
    stage_root: Path,
    authority_manifest_path: Path,
    expected_pass_n: int,
) -> dict[str, object]:
    report = _validate_authority_trust_manifest(
        source_path,
        authority_manifest_path,
        expected_pass_n=expected_pass_n,
    )
    target_root = stage_root / "provenance" / "authority" / "trust"
    target_root.mkdir(parents=True, exist_ok=True)
    source_summary = source_path.parent / "summary.json"
    source_evidence = source_path.parent / "evidence_hashes.json"
    target_summary = target_root / "summary.json"
    target_evidence = target_root / "evidence_hashes.json"
    _copy_exact(source_summary, target_summary)
    evidence = json.loads(source_evidence.read_text(encoding="utf-8"))
    if not isinstance(evidence, dict):
        raise ValueError("AUTHORITY_TRUST_EVIDENCE_HASHES_INVALID")
    frozen_authority = stage_root / "provenance" / "authority" / "authority_manifest.jsonl"
    evidence[frozen_authority.name] = sha256_file(frozen_authority)
    _atomic_write(target_evidence, _json_bytes(evidence))
    frozen_trust = dict(
        json.loads(source_path.read_text(encoding="utf-8"))
    )
    frozen_trust.update(
        {
            "authority_manifest": frozen_authority.name,
            "authority_manifest_sha256": sha256_file(frozen_authority),
            "summary": target_summary.name,
            "summary_sha256": sha256_file(target_summary),
            "evidence_hashes": target_evidence.name,
            "evidence_hashes_sha256": sha256_file(target_evidence),
        }
    )
    target_trust = target_root / "authority_merge_manifest.json"
    _atomic_write(target_trust, _json_bytes(frozen_trust))
    _validate_authority_trust_manifest(
        target_trust,
        frozen_authority,
        expected_pass_n=expected_pass_n,
    )
    report["path"] = target_trust.relative_to(stage_root).as_posix()
    report["sha256"] = sha256_file(target_trust)
    return report


def _suffixes(path: Path) -> str:
    value = "".join(path.suffixes)
    return value if value else ".bin"


def _freeze_authority_manifest(
    *,
    records: Mapping[str, AuthorityRecord],
    root: Path,
) -> tuple[Path | None, dict[str, object]]:
    if not records:
        return None, {"n": 0, "sha256": "", "path": ""}
    authority_root = root / "provenance" / "authority"
    manifest_path = authority_root / "authority_manifest.jsonl"
    rows: list[dict[str, object]] = []
    for raw_id, record in sorted(records.items()):
        identity_source = Path(record.identity_sdf)
        target_source = Path(record.ligand_target_sdf)
        entry_source = Path(record.entry_mmcif)
        ccd_source = Path(record.ccd_cif)
        identity_rel = Path("artifacts") / raw_id / "ligand_identity.sdf"
        target_rel = Path("artifacts") / raw_id / "ligand_holo_target.sdf"
        entry_digest = sha256_file(entry_source)
        ccd_digest = sha256_file(ccd_source)
        entry_rel = (
            Path("entry_mmcif")
            / f"{record.entry_id.lower()}_{entry_digest[:12]}{_suffixes(entry_source)}"
        )
        ccd_rel = (
            Path("ccd")
            / f"{record.comp_id.upper()}_{ccd_digest[:12]}{_suffixes(ccd_source)}"
        )
        for source, relative in (
            (identity_source, identity_rel),
            (target_source, target_rel),
            (entry_source, entry_rel),
            (ccd_source, ccd_rel),
        ):
            _copy_exact(source, authority_root / relative)
        row = {
            key: value
            for key, value in asdict(record).items()
            if key != "authority_manifest_sha256"
        }
        row.update(
            {
                "identity_sdf": identity_rel.as_posix(),
                "ligand_target_sdf": target_rel.as_posix(),
                "entry_mmcif": entry_rel.as_posix(),
                "ccd_cif": ccd_rel.as_posix(),
            }
        )
        rows.append(row)
    _atomic_write(manifest_path, _jsonl_bytes(rows))
    loaded = load_authority_manifest(manifest_path)
    if set(loaded) != set(records):
        raise RuntimeError("FROZEN_AUTHORITY_POSTWRITE_SAMPLE_SET_MISMATCH")
    for raw_id, record in loaded.items():
        for field in (
            "identity_sdf",
            "raw_ligand_sdf",
            "apo_pdb",
            "holo_pdb",
            "ligand_target_sdf",
            "entry_mmcif",
            "ccd_cif",
        ):
            value = str(getattr(record, field)).strip()
            if not value:
                continue
            resolved = Path(value).resolve()
            if any(
                resolved.is_relative_to(legacy.resolve())
                for legacy in SERVER_LEGACY_EVIDENCE_ROOTS
            ):
                raise ValueError(
                    "FROZEN_AUTHORITY_STILL_DEPENDS_ON_OUTPUTS_OR_TMP:"
                    f"{raw_id}:{field}:{resolved}"
                )
    return manifest_path, {
        "n": len(rows),
        "sha256": sha256_file(manifest_path),
        "path": manifest_path.relative_to(root).as_posix(),
    }


def _path_inventory(path: Path) -> dict[str, object]:
    if path.is_symlink():
        raise ValueError(f"EVIDENCE_SYMLINK_FORBIDDEN:{path}")
    if path.is_file():
        entries = [
            {
                "path": path.name,
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        ]
    elif path.is_dir():
        entries = []
        for item in sorted(path.rglob("*"), key=lambda p: p.as_posix()):
            if item.is_symlink():
                raise ValueError(f"EVIDENCE_SYMLINK_FORBIDDEN:{item}")
            if item.is_file():
                entries.append(
                    {
                        "path": item.relative_to(path).as_posix(),
                        "size": item.stat().st_size,
                        "sha256": sha256_file(item),
                    }
                )
    else:
        raise FileNotFoundError(path)
    return {
        "file_n": len(entries),
        "total_bytes": sum(int(row["size"]) for row in entries),
        "tree_uid": sha256_bytes(canonical_json_bytes(entries)),
        "files": entries,
    }


def _validate_evidence_sources(
    sources: Sequence[tuple[str, Path]],
    *,
    dataset_root: Path,
) -> list[tuple[str, Path]]:
    checked: list[tuple[str, Path]] = []
    seen_labels: set[str] = set()
    resolved_paths: list[Path] = []
    for label, source in sources:
        if not _LABEL_RE.fullmatch(label):
            raise ValueError(f"INVALID_EVIDENCE_LABEL:{label}")
        if label in seen_labels:
            raise ValueError(f"DUPLICATE_EVIDENCE_LABEL:{label}")
        seen_labels.add(label)
        resolved = source.expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(resolved)
        if resolved in SERVER_LEGACY_EVIDENCE_ROOTS:
            raise ValueError(f"BROAD_EVIDENCE_ROOT_MOVE_FORBIDDEN:{resolved}")
        if not any(
            resolved.is_relative_to(root.resolve())
            for root in SERVER_LEGACY_EVIDENCE_ROOTS
        ):
            raise ValueError(f"EVIDENCE_SOURCE_OUTSIDE_OUTPUTS_OR_TMP:{resolved}")
        if resolved.is_relative_to(dataset_root.resolve()):
            raise ValueError(f"EVIDENCE_SOURCE_INSIDE_DATASET_ROOT:{resolved}")
        checked.append((label, resolved))
        resolved_paths.append(resolved)
    for index, left in enumerate(resolved_paths):
        for right in resolved_paths[index + 1 :]:
            if left.is_relative_to(right) or right.is_relative_to(left):
                raise ValueError(f"OVERLAPPING_EVIDENCE_SOURCES:{left}:{right}")
    return checked


def _move_evidence_sources(
    sources: Sequence[tuple[str, Path]],
    *,
    stage_root: Path,
) -> tuple[list[dict[str, object]], list[tuple[Path, Path]]]:
    moved: list[tuple[Path, Path]] = []
    reports: list[dict[str, object]] = []
    for label, source in sources:
        target = stage_root / "provenance" / "legacy_sources" / label
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(target)
        if source.stat().st_dev != stage_root.stat().st_dev:
            raise ValueError(f"EVIDENCE_MOVE_REQUIRES_SAME_FILESYSTEM:{source}")
        print(
            "[EVIDENCE_FREEZE_START] "
            f"label={label} source={source}",
            flush=True,
        )
        before = _path_inventory(source)
        print(
            "[EVIDENCE_SOURCE_HASHED] "
            f"label={label} files={before['file_n']} "
            f"bytes={before['total_bytes']} tree_uid={before['tree_uid']}",
            flush=True,
        )
        os.replace(source, target)
        moved.append((source, target))
        after = _path_inventory(target)
        if before != after:
            raise RuntimeError(f"EVIDENCE_MOVE_INVENTORY_MISMATCH:{source}:{target}")
        print(
            "[EVIDENCE_FREEZE_PASS] "
            f"label={label} target={target} files={after['file_n']} "
            f"bytes={after['total_bytes']}",
            flush=True,
        )
        reports.append(
            {
                "label": label,
                "original_path": str(source),
                "frozen_path": target.relative_to(stage_root).as_posix(),
                **after,
            }
        )
    return reports, moved


def _assert_expected(name: str, actual: int, expected: int | None) -> None:
    if expected is not None and actual != expected:
        raise RuntimeError(f"{name}_MISMATCH:actual={actual}:expected={expected}")


def _compile_production_selection(
    *,
    raw: Path,
    dataset: str,
    release: str,
    authority_manifest: str | Path | None,
    dataset_adapter_modules: Sequence[str],
    workers: int,
    progress_every: int,
    expected_discovered: int | None,
    expected_selected: int | None,
    expected_excluded: int | None,
    expected_raw_strict_valid: int | None,
    expected_authority_selected: int | None,
) -> dict[str, object]:
    for module in dataset_adapter_modules:
        importlib.import_module(module)
    authority = load_authority_manifest(authority_manifest)
    records = iter_candidate_records(raw, dataset=dataset, release=release)
    record_ids = {record.raw_sample_id for record in records}
    unknown_authority = sorted(set(authority) - record_ids)
    if unknown_authority:
        raise ValueError(
            "AUTHORITY_IDS_NOT_DISCOVERED:" + ",".join(unknown_authority[:20])
        )
    payloads = [(record, authority.get(record.raw_sample_id)) for record in records]
    dispositions: list[CandidateDisposition] = []
    if int(workers) <= 1:
        iterator = map(_classify_candidate, payloads)
        for completed, row in enumerate(iterator, 1):
            dispositions.append(row)
            if progress_every > 0 and (
                completed % progress_every == 0 or completed == len(payloads)
            ):
                print(
                    "[PRODUCTION_SELECTION_PROGRESS] "
                    f"completed={completed}/{len(payloads)} workers=1",
                    file=sys.stderr,
                    flush=True,
                )
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=max(1, int(workers))
        ) as pool:
            chunksize = max(1, len(payloads) // max(1, int(workers) * 16))
            iterator = pool.map(_classify_candidate, payloads, chunksize=chunksize)
            for completed, row in enumerate(iterator, 1):
                dispositions.append(row)
                if progress_every > 0 and (
                    completed % progress_every == 0
                    or completed == len(payloads)
                ):
                    print(
                        "[PRODUCTION_SELECTION_PROGRESS] "
                        f"completed={completed}/{len(payloads)} "
                        f"workers={int(workers)}",
                        file=sys.stderr,
                        flush=True,
                    )
    by_id = {row.raw_sample_id: row for row in dispositions}
    if len(by_id) != len(records):
        raise RuntimeError("PRODUCTION_DISPOSITION_DUPLICATE_SAMPLE_ID")
    for raw_id, authority_record in authority.items():
        row = by_id[raw_id]
        if row.status == "EXCLUDED" and row.reason.startswith(
            "IDENTITY_SDF_SERIALIZATION_ROUNDTRIP_UNSUPPORTED"
        ):
            continue
        if row.status != "SELECTED" or row.reason != (
            "STRICT_INVALID_WITH_VERIFIED_AUTHORITY"
        ):
            raise RuntimeError(f"AUTHORITY_ROW_NOT_USED_AS_RECOVERY:{raw_id}")
        by_id[raw_id] = CandidateDisposition(
            **{
                **row.as_dict(),
                "ligand_decision_status": authority_record.ligand_decision_status,
            }
        )
    selected = [row for _, row in sorted(by_id.items()) if row.status == "SELECTED"]
    excluded = [row for _, row in sorted(by_id.items()) if row.status != "SELECTED"]
    raw_selected_n = sum(
        row.ligand_decision_status
        == LigandDecisionStatus.RAW_PRESERVED_STRICT_VALID.value
        for row in selected
    )
    authority_selected_n = len(selected) - raw_selected_n
    _assert_expected("DISCOVERED_N", len(records), expected_discovered)
    _assert_expected("SELECTED_N", len(selected), expected_selected)
    _assert_expected("EXCLUDED_N", len(excluded), expected_excluded)
    _assert_expected("RAW_STRICT_VALID_N", raw_selected_n, expected_raw_strict_valid)
    _assert_expected(
        "AUTHORITY_SELECTED_N", authority_selected_n, expected_authority_selected
    )
    return {
        "authority": authority,
        "records": records,
        "by_id": by_id,
        "selected": selected,
        "excluded": excluded,
        "raw_selected_n": raw_selected_n,
        "authority_selected_n": authority_selected_n,
    }


def plan_production_workspace(
    *,
    raw_root: str | Path,
    dataset_root: str | Path,
    dataset: str,
    release: str,
    authority_manifest: str | Path | None = None,
    authority_trust_manifest: str | Path | None = None,
    dataset_adapter_modules: Sequence[str] = (),
    workers: int = 24,
    progress_every: int = 500,
    move_evidence_sources: Sequence[tuple[str, str | Path]] = (),
    expected_discovered: int | None = None,
    expected_selected: int | None = None,
    expected_excluded: int | None = None,
    expected_raw_strict_valid: int | None = None,
    expected_authority_selected: int | None = None,
) -> dict[str, object]:
    raw = Path(raw_root).expanduser().resolve()
    final_root = Path(dataset_root).expanduser().resolve()
    if not raw.is_dir():
        raise NotADirectoryError(raw)
    if final_root.exists():
        raise FileExistsError(final_root)
    compiled = _compile_production_selection(
        raw=raw,
        dataset=dataset,
        release=release,
        authority_manifest=authority_manifest,
        dataset_adapter_modules=dataset_adapter_modules,
        workers=workers,
        progress_every=progress_every,
        expected_discovered=expected_discovered,
        expected_selected=expected_selected,
        expected_excluded=expected_excluded,
        expected_raw_strict_valid=expected_raw_strict_valid,
        expected_authority_selected=expected_authority_selected,
    )
    trust_report = None
    if compiled["authority"]:
        if not authority_manifest or not authority_trust_manifest:
            raise ValueError("AUTHORITY_TRUST_MANIFEST_REQUIRED")
        trust_report = _validate_authority_trust_manifest(
            Path(authority_trust_manifest),
            Path(authority_manifest),
            expected_pass_n=len(compiled["authority"]),
        )
    checked_sources = _validate_evidence_sources(
        [(label, Path(path)) for label, path in move_evidence_sources],
        dataset_root=final_root,
    )
    if compiled["authority"] and authority_trust_manifest:
        trust_path = Path(authority_trust_manifest).expanduser().resolve()
        if not any(
            trust_path == source or trust_path.is_relative_to(source)
            for _, source in checked_sources
        ):
            raise ValueError("AUTHORITY_TRUST_MANIFEST_NOT_IN_MOVED_EVIDENCE_SOURCE")
    return {
        "contract_version": PRODUCTION_WORKSPACE_CONTRACT,
        "status": "PLAN_PASS_NO_FILES_MOVED",
        "selection_protocol": PRODUCTION_SELECTION_PROTOCOL,
        "dataset": str(dataset).strip().lower(),
        "release": str(release),
        "raw_root": str(raw),
        "dataset_root": str(final_root),
        "n_discovered": len(compiled["records"]),
        "n_selected": len(compiled["selected"]),
        "n_excluded": len(compiled["excluded"]),
        "n_raw_strict_valid_selected": int(compiled["raw_selected_n"]),
        "n_authority_selected": int(compiled["authority_selected_n"]),
        "authority_manifest_sha256": (
            sha256_file(Path(authority_manifest).expanduser().resolve())
            if authority_manifest
            else ""
        ),
        "authority_trust": trust_report or {},
        "evidence_sources": [
            {"label": label, "source": str(source)}
            for label, source in checked_sources
        ],
    }


def prepare_production_workspace(
    *,
    raw_root: str | Path,
    dataset_root: str | Path,
    dataset: str,
    release: str,
    authority_manifest: str | Path | None = None,
    authority_trust_manifest: str | Path | None = None,
    dataset_adapter_modules: Sequence[str] = (),
    workers: int = 24,
    progress_every: int = 500,
    move_evidence_sources: Sequence[tuple[str, str | Path]] = (),
    expected_discovered: int | None = None,
    expected_selected: int | None = None,
    expected_excluded: int | None = None,
    expected_raw_strict_valid: int | None = None,
    expected_authority_selected: int | None = None,
) -> dict[str, object]:
    raw = Path(raw_root).expanduser().resolve()
    final_root = Path(dataset_root).expanduser().resolve()
    if not raw.is_dir():
        raise NotADirectoryError(raw)
    if final_root.exists():
        raise FileExistsError(final_root)
    final_root.parent.mkdir(parents=True, exist_ok=True)
    stage_root = final_root.parent / f".{final_root.name}.staging-{uuid.uuid4().hex}"
    stage_root.mkdir(parents=False, exist_ok=False)
    moved: list[tuple[Path, Path]] = []
    try:
        source_authority_path = (
            Path(authority_manifest).expanduser().resolve()
            if authority_manifest
            else None
        )
        source_authority_sha256 = (
            sha256_file(source_authority_path)
            if source_authority_path is not None
            else ""
        )
        compiled = _compile_production_selection(
            raw=raw,
            dataset=dataset,
            release=release,
            authority_manifest=authority_manifest,
            dataset_adapter_modules=dataset_adapter_modules,
            workers=workers,
            progress_every=progress_every,
            expected_discovered=expected_discovered,
            expected_selected=expected_selected,
            expected_excluded=expected_excluded,
            expected_raw_strict_valid=expected_raw_strict_valid,
            expected_authority_selected=expected_authority_selected,
        )
        authority = compiled["authority"]
        records = compiled["records"]
        by_id = compiled["by_id"]
        selected = compiled["selected"]
        excluded = compiled["excluded"]
        raw_selected_n = int(compiled["raw_selected_n"])
        authority_selected_n = int(compiled["authority_selected_n"])
        source_trust_path = (
            Path(authority_trust_manifest).expanduser().resolve()
            if authority_trust_manifest
            else None
        )
        trust_report = None
        if authority:
            if source_authority_path is None or source_trust_path is None:
                raise ValueError("AUTHORITY_TRUST_MANIFEST_REQUIRED")
            trust_report = _validate_authority_trust_manifest(
                source_trust_path,
                source_authority_path,
                expected_pass_n=len(authority),
            )
        selection_dir = stage_root / "provenance" / "selection"
        selection_path = selection_dir / "production_samples.jsonl"
        exclusions_path = selection_dir / "excluded_samples.jsonl"
        disposition_path = selection_dir / "all_sample_dispositions.jsonl"
        _atomic_write(selection_path, _jsonl_bytes(row.as_dict() for row in selected))
        _atomic_write(exclusions_path, _jsonl_bytes(row.as_dict() for row in excluded))
        _atomic_write(
            disposition_path,
            _jsonl_bytes(by_id[key].as_dict() for key in sorted(by_id)),
        )
        frozen_authority_path, authority_report = _freeze_authority_manifest(
            records=authority,
            root=stage_root,
        )
        checked_sources = _validate_evidence_sources(
            [(label, Path(path)) for label, path in move_evidence_sources],
            dataset_root=final_root,
        )
        frozen_trust_report = None
        if source_trust_path is not None:
            if not any(
                source_trust_path == source or source_trust_path.is_relative_to(source)
                for _, source in checked_sources
            ):
                raise ValueError(
                    "AUTHORITY_TRUST_MANIFEST_NOT_IN_MOVED_EVIDENCE_SOURCE"
                )
            if authority:
                frozen_trust_report = _freeze_authority_trust_manifest(
                    source_path=source_trust_path,
                    stage_root=stage_root,
                    authority_manifest_path=source_authority_path,
                    expected_pass_n=len(authority),
                )
        relocated_source_authority_manifest = ""
        if source_authority_path is not None:
            for label, source in checked_sources:
                if source_authority_path == source or source_authority_path.is_relative_to(
                    source
                ):
                    base = Path("provenance") / "legacy_sources" / label
                    relocated_source_authority_manifest = (
                        base
                        if source.is_file()
                        else base / source_authority_path.relative_to(source)
                    ).as_posix()
                    break
        evidence_reports, moved = _move_evidence_sources(
            checked_sources,
            stage_root=stage_root,
        )
        manifest = {
            "contract_version": PRODUCTION_WORKSPACE_CONTRACT,
            "status": "FROZEN",
            "selection_protocol": PRODUCTION_SELECTION_PROTOCOL,
            "selection_revision": 1,
            "selection_revision_history": [],
            "dataset": str(dataset).strip().lower(),
            "release": str(release),
            "raw_root": str(raw),
            "dataset_root": str(final_root),
            "workers": int(workers),
            "n_discovered": len(records),
            "n_selected": len(selected),
            "n_excluded": len(excluded),
            "n_raw_strict_valid_selected": raw_selected_n,
            "n_authority_selected": authority_selected_n,
            "selection_manifest": selection_path.relative_to(stage_root).as_posix(),
            "selection_manifest_sha256": sha256_file(selection_path),
            "exclusions_manifest": exclusions_path.relative_to(stage_root).as_posix(),
            "exclusions_manifest_sha256": sha256_file(exclusions_path),
            "all_dispositions_manifest": disposition_path.relative_to(stage_root).as_posix(),
            "all_dispositions_manifest_sha256": sha256_file(disposition_path),
            "authority": authority_report,
            "authority_trust": frozen_trust_report or {},
            "source_authority_manifest": (
                str(source_authority_path) if source_authority_path is not None else ""
            ),
            "source_authority_manifest_sha256": source_authority_sha256,
            "relocated_source_authority_manifest": (
                relocated_source_authority_manifest
            ),
            "moved_legacy_evidence": evidence_reports,
        }
        manifest_path = stage_root / "production_workspace_manifest.json"
        _atomic_write(manifest_path, _json_bytes(manifest))
        _atomic_write(
            stage_root / "production_workspace_manifest.json.sha256",
            (sha256_file(manifest_path) + "  production_workspace_manifest.json\n").encode(
                "utf-8"
            ),
        )
        os.replace(stage_root, final_root)
        moved = []
        result = dict(manifest)
        result.update(
            {
                "production_workspace_manifest": str(
                    final_root / "production_workspace_manifest.json"
                ),
                "frozen_selection_manifest": str(
                    final_root / manifest["selection_manifest"]
                ),
                "frozen_authority_manifest": (
                    str(
                        final_root
                        / frozen_authority_path.relative_to(stage_root)
                    )
                    if frozen_authority_path is not None
                    else ""
                ),
            }
        )
        return result
    except Exception:
        for source, target in reversed(moved):
            if target.exists() and not source.exists():
                source.parent.mkdir(parents=True, exist_ok=True)
                os.replace(target, source)
        if stage_root.exists():
            shutil.rmtree(stage_root)
        raise


def load_production_workspace_manifest(root: str | Path) -> dict[str, object]:
    workspace = Path(root).expanduser().resolve()
    path = workspace / "production_workspace_manifest.json"
    sidecar = workspace / "production_workspace_manifest.json.sha256"
    sidecar_fields = sidecar.read_text(encoding="utf-8").strip().split()
    if not sidecar_fields or sidecar_fields[0] != sha256_file(path):
        raise ValueError("PRODUCTION_WORKSPACE_MANIFEST_SHA256_MISMATCH")
    obj = json.loads(path.read_text(encoding="utf-8"))
    if obj.get("contract_version") != PRODUCTION_WORKSPACE_CONTRACT:
        raise ValueError("PRODUCTION_WORKSPACE_CONTRACT_MISMATCH")
    if obj.get("status") != "FROZEN":
        raise ValueError("PRODUCTION_WORKSPACE_NOT_FROZEN")
    selection_protocol = str(obj.get("selection_protocol", "")).strip()
    if selection_protocol and selection_protocol != PRODUCTION_SELECTION_PROTOCOL:
        raise ValueError(
            "PRODUCTION_WORKSPACE_SELECTION_PROTOCOL_MISMATCH:"
            f"actual={selection_protocol}:expected={PRODUCTION_SELECTION_PROTOCOL}"
        )
    if Path(str(obj.get("dataset_root", ""))).resolve() != workspace:
        raise ValueError("PRODUCTION_WORKSPACE_ROOT_MISMATCH")
    for path_key, hash_key in (
        ("selection_manifest", "selection_manifest_sha256"),
        ("exclusions_manifest", "exclusions_manifest_sha256"),
        ("all_dispositions_manifest", "all_dispositions_manifest_sha256"),
    ):
        artifact = workspace / str(obj[path_key])
        if sha256_file(artifact) != str(obj[hash_key]):
            raise ValueError(f"PRODUCTION_WORKSPACE_HASH_MISMATCH:{path_key}")
    authority = dict(obj.get("authority", {}))
    if int(authority.get("n", 0)):
        manifest = workspace / str(authority["path"])
        if sha256_file(manifest) != str(authority["sha256"]):
            raise ValueError("PRODUCTION_WORKSPACE_AUTHORITY_HASH_MISMATCH")
        loaded = load_authority_manifest(manifest)
        if len(loaded) != int(authority["n"]):
            raise ValueError("PRODUCTION_WORKSPACE_AUTHORITY_COUNT_MISMATCH")
        for raw_id, record in loaded.items():
            for field in (
                "identity_sdf",
                "raw_ligand_sdf",
                "apo_pdb",
                "holo_pdb",
                "ligand_target_sdf",
                "entry_mmcif",
                "ccd_cif",
            ):
                value = str(getattr(record, field)).strip()
                if not value:
                    continue
                resolved = Path(value).resolve()
                if any(
                    resolved.is_relative_to(legacy.resolve())
                    for legacy in SERVER_LEGACY_EVIDENCE_ROOTS
                ):
                    raise ValueError(
                        "PRODUCTION_WORKSPACE_DEPENDS_ON_OUTPUTS_OR_TMP:"
                        f"{raw_id}:{field}:{resolved}"
                    )
        trust = dict(obj.get("authority_trust", {}))
        trust_rel = str(trust.get("path", "")).strip()
        if not trust_rel:
            raise ValueError("PRODUCTION_WORKSPACE_AUTHORITY_TRUST_MISSING")
        frozen_trust = workspace / trust_rel
        _validate_authority_trust_manifest(
            frozen_trust,
            manifest,
            expected_pass_n=len(loaded),
        )
    moved_evidence = obj.get("moved_legacy_evidence", [])
    if not isinstance(moved_evidence, list):
        raise ValueError("PRODUCTION_WORKSPACE_EVIDENCE_REPORT_INVALID")
    for row in moved_evidence:
        if not isinstance(row, dict):
            raise ValueError("PRODUCTION_WORKSPACE_EVIDENCE_ROW_INVALID")
        label = str(row.get("label", ""))
        frozen = workspace / str(row.get("frozen_path", ""))
        print(
            "[EVIDENCE_VERIFY_START] "
            f"label={label} path={frozen}",
            flush=True,
        )
        actual = _path_inventory(frozen)
        expected = {
            key: row.get(key)
            for key in ("file_n", "total_bytes", "tree_uid", "files")
        }
        if actual != expected:
            raise ValueError(
                f"PRODUCTION_WORKSPACE_EVIDENCE_HASH_MISMATCH:{label}"
            )
        print(
            "[EVIDENCE_VERIFY_PASS] "
            f"label={label} files={actual['file_n']} "
            f"bytes={actual['total_bytes']} tree_uid={actual['tree_uid']}",
            flush=True,
        )
    return obj


def _read_jsonl_rows(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise TypeError(f"JSONL_OBJECT_REQUIRED:{path}:line={line_no}")
        rows.append(dict(row))
    return rows


def revise_production_workspace_selection(
    root: str | Path,
    *,
    reason: str,
    workers: int = 24,
    progress_every: int = 500,
    dataset_adapter_modules: Sequence[str] = (),
    expected_selected: int | None = None,
    expected_excluded: int | None = None,
    expected_removed_ids: Sequence[str] = (),
) -> dict[str, object]:
    """Append a stricter selection revision to an unpublished workspace.

    The original selection files and the parent workspace manifest remain
    byte-for-byte available.  The top-level manifest is replaced last and only
    after the current admission code has proved that the new selection is a
    strict subset of the frozen parent selection.  A formally published
    AIDocking root is immutable and cannot be revised by this path.
    """

    workspace = Path(root).expanduser().resolve()
    parent = load_production_workspace_manifest(workspace)
    if (workspace / "aidocking_v2" / "root_manifest.json").exists():
        raise RuntimeError("PUBLISHED_AIDOCKING_ROOT_SELECTION_REVISION_FORBIDDEN")
    reason = str(reason).strip()
    if not reason:
        raise ValueError("SELECTION_REVISION_REASON_REQUIRED")

    authority_report = dict(parent.get("authority", {}))
    authority_manifest = (
        workspace / str(authority_report["path"])
        if int(authority_report.get("n", 0))
        else None
    )
    compiled = _compile_production_selection(
        raw=Path(str(parent["raw_root"])).expanduser().resolve(),
        dataset=str(parent["dataset"]),
        release=str(parent["release"]),
        authority_manifest=authority_manifest,
        dataset_adapter_modules=dataset_adapter_modules,
        workers=workers,
        progress_every=progress_every,
        expected_discovered=int(parent["n_discovered"]),
        expected_selected=expected_selected,
        expected_excluded=expected_excluded,
        expected_raw_strict_valid=None,
        expected_authority_selected=None,
    )
    parent_selection_path = workspace / str(parent["selection_manifest"])
    parent_selected_ids = {
        str(row["raw_sample_id"]) for row in _read_jsonl_rows(parent_selection_path)
    }
    selected_ids = {row.raw_sample_id for row in compiled["selected"]}
    added_ids = sorted(selected_ids - parent_selected_ids)
    removed_ids = sorted(parent_selected_ids - selected_ids)
    if added_ids:
        raise RuntimeError(
            "SELECTION_REVISION_MUST_NOT_ADD_SAMPLES:" + ",".join(added_ids[:20])
        )
    if not removed_ids:
        raise RuntimeError("SELECTION_REVISION_REMOVED_NO_SAMPLES")
    expected_removed = sorted({str(value) for value in expected_removed_ids})
    if expected_removed and removed_ids != expected_removed:
        raise RuntimeError(
            "SELECTION_REVISION_REMOVED_ID_MISMATCH:"
            f"actual={removed_ids}:expected={expected_removed}"
        )

    parent_manifest_path = workspace / "production_workspace_manifest.json"
    parent_sidecar_path = workspace / "production_workspace_manifest.json.sha256"
    parent_manifest_bytes = parent_manifest_path.read_bytes()
    parent_sidecar_bytes = parent_sidecar_path.read_bytes()
    parent_manifest_sha256 = sha256_bytes(parent_manifest_bytes)
    revision = int(parent.get("selection_revision", 1)) + 1
    revisions_root = workspace / "provenance" / "selection_revisions"
    revisions_root.mkdir(parents=True, exist_ok=True)
    stage = revisions_root / f".revision_{revision:04d}.{uuid.uuid4().hex}.staging"
    stage.mkdir(parents=False, exist_ok=False)
    final_revision: Path | None = None
    top_manifest_replaced = False
    try:
        selection_path = stage / "production_samples.jsonl"
        exclusions_path = stage / "excluded_samples.jsonl"
        dispositions_path = stage / "all_sample_dispositions.jsonl"
        _atomic_write(
            selection_path,
            _jsonl_bytes(row.as_dict() for row in compiled["selected"]),
        )
        _atomic_write(
            exclusions_path,
            _jsonl_bytes(row.as_dict() for row in compiled["excluded"]),
        )
        _atomic_write(
            dispositions_path,
            _jsonl_bytes(
                compiled["by_id"][key].as_dict()
                for key in sorted(compiled["by_id"])
            ),
        )
        _atomic_write(stage / "parent_production_workspace_manifest.json", parent_manifest_bytes)
        _atomic_write(
            stage / "parent_production_workspace_manifest.json.sha256",
            parent_sidecar_bytes,
        )
        failed_report = workspace / "aidocking_v2" / "build_report.json"
        if failed_report.is_file():
            _copy_exact(failed_report, stage / "failed_aidocking_build_report.json")

        selection_sha256 = sha256_file(selection_path)
        final_revision = revisions_root / (
            f"revision_{revision:04d}_{selection_sha256[:12]}"
        )
        if final_revision.exists():
            raise FileExistsError(final_revision)
        os.replace(stage, final_revision)

        relative_revision = final_revision.relative_to(workspace)
        updated = dict(parent)
        history = list(parent.get("selection_revision_history", []))
        history.append(
            {
                "revision": revision,
                "reason": reason,
                "selection_protocol": PRODUCTION_SELECTION_PROTOCOL,
                "parent_production_workspace_manifest_sha256": parent_manifest_sha256,
                "parent_manifest_archive": (
                    relative_revision / "parent_production_workspace_manifest.json"
                ).as_posix(),
                "removed_raw_sample_ids": removed_ids,
            }
        )
        updated.update(
            {
                "selection_protocol": PRODUCTION_SELECTION_PROTOCOL,
                "selection_revision": revision,
                "selection_revision_reason": reason,
                "selection_revision_history": history,
                "workers": int(workers),
                "n_selected": len(compiled["selected"]),
                "n_excluded": len(compiled["excluded"]),
                "n_raw_strict_valid_selected": int(compiled["raw_selected_n"]),
                "n_authority_selected": int(compiled["authority_selected_n"]),
                "selection_manifest": (
                    relative_revision / "production_samples.jsonl"
                ).as_posix(),
                "selection_manifest_sha256": selection_sha256,
                "exclusions_manifest": (
                    relative_revision / "excluded_samples.jsonl"
                ).as_posix(),
                "exclusions_manifest_sha256": sha256_file(
                    final_revision / "excluded_samples.jsonl"
                ),
                "all_dispositions_manifest": (
                    relative_revision / "all_sample_dispositions.jsonl"
                ).as_posix(),
                "all_dispositions_manifest_sha256": sha256_file(
                    final_revision / "all_sample_dispositions.jsonl"
                ),
            }
        )
        _atomic_write(parent_manifest_path, _json_bytes(updated))
        top_manifest_replaced = True
        _atomic_write(
            parent_sidecar_path,
            (
                sha256_file(parent_manifest_path)
                + "  production_workspace_manifest.json\n"
            ).encode("utf-8"),
        )
        verified = load_production_workspace_manifest(workspace)
    except Exception:
        if top_manifest_replaced:
            _atomic_write(parent_manifest_path, parent_manifest_bytes)
            _atomic_write(parent_sidecar_path, parent_sidecar_bytes)
        if stage.exists():
            shutil.rmtree(stage)
        if final_revision is not None and final_revision.exists():
            shutil.rmtree(final_revision)
        raise
    return {
        "status": "SELECTION_REVISION_FROZEN",
        "dataset_root": str(workspace),
        "selection_revision": revision,
        "selection_protocol": PRODUCTION_SELECTION_PROTOCOL,
        "n_selected": int(verified["n_selected"]),
        "n_excluded": int(verified["n_excluded"]),
        "n_raw_strict_valid_selected": int(
            verified["n_raw_strict_valid_selected"]
        ),
        "n_authority_selected": int(verified["n_authority_selected"]),
        "removed_raw_sample_ids": removed_ids,
        "revision_directory": str(final_revision),
        "production_workspace_manifest_sha256": sha256_file(parent_manifest_path),
    }
