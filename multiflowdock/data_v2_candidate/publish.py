from __future__ import annotations

import json
import hashlib
import os
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .contracts import (
    ARTIFACT_MANIFEST_CONTRACT_VERSION,
    ArtifactRegistry,
    ArtifactVisibility,
)
from .errors import ContractError
from .identity import artifact_uid, canonical_json_bytes, sha256_bytes


@dataclass(frozen=True)
class ArtifactPayload:
    artifact_type: str
    payload: Mapping[str, Any]
    extension: str = ".json"


def _safe_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return cleaned[:120] or "sample"


def _fsync_dir(path: Path) -> None:
    if os.name == "nt":
        # Windows does not support opening a directory with os.open for fsync.
        # Production publication is Linux-only; file fsync and atomic replace
        # remain exercised on Windows fixtures.
        return
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_fsync(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def publish_sample_atomic(
    *,
    root: str | Path,
    sample_uid: str,
    source_snapshot_uid: str,
    build_uid: str,
    registry: ArtifactRegistry,
    artifacts: Sequence[ArtifactPayload],
    required_mode: str | None = "training",
    overwrite: bool = False,
    recover_incomplete: bool = False,
) -> Path:
    """Publish one sample transactionally on a single filesystem.

    Artifacts are written and fsynced in a sibling staging directory. The staged
    directory is atomically renamed into the visible samples directory, then the
    pending manifest is atomically renamed to ``artifact_manifest.json`` last.
    Strict loaders only recognize samples with the final manifest.
    """
    root_p = Path(root)
    samples_root = root_p / "samples"
    staging_root = root_p / ".staging"
    samples_root.mkdir(parents=True, exist_ok=True)
    staging_root.mkdir(parents=True, exist_ok=True)
    _fsync_dir(root_p)
    sample_name = _safe_component(sample_uid)
    final_dir = samples_root / sample_name
    if not sample_uid or not source_snapshot_uid or not build_uid:
        raise ContractError("sample/source/build UIDs must be non-empty")
    if overwrite:
        raise ContractError(
            "overwrite publication is intentionally unsupported in the Data V2 "
            "candidate: replacing a visible sample would require a separately "
            "reviewed transactional generation-switch contract"
        )
    if final_dir.exists():
        if (final_dir / "artifact_manifest.json").is_file():
            raise FileExistsError(final_dir)
        if not recover_incomplete:
            raise ContractError(
                f"incomplete unpublished sample directory exists: {final_dir}; "
                "set recover_incomplete=True to quarantine it explicitly"
            )
        quarantine_root = root_p / ".quarantine"
        quarantine_root.mkdir(parents=True, exist_ok=True)
        quarantine = quarantine_root / (
            f"{sample_name}.incomplete.{os.getpid()}.{uuid.uuid4().hex}"
        )
        os.replace(final_dir, quarantine)
        _fsync_dir(quarantine_root)
        _fsync_dir(samples_root)
    artifact_types = [str(item.artifact_type) for item in artifacts]
    if len(artifact_types) != len(set(artifact_types)):
        raise ContractError("duplicate artifact_type in publication request")
    if required_mode is not None:
        registry.validate_required_artifacts(required_mode, artifact_types)
    # Keep the transient path short enough for Windows fixture tests while the
    # final sample directory remains human-identifiable. Production publishing
    # is Linux-only, but deterministic contract tests must not depend on the
    # host's legacy MAX_PATH setting.
    stage_key = hashlib.sha256(sample_uid.encode("utf-8")).hexdigest()[:16]
    stage = staging_root / f"{stage_key}.{os.getpid()}.{uuid.uuid4().hex[:12]}"
    stage.mkdir(parents=False, exist_ok=False)
    manifest_entries: list[dict[str, Any]] = []
    try:
        for item in sorted(artifacts, key=lambda x: x.artifact_type):
            spec = registry.require(item.artifact_type)
            spec.validate_payload(item.payload)
            spec.validate_identity_bindings(
                item.payload,
                {
                    "sample_uid": sample_uid,
                    "source_snapshot_uid": source_snapshot_uid,
                    "build_uid": build_uid,
                },
                require_context=True,
            )
            if item.extension != ".json":
                raise ContractError(
                    "candidate atomic publisher currently accepts canonical JSON only; "
                    "PT/tensor producer integration remains unresolved"
                )
            visibility_dir = "input" if spec.visibility is ArtifactVisibility.INPUT else "target"
            rel = Path(visibility_dir) / f"{item.artifact_type}{item.extension}"
            data = canonical_json_bytes(dict(item.payload))
            content_sha = sha256_bytes(data)
            auid = artifact_uid(
                artifact_type=spec.artifact_type,
                schema_version=spec.schema_version,
                producer_protocol=spec.producer_protocol,
                dependency_uids=(sample_uid, source_snapshot_uid, build_uid),
                content_sha256=content_sha,
            )
            _write_fsync(stage / rel, data)
            manifest_entries.append(
                {
                    "artifact_type": spec.artifact_type,
                    "schema_version": spec.schema_version,
                    "producer_protocol": spec.producer_protocol,
                    "visibility": spec.visibility.value,
                    "relative_path": rel.as_posix(),
                    "payload_keys": sorted(item.payload.keys()),
                    "content_sha256": content_sha,
                    "artifact_uid": auid,
                    "dependency_uids": [sample_uid, source_snapshot_uid, build_uid],
                }
            )
        registry.validate_manifest_artifacts(manifest_entries)
        manifest = {
            "contract_version": ARTIFACT_MANIFEST_CONTRACT_VERSION,
            "sample_uid": sample_uid,
            "source_snapshot_uid": source_snapshot_uid,
            "build_uid": build_uid,
            "artifacts": manifest_entries,
            "integration_status": "CANDIDATE_ONLY_NOT_CURRENT_MODEL_FORWARD_READY",
        }
        pending = stage / ".artifact_manifest.pending.json"
        _write_fsync(pending, canonical_json_bytes(manifest))
        for d in sorted((p for p in stage.rglob("*") if p.is_dir()), reverse=True):
            _fsync_dir(d)
        _fsync_dir(stage)
        os.replace(stage, final_dir)
        _fsync_dir(samples_root)
        os.replace(
            final_dir / ".artifact_manifest.pending.json",
            final_dir / "artifact_manifest.json",
        )
        _fsync_dir(final_dir)
        _fsync_dir(samples_root)
        return final_dir
    except Exception:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
        raise

