from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


UID_SCHEMA_VERSION = "coflowdock-data-v2-candidate-uid-v1"


def canonical_json_bytes(value: Any) -> bytes:
    """Return deterministic UTF-8 JSON bytes.

    The function rejects non-finite floats because JSON spellings for NaN/Inf
    are not portable identifiers.
    """

    def _check(x: Any) -> None:
        if isinstance(x, float) and not math.isfinite(x):
            raise ValueError("non-finite float is forbidden in UID payload")
        if isinstance(x, Mapping):
            for k, v in x.items():
                if not isinstance(k, str):
                    raise TypeError("UID mapping keys must be strings")
                _check(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                _check(v)

    _check(value)
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _uid(kind: str, payload: Mapping[str, Any]) -> str:
    body = {
        "uid_schema": UID_SCHEMA_VERSION,
        "kind": kind,
        "payload": payload,
    }
    return f"{kind}:sha256:{sha256_bytes(canonical_json_bytes(body))}"


def sample_uid(
    *,
    dataset: str,
    release: str,
    raw_sample_id: str,
    component_identity: str,
) -> str:
    """Stable semantic sample identity.

    It intentionally excludes source file hashes, builder versions and schema
    versions. Those belong to source_snapshot_uid, artifact_uid and build_uid.
    """
    return _uid(
        "sample",
        {
            "dataset": str(dataset),
            "release": str(release),
            "raw_sample_id": str(raw_sample_id),
            "component_identity": str(component_identity),
        },
    )


def source_snapshot_uid(
    *,
    sample_uid_value: str,
    sources: Sequence[Mapping[str, str]],
) -> str:
    normalized = sorted(
        (
            {
                "role": str(x["role"]),
                "content_sha256": str(x["content_sha256"]),
            }
            for x in sources
        ),
        key=lambda x: (x["role"], x["content_sha256"]),
    )
    return _uid(
        "source_snapshot",
        {"sample_uid": sample_uid_value, "sources": normalized},
    )


def artifact_uid(
    *,
    artifact_type: str,
    schema_version: str,
    producer_protocol: str,
    dependency_uids: Iterable[str],
    content_sha256: str,
) -> str:
    return _uid(
        "artifact",
        {
            "artifact_type": str(artifact_type),
            "schema_version": str(schema_version),
            "producer_protocol": str(producer_protocol),
            "dependency_uids": sorted(str(x) for x in dependency_uids),
            "content_sha256": str(content_sha256),
        },
    )


def build_uid(
    *,
    manifest_sha256: str,
    protocol_bundle: Mapping[str, Any],
    software_versions: Mapping[str, str],
    build_parameters: Mapping[str, Any],
) -> str:
    return _uid(
        "build",
        {
            "manifest_sha256": str(manifest_sha256),
            "protocol_bundle": dict(protocol_bundle),
            "software_versions": dict(sorted(software_versions.items())),
            "build_parameters": dict(build_parameters),
        },
    )


def runtime_versions() -> dict[str, str]:
    versions = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for name in ("rdkit", "torch", "Bio", "gemmi"):
        try:
            mod = __import__(name)
            versions[name] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            versions[name] = "NOT_INSTALLED"
    return versions


def canonical_tree_hash(root: str | Path, *, exclude_names: Iterable[str] = ()) -> str:
    root_p = Path(root)
    excluded = set(exclude_names)
    rows: list[dict[str, str]] = []
    for p in sorted(x for x in root_p.rglob("*") if x.is_file()):
        if p.name in excluded:
            continue
        rows.append({"path": p.relative_to(root_p).as_posix(), "sha256": sha256_file(p)})
    return sha256_bytes(canonical_json_bytes(rows))

