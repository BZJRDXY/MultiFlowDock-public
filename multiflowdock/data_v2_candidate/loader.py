from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

from .contracts import (
    ARTIFACT_MANIFEST_CONTRACT_VERSION,
    ArtifactRegistry,
    ArtifactVisibility,
)
from .errors import ArtifactIntegrityError, ContractError, ProtectedKeyCollisionError
from .identity import artifact_uid, canonical_json_bytes, sha256_bytes, sha256_file


class LoadMode(str, Enum):
    INPUT_ONLY = "input_only"
    TRAINING = "training"


@dataclass(frozen=True)
class LoadedV2Sample:
    sample_uid: str
    source_snapshot_uid: str
    build_uid: str
    inputs: Mapping[str, Any]
    targets: Mapping[str, Any]
    artifact_payloads: Mapping[str, Mapping[str, Any]]
    artifact_visibilities: Mapping[str, str]


class StrictV2Loader:
    def __init__(
        self,
        *,
        root: str | Path,
        registry: ArtifactRegistry,
        mode: LoadMode | str = LoadMode.INPUT_ONLY,
    ) -> None:
        self.root = Path(root)
        self.registry = registry
        self.mode = LoadMode(mode)

    def _sample_dirs(self) -> list[Path]:
        samples_root = self.root / "samples"
        if not samples_root.is_dir():
            return []
        # Manifest is the visibility marker. Directories without it are ignored.
        return sorted(
            p for p in samples_root.iterdir() if p.is_dir() and (p / "artifact_manifest.json").is_file()
        )

    def __len__(self) -> int:
        return len(self._sample_dirs())

    def load_index(self, index: int) -> LoadedV2Sample:
        return self.load_dir(self._sample_dirs()[index])

    def load_dir(self, sample_dir: str | Path) -> LoadedV2Sample:
        d = Path(sample_dir)
        manifest_path = d / "artifact_manifest.json"
        if not manifest_path.is_file():
            raise ContractError(f"sample is not published: missing {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ContractError(f"artifact manifest is not an object: {manifest_path}")
        required_manifest_keys = {
            "contract_version",
            "sample_uid",
            "source_snapshot_uid",
            "build_uid",
            "artifacts",
        }
        missing_manifest_keys = sorted(required_manifest_keys - set(manifest))
        if missing_manifest_keys:
            raise ContractError(
                f"artifact manifest missing keys={missing_manifest_keys}"
            )
        if str(manifest["contract_version"]) != ARTIFACT_MANIFEST_CONTRACT_VERSION:
            raise ContractError(
                f"unsupported artifact manifest contract_version={manifest['contract_version']!r}"
            )
        sample_uid = str(manifest["sample_uid"])
        source_uid = str(manifest["source_snapshot_uid"])
        build_uid_value = str(manifest["build_uid"])
        if not sample_uid or not source_uid or not build_uid_value:
            raise ContractError("manifest identity UIDs must be non-empty")
        entries = manifest.get("artifacts", [])
        if not isinstance(entries, list):
            raise ContractError("manifest artifacts must be a list")
        self.registry.validate_manifest_artifacts(entries)
        self.registry.validate_required_artifacts(
            self.mode.value,
            (str(entry["artifact_type"]) for entry in entries),
        )
        flat_inputs: dict[str, Any] = {}
        flat_targets: dict[str, Any] = {}
        payloads: dict[str, Mapping[str, Any]] = {}
        visibilities: dict[str, str] = {}
        for entry in entries:
            visibility = ArtifactVisibility(str(entry["visibility"]))
            if self.mode is LoadMode.INPUT_ONLY and visibility is ArtifactVisibility.TARGET:
                # Deliberately do not stat/open/hash the target path in input-only mode.
                continue
            rel = Path(str(entry["relative_path"]))
            if rel.is_absolute() or ".." in rel.parts:
                raise ContractError(f"unsafe artifact path={rel}")
            path = d / rel
            if not path.is_file():
                raise FileNotFoundError(path)
            content_sha = sha256_file(path)
            if content_sha != str(entry["content_sha256"]):
                raise ArtifactIntegrityError(
                    f"content hash mismatch artifact={entry['artifact_type']}"
                )
            spec = self.registry.require(str(entry["artifact_type"]))
            expected_dependencies = [sample_uid, source_uid, build_uid_value]
            if [str(x) for x in entry["dependency_uids"]] != expected_dependencies:
                raise ArtifactIntegrityError(
                    f"artifact dependency UID mismatch artifact={spec.artifact_type}"
                )
            expected_uid = artifact_uid(
                artifact_type=spec.artifact_type,
                schema_version=spec.schema_version,
                producer_protocol=spec.producer_protocol,
                dependency_uids=(sample_uid, source_uid, build_uid_value),
                content_sha256=content_sha,
            )
            if expected_uid != str(entry["artifact_uid"]):
                raise ArtifactIntegrityError(
                    f"artifact UID mismatch artifact={spec.artifact_type}"
                )
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ContractError(f"artifact payload is not object: {path}")
            actual_payload_keys = sorted(str(x) for x in payload.keys())
            if actual_payload_keys != sorted(str(x) for x in entry["payload_keys"]):
                raise ArtifactIntegrityError(
                    f"payload key manifest mismatch artifact={spec.artifact_type}"
                )
            spec.validate_payload(payload)
            spec.validate_identity_bindings(
                payload,
                {
                    "sample_uid": sample_uid,
                    "source_snapshot_uid": source_uid,
                    "build_uid": build_uid_value,
                },
                require_context=True,
            )
            payloads[spec.artifact_type] = payload
            visibilities[spec.artifact_type] = visibility.value
            dest = flat_inputs if visibility is ArtifactVisibility.INPUT else flat_targets
            for key, value in payload.items():
                if key in dest:
                    raise ProtectedKeyCollisionError(
                        f"duplicate loaded key={key} artifact={spec.artifact_type}"
                    )
                dest[key] = value
        return LoadedV2Sample(
            sample_uid=sample_uid,
            source_snapshot_uid=source_uid,
            build_uid=build_uid_value,
            inputs=flat_inputs,
            targets=flat_targets,
            artifact_payloads=payloads,
            artifact_visibilities=visibilities,
        )


class InputCompatibilityAdapter:
    """Minimal adapter that exposes only INPUT keys.

    It intentionally does not invent current-model torsion/protein fields.
    A complete current-model forward remains an explicit integration gate.
    """

    integration_status = "UNRESOLVED_REQUIRES_FROZEN_TORSION_AND_PROTEIN_PAYLOADS"

    def __call__(self, sample: LoadedV2Sample) -> dict[str, Any]:
        return dict(sample.inputs)

