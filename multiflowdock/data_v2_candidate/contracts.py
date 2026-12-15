from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping

from .errors import ContractError, ProtectedKeyCollisionError


class ArtifactVisibility(str, Enum):
    INPUT = "INPUT"
    TARGET = "TARGET"


ARTIFACT_MANIFEST_CONTRACT_VERSION = (
    "coflowdock-data-v2-candidate-artifact-manifest-v2"
)


@dataclass(frozen=True)
class ArtifactSpec:
    artifact_type: str
    schema_version: str
    visibility: ArtifactVisibility
    producer_protocol: str
    required_keys: frozenset[str] = field(default_factory=frozenset)
    optional_keys: frozenset[str] = field(default_factory=frozenset)
    protected_keys: frozenset[str] = field(default_factory=frozenset)
    identity_bindings: tuple[tuple[str, str], ...] = tuple()

    def validate_payload(self, payload: Mapping[str, Any]) -> None:
        keys = set(payload)
        missing = set(self.required_keys) - keys
        if missing:
            raise ContractError(
                f"artifact={self.artifact_type} missing required keys={sorted(missing)}"
            )
        allowed = set(self.required_keys) | set(self.optional_keys)
        unknown = keys - allowed
        if unknown:
            raise ContractError(
                f"artifact={self.artifact_type} has undeclared keys={sorted(unknown)}"
            )
        undeclared_protected = set(self.protected_keys) - allowed
        if undeclared_protected:
            raise ContractError(
                f"artifact={self.artifact_type} protected keys are not declared: "
                f"{sorted(undeclared_protected)}"
            )
        self.validate_identity_bindings(payload, {})

    def validate_identity_bindings(
        self,
        payload: Mapping[str, Any],
        context: Mapping[str, Any],
        *,
        require_context: bool = False,
    ) -> None:
        for payload_key, context_key in self.identity_bindings:
            if payload_key not in payload:
                raise ContractError(
                    f"artifact={self.artifact_type} identity binding key missing: {payload_key}"
                )
            if context_key not in context:
                if require_context:
                    raise ContractError(
                        f"artifact={self.artifact_type} identity context missing: {context_key}"
                    )
                continue
            if str(payload[payload_key]) != str(context[context_key]):
                raise ContractError(
                    f"artifact={self.artifact_type} identity mismatch "
                    f"payload[{payload_key}]={payload[payload_key]!r} "
                    f"manifest[{context_key}]={context[context_key]!r}"
                )


class ArtifactRegistry:
    """Typed INPUT/TARGET artifact registry with protected-key ownership."""

    def __init__(self) -> None:
        self._specs: dict[str, ArtifactSpec] = {}
        self._protected_owner: dict[str, str] = {}
        self._required_by_mode: dict[str, frozenset[str]] = {}

    def register(self, spec: ArtifactSpec) -> None:
        if spec.artifact_type in self._specs:
            raise ContractError(f"duplicate artifact_type={spec.artifact_type}")
        for key in sorted(spec.protected_keys):
            owner = self._protected_owner.get(key)
            if owner is not None:
                raise ProtectedKeyCollisionError(
                    f"protected key={key} already owned by artifact={owner}; "
                    f"new artifact={spec.artifact_type}"
                )
        self._specs[spec.artifact_type] = spec
        for key in spec.protected_keys:
            self._protected_owner[key] = spec.artifact_type

    def require(self, artifact_type: str) -> ArtifactSpec:
        try:
            return self._specs[artifact_type]
        except KeyError as e:
            raise ContractError(f"unregistered artifact_type={artifact_type}") from e

    def set_required_artifact_types(
        self,
        mode: str,
        artifact_types: Iterable[str],
    ) -> None:
        normalized = frozenset(str(x) for x in artifact_types)
        unknown = sorted(normalized - set(self._specs))
        if unknown:
            raise ContractError(
                f"required artifact types are not registered for mode={mode}: {unknown}"
            )
        self._required_by_mode[str(mode)] = normalized

    def required_artifact_types(self, mode: str) -> frozenset[str]:
        try:
            return self._required_by_mode[str(mode)]
        except KeyError as exc:
            raise ContractError(f"no required artifact profile for mode={mode}") from exc

    def validate_required_artifacts(
        self,
        mode: str,
        artifact_types: Iterable[str],
    ) -> None:
        actual = {str(x) for x in artifact_types}
        required = set(self.required_artifact_types(mode))
        missing = sorted(required - actual)
        if missing:
            raise ContractError(
                f"mode={mode} missing required artifact types={missing}"
            )

    def validate_manifest_artifacts(self, artifacts: Iterable[Mapping[str, Any]]) -> None:
        seen_types: set[str] = set()
        seen_keys: dict[str, str] = {}
        seen_paths: set[str] = set()
        required_entry_keys = {
            "artifact_type",
            "schema_version",
            "producer_protocol",
            "visibility",
            "relative_path",
            "payload_keys",
            "content_sha256",
            "artifact_uid",
            "dependency_uids",
        }
        for entry in artifacts:
            missing_entry_keys = sorted(required_entry_keys - set(entry))
            if missing_entry_keys:
                raise ContractError(
                    f"artifact manifest entry missing keys={missing_entry_keys}"
                )
            atype = str(entry["artifact_type"])
            if atype in seen_types:
                raise ContractError(f"duplicate artifact entry type={atype}")
            seen_types.add(atype)
            spec = self.require(atype)
            if str(entry["schema_version"]) != spec.schema_version:
                raise ContractError(
                    f"artifact={atype} schema_version={entry['schema_version']!r} "
                    f"expected={spec.schema_version!r}"
                )
            if str(entry["producer_protocol"]) != spec.producer_protocol:
                raise ContractError(
                    f"artifact={atype} producer_protocol={entry['producer_protocol']!r} "
                    f"expected={spec.producer_protocol!r}"
                )
            visibility = ArtifactVisibility(str(entry["visibility"]))
            if visibility is not spec.visibility:
                raise ContractError(
                    f"artifact={atype} visibility={visibility.value} expected={spec.visibility.value}"
                )
            relative_path = str(entry["relative_path"])
            if relative_path in seen_paths:
                raise ContractError(f"duplicate artifact relative_path={relative_path}")
            seen_paths.add(relative_path)
            payload_keys_raw = entry["payload_keys"]
            if not isinstance(payload_keys_raw, list):
                raise ContractError(f"artifact={atype} payload_keys must be a list")
            payload_keys = [str(x) for x in payload_keys_raw]
            if len(payload_keys) != len(set(payload_keys)):
                raise ContractError(f"artifact={atype} payload_keys contain duplicates")
            declared = set(payload_keys)
            missing_payload_keys = sorted(set(spec.required_keys) - declared)
            unknown_payload_keys = sorted(
                declared - set(spec.required_keys) - set(spec.optional_keys)
            )
            if missing_payload_keys or unknown_payload_keys:
                raise ContractError(
                    f"artifact={atype} manifest payload keys invalid "
                    f"missing={missing_payload_keys} unknown={unknown_payload_keys}"
                )
            for key in payload_keys:
                key = str(key)
                if key in seen_keys:
                    raise ProtectedKeyCollisionError(
                        f"payload key={key} appears in artifact={seen_keys[key]} and {atype}"
                    )
                seen_keys[key] = atype
            deps = entry["dependency_uids"]
            if not isinstance(deps, list) or len(deps) != 3 or any(not str(x) for x in deps):
                raise ContractError(
                    f"artifact={atype} dependency_uids must contain three non-empty values"
                )
            content_sha = str(entry["content_sha256"])
            if len(content_sha) != 64 or any(
                ch not in "0123456789abcdef" for ch in content_sha.lower()
            ):
                raise ContractError(
                    f"artifact={atype} invalid content_sha256={content_sha!r}"
                )
            artifact_uid_value = str(entry["artifact_uid"])
            artifact_prefix = "artifact:sha256:"
            if not artifact_uid_value.startswith(artifact_prefix):
                raise ContractError(
                    f"artifact={atype} invalid artifact_uid={artifact_uid_value!r}"
                )
            artifact_digest = artifact_uid_value[len(artifact_prefix) :]
            if len(artifact_digest) != 64 or any(
                ch not in "0123456789abcdef" for ch in artifact_digest.lower()
            ):
                raise ContractError(
                    f"artifact={atype} invalid artifact_uid={artifact_uid_value!r}"
                )
            for key in spec.protected_keys:
                owner = seen_keys.get(key)
                if owner is not None and owner != atype:
                    raise ProtectedKeyCollisionError(
                        f"protected key={key} owned by={atype} but supplied by={owner}"
                    )

    def as_dict(self) -> dict[str, Any]:
        return {
            "artifacts": [
                {
                    "artifact_type": s.artifact_type,
                    "schema_version": s.schema_version,
                    "visibility": s.visibility.value,
                    "producer_protocol": s.producer_protocol,
                    "required_keys": sorted(s.required_keys),
                    "optional_keys": sorted(s.optional_keys),
                    "protected_keys": sorted(s.protected_keys),
                    "identity_bindings": [list(x) for x in s.identity_bindings],
                }
                for s in sorted(self._specs.values(), key=lambda x: x.artifact_type)
            ]
        }


def candidate_registry() -> ArtifactRegistry:
    """Return the generic candidate registry used by fixtures and smoke tests.

    Domain-specific torsion/protein payloads are intentionally not registered.
    """
    r = ArtifactRegistry()
    r.register(
        ArtifactSpec(
            artifact_type="identity_graph",
            schema_version="identity-graph-v1",
            visibility=ArtifactVisibility.INPUT,
            producer_protocol="data-v2-candidate-identity-graph-v1",
            required_keys=frozenset(
                {
                    "lig_atom_atomic_num",
                    "lig_atom_formal_charge",
                    "lig_bond_edge_index",
                    "lig_bond_order",
                }
            ),
            optional_keys=frozenset({"identity_graph_status"}),
            protected_keys=frozenset(
                {
                    "lig_atom_atomic_num",
                    "lig_atom_formal_charge",
                    "lig_bond_edge_index",
                    "lig_bond_order",
                }
            ),
        )
    )
    r.register(
        ArtifactSpec(
            artifact_type="source_metadata",
            schema_version="source-metadata-v1",
            visibility=ArtifactVisibility.INPUT,
            producer_protocol="data-v2-candidate-source-metadata-v1",
            required_keys=frozenset({"sample_uid", "source_snapshot_uid"}),
            optional_keys=frozenset({"dataset", "release"}),
            protected_keys=frozenset({"sample_uid", "source_snapshot_uid"}),
            identity_bindings=(
                ("sample_uid", "sample_uid"),
                ("source_snapshot_uid", "source_snapshot_uid"),
            ),
        )
    )
    r.register(
        ArtifactSpec(
            artifact_type="geometry_target_fixture",
            schema_version="geometry-target-fixture-v1",
            visibility=ArtifactVisibility.TARGET,
            producer_protocol="data-v2-candidate-fixture-target-v1",
            required_keys=frozenset({"lig_atom_pos_target"}),
            optional_keys=frozenset({"target_status"}),
            protected_keys=frozenset({"lig_atom_pos_target"}),
        )
    )
    r.set_required_artifact_types(
        "input_only",
        {"identity_graph", "source_metadata"},
    )
    r.set_required_artifact_types(
        "training",
        {"identity_graph", "source_metadata", "geometry_target_fixture"},
    )
    return r

