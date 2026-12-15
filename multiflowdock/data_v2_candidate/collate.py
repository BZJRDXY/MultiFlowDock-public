from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from .contracts import ArtifactRegistry, ArtifactVisibility
from .errors import ContractError
from .errors import ProtectedKeyCollisionError
from .loader import LoadedV2Sample, LoadMode


ArtifactCollator = Callable[
    [Sequence[Mapping[str, Any] | None]],
    Mapping[str, Any],
]


def collate_orchestrated(
    samples: Sequence[LoadedV2Sample],
    *,
    mode: LoadMode | str,
    registry: ArtifactRegistry,
    artifact_collators: Mapping[str, ArtifactCollator] | None = None,
) -> dict[str, Any]:
    """Orchestrate typed artifacts without inventing domain payloads.

    Destination is determined from the loader-validated artifact visibility,
    never inferred from payload key names or current target contents.
    """
    load_mode = LoadMode(mode)
    collators = dict(artifact_collators or {})
    output: dict[str, Any] = {
        "sample_uid": [s.sample_uid for s in samples],
        "source_snapshot_uid": [s.source_snapshot_uid for s in samples],
        "build_uid": [s.build_uid for s in samples],
        "inputs": {},
        "targets": {},
        "artifact_valid_mask": {},
        "integration_status": "GENERIC_COLLATE_ONLY_DOMAIN_FIELDS_UNRESOLVED",
    }
    for sample in samples:
        registry.validate_required_artifacts(
            load_mode.value,
            sample.artifact_payloads.keys(),
        )
    artifact_types = sorted({k for s in samples for k in s.artifact_payloads})
    for artifact_type in artifact_types:
        spec = registry.require(artifact_type)
        visibility_values = {
            s.artifact_visibilities[artifact_type]
            for s in samples
            if artifact_type in s.artifact_payloads
        }
        if len(visibility_values) != 1:
            raise ProtectedKeyCollisionError(
                f"artifact visibility mismatch type={artifact_type} values={sorted(visibility_values)}"
            )
        visibility = next(iter(visibility_values))
        if visibility != spec.visibility.value:
            raise ContractError(
                f"artifact visibility mismatch type={artifact_type} "
                f"actual={visibility} expected={spec.visibility.value}"
            )
        is_target = spec.visibility is ArtifactVisibility.TARGET
        if load_mode is LoadMode.INPUT_ONLY and is_target:
            continue
        payload_list = [
            s.artifact_payloads.get(artifact_type)
            for s in samples
        ]
        valid_mask = [payload is not None for payload in payload_list]
        output["artifact_valid_mask"][artifact_type] = valid_mask
        if artifact_type in collators:
            merged = dict(collators[artifact_type](payload_list))
        else:
            present = [p for p in payload_list if p is not None]
            keys = sorted({k for p in present for k in p})
            merged = {
                k: [p.get(k) if p is not None else None for p in payload_list]
                for k in keys
            }
        destination = output["targets"] if is_target else output["inputs"]
        for key, value in merged.items():
            if key in output["inputs"] or key in output["targets"]:
                raise ProtectedKeyCollisionError(f"collate duplicate key={key}")
            destination[key] = value
    return output

