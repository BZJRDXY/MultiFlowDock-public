from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from rdkit import rdBase

from multiflowdock.data.cache_dataset import list_complex_ids
from multiflowdock.models.static_apo_ligand_prior_trunk import (
    StaticApoLigandPriorTrunk,
)
from multiflowdock.train.checkpoint_components import (
    COMPONENT_CHECKPOINT_CONTRACT,
    STATIC_TRUNK_COMPONENT,
    sha256_file,
    state_dict_schema_uid,
)

from .aidocking import (
    read_admitted_ligand_pair,
    validate_aidocking_atom_mapping_provenance,
    verify_aidocking_v2_root,
)
from .path_policy import require_audit_output_path


PT_V1_INVENTORY_CONTRACT = "coflowdock-pt-v1-to-v2-field-inventory-v1"
PT_V1_INVENTORY_SCOPE = "READ_ONLY_PT_V1_SCHEMA_AND_FROZEN_TRUNK_CONTRACT"
TRAINING_COMPONENT_CHECKPOINT_FORMAT = "coflowdock_training_component_v1"
TRAINING_COMPONENT_CHECKPOINT_CONTRACT = "coflowdock-training-component-v1"
_ACCEPTED_STATIC_COMPONENT_FORMAT_CONTRACTS = {
    ("coflowdock_component_weights_v1", COMPONENT_CHECKPOINT_CONTRACT),
    (TRAINING_COMPONENT_CHECKPOINT_FORMAT, TRAINING_COMPONENT_CHECKPOINT_CONTRACT),
}

_FROZEN_TRUNK_CHEMISTRY_FIELDS = (
    "sidecar_lig_partial_charge",
    "sidecar_lig_is_hbond_donor",
    "sidecar_lig_is_hbond_acceptor",
    "sidecar_lig_is_aromatic",
    "sidecar_lig_is_hydrophobe",
)

_KNOWN_STATIC_FORWARD_FIELDS = (
    "lig_atom_feat",
    "lig_atom_pos_seed",
    "lig_bond_edge_index",
    "lig_bond_edge_attr",
    "atom_batch",
    "n_atom",
    "prot_res_feat",
    "prot_res_pos",
    "res_batch",
    "prot_res_edge_index",
    "sidecar_esm_res_emb",
    "rotatable_bonds",
    "torsion_group_tid",
    "torsion_group_index",
    *_FROZEN_TRUNK_CHEMISTRY_FIELDS,
)


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _write_json(path: Path, payload: Any) -> None:
    _atomic_write(
        path,
        (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
            "utf-8"
        ),
    )


def _canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    _atomic_write(
        path,
        b"".join(_canonical_json_bytes(dict(row)) + b"\n" for row in rows),
    )


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"JSON_OBJECT_REQUIRED:{path}")
    return payload


def _load_torch(path: Path) -> Any:
    # These are trusted project-generated cache/checkpoint artifacts.  The
    # explicit flag documents that this is not a weights-only external read.
    return torch.load(path, map_location="cpu", weights_only=False)


def _as_mapping(value: Any) -> Mapping[str, Any] | None:
    if isinstance(value, Mapping):
        return value
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        converted = to_dict()
        if isinstance(converted, Mapping):
            return converted
    return None


def _flatten_fields(value: Any, *, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    mapping = _as_mapping(value)
    if mapping is not None:
        for raw_key in sorted(mapping, key=lambda item: str(item)):
            key = str(raw_key)
            child_prefix = f"{prefix}.{key}" if prefix else key
            out.update(_flatten_fields(mapping[raw_key], prefix=child_prefix))
        return out
    if isinstance(value, (list, tuple)) and value and all(
        torch.is_tensor(item) for item in value
    ):
        for index, item in enumerate(value):
            out[f"{prefix}[{index}]"] = item
        return out
    out[prefix or "<root>"] = value
    return out


def _tensor_stats(value: torch.Tensor) -> dict[str, Any]:
    tensor = value.detach().cpu()
    row: dict[str, Any] = {
        "kind": "tensor",
        "dtype": str(tensor.dtype),
        "shape": [int(x) for x in tensor.shape],
        "numel": int(tensor.numel()),
    }
    if tensor.numel() == 0:
        row.update({"finite": True, "all_zero": True, "min": None, "max": None})
        return row
    if tensor.is_floating_point() or tensor.is_complex():
        finite = bool(torch.isfinite(tensor).all().item())
        row["finite"] = finite
        if finite and not tensor.is_complex():
            row["min"] = float(tensor.min().item())
            row["max"] = float(tensor.max().item())
            row["all_zero"] = bool(torch.count_nonzero(tensor).item() == 0)
        else:
            row.update({"min": None, "max": None, "all_zero": False})
    elif tensor.dtype == torch.bool:
        row.update(
            {
                "finite": True,
                "min": int(tensor.min().item()),
                "max": int(tensor.max().item()),
                "all_zero": not bool(tensor.any().item()),
            }
        )
    else:
        row.update(
            {
                "finite": True,
                "min": int(tensor.min().item()),
                "max": int(tensor.max().item()),
                "all_zero": bool(torch.count_nonzero(tensor).item() == 0),
            }
        )
    return row


def _ndarray_stats(value: np.ndarray) -> dict[str, Any]:
    array = np.asarray(value)
    row: dict[str, Any] = {
        "kind": "ndarray",
        "dtype": str(array.dtype),
        "shape": [int(x) for x in array.shape],
        "numel": int(array.size),
    }
    if array.size == 0:
        row.update({"finite": True, "all_zero": True, "min": None, "max": None})
        return row
    if np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.bool_):
        finite = bool(np.isfinite(array).all())
        row["finite"] = finite
        if finite and not np.issubdtype(array.dtype, np.complexfloating):
            row["min"] = array.min().item()
            row["max"] = array.max().item()
            row["all_zero"] = bool(np.count_nonzero(array) == 0)
        else:
            row.update({"min": None, "max": None, "all_zero": False})
    else:
        # Preserve shape/dtype evidence for string/object arrays without
        # pretending they have numerical finite/zero semantics.
        row.update({"finite": None, "all_zero": None, "min": None, "max": None})
    return row


def _value_stats(value: Any) -> dict[str, Any]:
    if torch.is_tensor(value):
        return _tensor_stats(value)
    if isinstance(value, np.ndarray):
        return _ndarray_stats(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        finite = not isinstance(value, float) or math.isfinite(value)
        return {
            "kind": type(value).__name__,
            "value": value,
            "finite": bool(finite),
        }
    return {"kind": type(value).__name__, "repr": repr(value)[:256]}


def _leaf_name(field: str) -> str:
    return field.rsplit(".", 1)[-1]


def classify_v1_field(*, artifact_name: str, field: str) -> str:
    """Conservative V1 -> V2 disposition; unknowns stay unresolved."""

    name = _leaf_name(field)
    artifact = artifact_name.lower()
    lowered = field.lower()
    if name in _FROZEN_TRUNK_CHEMISTRY_FIELDS or name.removeprefix("sidecar_") in {
        item.removeprefix("sidecar_") for item in _FROZEN_TRUNK_CHEMISTRY_FIELDS
    }:
        return "REBUILD_INPUT"
    if "esm" in lowered and ("res" in lowered or "protein" in artifact):
        return "REUSE_OR_REBIND_INPUT"
    if "interaction" in artifact or "nci" in lowered or "affinity" in lowered:
        return "DROP_FROM_SUPERVISED_FM_CORE"
    if any(
        token in lowered
        for token in (
            "moving_res_mask",
            "chi_gate_mask",
            "selected_flex",
            "local_chi",
            "closure_index",
            "train_chi",
            "ligand_distance_mask",
        )
    ):
        return "DROP_FROM_CORE"
    if "endpoint" in artifact or name.startswith("target_"):
        return "REBUILD_TARGET_ONLY"
    if any(token in lowered for token in ("chi_quad", "chi_axis", "chi_group")):
        return "REBUILD_INPUT"
    if any(token in lowered for token in ("uid", "provenance", "sample_id", "complex_id")):
        return "REUSE_PROVENANCE"
    if name in _KNOWN_STATIC_FORWARD_FIELDS:
        return "REUSE_OR_REBUILD_INPUT"
    return "UNRESOLVED_NEEDS_REVIEW"


def _infer_domain_counts(flat_graph: Mapping[str, Any]) -> dict[str, int]:
    candidates: dict[str, list[int]] = defaultdict(list)
    leaf_to_domain = {
        "lig_atom_feat": "ligand_atom",
        "lig_atom_pos": "ligand_atom",
        "lig_atom_pos_seed": "ligand_atom",
        "prot_res_feat": "protein_residue",
        "prot_res_pos": "protein_residue",
        "prot_atom_feat": "protein_atom",
        "prot_atom_pos": "protein_atom",
        "sidecar_esm_res_emb": "protein_residue",
    }
    for field, value in flat_graph.items():
        if not (torch.is_tensor(value) or isinstance(value, np.ndarray)):
            continue
        if value.ndim == 0:
            continue
        domain = leaf_to_domain.get(_leaf_name(field))
        if domain is not None:
            candidates[domain].append(int(value.shape[0]))
    counts: dict[str, int] = {}
    for domain, values in candidates.items():
        unique = sorted(set(values))
        if len(unique) != 1:
            raise ValueError(
                f"GRAPH_MODEL_DOMAIN_COUNT_CONFLICT:{domain}:values={unique}"
            )
        counts[domain] = int(unique[0])
    return counts


def _expected_leading_domain(field: str) -> str | None:
    name = _leaf_name(field)
    lowered = name.lower()
    # Edge tensors live in edge index space (E or [2,E]), and CSR pointers
    # live in N+1 space.  Neither may be validated as residue-node-leading.
    if lowered.startswith("prot_res_edge_") or lowered == "prot_res_atom_ptr":
        return None
    ligand_chemistry_names = {
        item.removeprefix("sidecar_") for item in _FROZEN_TRUNK_CHEMISTRY_FIELDS
    }
    if (
        name in _FROZEN_TRUNK_CHEMISTRY_FIELDS
        or name in ligand_chemistry_names
        or lowered.startswith("lig_atom_")
    ):
        return "ligand_atom"
    if lowered.startswith("prot_res_") or lowered == "sidecar_esm_res_emb":
        return "protein_residue"
    if lowered.startswith("prot_atom_"):
        return "protein_atom"
    return None


def _risk_rows(
    *,
    sample_id: str,
    artifact_name: str,
    field: str,
    stats: Mapping[str, Any],
    domain_counts: Mapping[str, int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    base = {"raw_sample_id": sample_id, "artifact": artifact_name, "field": field}
    if stats.get("finite") is False:
        rows.append({**base, "severity": "HARD_FAIL", "reason": "NONFINITE_VALUE"})
    domain = _expected_leading_domain(field)
    shape = stats.get("shape")
    if (
        _leaf_name(field).lower() == "prot_res_atom_ptr"
        and isinstance(shape, list)
        and shape
        and "protein_residue" in domain_counts
    ):
        expected_ptr = int(domain_counts["protein_residue"]) + 1
        if int(shape[0]) != expected_ptr:
            rows.append(
                {
                    **base,
                    "severity": "HARD_FAIL",
                    "reason": "KNOWN_INDEX_SPACE_POINTER_LENGTH_MISMATCH",
                    "domain": "protein_residue_ptr",
                    "actual": int(shape[0]),
                    "expected": expected_ptr,
                }
            )
    if domain and isinstance(shape, list) and shape and domain in domain_counts:
        if int(shape[0]) != int(domain_counts[domain]):
            rows.append(
                {
                    **base,
                    "severity": "HARD_FAIL",
                    "reason": "KNOWN_INDEX_SPACE_LEADING_DIMENSION_MISMATCH",
                    "domain": domain,
                    "actual": int(shape[0]),
                    "expected": int(domain_counts[domain]),
                }
            )
    lowered = field.lower()
    if stats.get("kind") == "tensor" and stats.get("all_zero") and any(
        token in lowered for token in ("target", "delta", "holo", "endpoint")
    ):
        rows.append(
            {
                **base,
                "severity": "REPORT_ONLY",
                "reason": "ALL_ZERO_TARGET_LIKE_TENSOR_REQUIRES_PROVENANCE_CHECK",
            }
        )
    return rows


def _sample_artifacts(sample_dir: Path) -> list[Path]:
    graph = sample_dir / "graph.pt"
    if not graph.is_file():
        raise FileNotFoundError(f"PT_V1_GRAPH_MISSING:{graph}")
    metadata = [
        path for path in (sample_dir / "meta.json", sample_dir / "qc.json") if path.is_file()
    ]
    return [
        graph,
        *sorted(path for path in sample_dir.glob("*.pt") if path != graph),
        *metadata,
    ]


def _load_artifact(path: Path) -> Any:
    if path.suffix.lower() == ".json":
        return _read_json(path)
    return _load_torch(path)


def audit_v1_sample(cache_root: Path, sample_id: str) -> dict[str, Any]:
    sample_dir = (cache_root / sample_id).resolve()
    if sample_dir.parent != cache_root.resolve():
        raise ValueError(f"PT_V1_SAMPLE_PATH_ESCAPE:{sample_id}")
    if not sample_dir.is_dir():
        raise FileNotFoundError(f"PT_V1_SAMPLE_MISSING:{sample_dir}")

    field_rows: list[dict[str, Any]] = []
    risk_rows: list[dict[str, Any]] = []
    flattened_by_artifact: dict[str, dict[str, Any]] = {}
    artifact_hash_before: dict[str, str] = {}
    for artifact in _sample_artifacts(sample_dir):
        artifact_hash_before[artifact.name] = sha256_file(artifact)
        flat = _flatten_fields(_load_artifact(artifact))
        flattened_by_artifact[artifact.name] = flat

    graph_flat = flattened_by_artifact["graph.pt"]
    domain_counts = _infer_domain_counts(graph_flat)
    occurrences: dict[str, list[str]] = defaultdict(list)
    for artifact_name, flat in flattened_by_artifact.items():
        for field, value in flat.items():
            stats = _value_stats(value)
            disposition = classify_v1_field(artifact_name=artifact_name, field=field)
            row = {
                "raw_sample_id": sample_id,
                "cache_root": str(cache_root),
                "artifact": artifact_name,
                "field": field,
                "leaf_field": _leaf_name(field),
                "v2_disposition": disposition,
                **stats,
            }
            field_rows.append(row)
            occurrences[_leaf_name(field)].append(artifact_name)
            risk_rows.extend(
                _risk_rows(
                    sample_id=sample_id,
                    artifact_name=artifact_name,
                    field=field,
                    stats=stats,
                    domain_counts=domain_counts,
                )
            )

    collisions = [
        {
            "raw_sample_id": sample_id,
            "field": field,
            "artifacts": sorted(set(artifacts)),
            "reason": "LEGACY_FIRST_WINS_SIDECAR_COLLISION_RISK",
            "severity": "REPORT_ONLY",
        }
        for field, artifacts in sorted(occurrences.items())
        if len(set(artifacts)) > 1
    ]
    risk_rows.extend(collisions)

    for artifact in _sample_artifacts(sample_dir):
        after = sha256_file(artifact)
        if after != artifact_hash_before[artifact.name]:
            raise RuntimeError(f"PT_V1_ARTIFACT_CHANGED_DURING_AUDIT:{artifact}")

    return {
        "sample": {
            "raw_sample_id": sample_id,
            "cache_root": str(cache_root),
            "sample_dir": str(sample_dir),
            "artifact_count": len(flattened_by_artifact),
            "field_count": len(field_rows),
            "risk_count": len(risk_rows),
            "domain_counts": domain_counts,
            "artifact_sha256": artifact_hash_before,
        },
        "fields": field_rows,
        "risks": risk_rows,
    }


def _normalize_model_state(payload: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    raw = payload.get("model")
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("FROZEN_TRUNK_CHECKPOINT_MODEL_STATE_MISSING")
    model: dict[str, torch.Tensor] = {}
    for raw_key, value in raw.items():
        if not torch.is_tensor(value):
            raise TypeError(f"FROZEN_TRUNK_NON_TENSOR_MODEL_VALUE:{raw_key}")
        key = str(raw_key)
        if key.startswith("module."):
            key = key[len("module.") :]
        if not key.startswith("static_trunk."):
            raise ValueError(f"FROZEN_TRUNK_COMPONENT_CONTAINS_FOREIGN_KEY:{key}")
        if key in model:
            raise ValueError(f"FROZEN_TRUNK_DUPLICATE_NORMALIZED_KEY:{key}")
        model[key] = value.detach().cpu()
    return model


def _seed_contract(
    checkpoint_payload: Mapping[str, Any], run_args: Mapping[str, Any] | None
) -> dict[str, Any]:
    cfg = checkpoint_payload.get("cfg")
    cfg = cfg if isinstance(cfg, Mapping) else {}
    args = run_args or {}
    source = str(cfg.get("static_ligand_seed_source", "")).strip()
    sidecar = str(cfg.get("static_ligand_seed_sidecar_name", "")).strip()
    authority = "checkpoint_cfg"
    if not source:
        source = str(args.get("static_ligand_seed_source", "")).strip()
        sidecar = str(args.get("static_ligand_seed_sidecar_name", sidecar)).strip()
        authority = "run_args"
    if not source:
        return {
            "status": "UNRESOLVED",
            "source": "",
            "sidecar_name": sidecar,
            "authority": "none",
            "reason": "STATIC_LIGAND_SEED_SOURCE_NOT_RECORDED",
        }
    return {
        "status": "RESOLVED",
        "source": source,
        "sidecar_name": sidecar,
        "authority": authority,
    }


def inspect_frozen_trunk_checkpoint(
    checkpoint: str | Path, *, run_args_path: str | Path | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    path = Path(checkpoint).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = _load_torch(path)
    if not isinstance(payload, Mapping):
        raise TypeError("FROZEN_TRUNK_CHECKPOINT_MAPPING_REQUIRED")
    if payload.get("component") != STATIC_TRUNK_COMPONENT:
        raise ValueError(f"FROZEN_TRUNK_WRONG_COMPONENT:{payload.get('component')}")
    format_contract = (
        str(payload.get("checkpoint_format", "")),
        str(payload.get("component_contract", "")),
    )
    if format_contract not in _ACCEPTED_STATIC_COMPONENT_FORMAT_CONTRACTS:
        raise ValueError(
            "FROZEN_TRUNK_COMPONENT_CONTRACT_MISMATCH:"
            f"actual={format_contract}:"
            f"accepted={sorted(_ACCEPTED_STATIC_COMPONENT_FORMAT_CONTRACTS)}"
        )
    if str(payload.get("checkpoint_scope", "")) not in {"trunk-only", "legacy-split"}:
        raise ValueError(
            "FROZEN_TRUNK_CHECKPOINT_SCOPE_MISMATCH:"
            f"actual={payload.get('checkpoint_scope')!r}"
        )
    model = _normalize_model_state(payload)
    run_args = None
    resolved_run_args = None
    if run_args_path is not None:
        resolved_run_args = Path(run_args_path).expanduser().resolve()
        run_args = _read_json(resolved_run_args)

    cfg = payload.get("cfg") if isinstance(payload.get("cfg"), Mapping) else {}
    source = payload.get("source_checkpoint")
    metadata = {
        "contract": PT_V1_INVENTORY_CONTRACT,
        "checkpoint_path": str(path),
        "checkpoint_sha256": sha256_file(path),
        "checkpoint_format": payload.get("checkpoint_format"),
        "component_contract": payload.get("component_contract"),
        "component": payload.get("component"),
        "checkpoint_scope": payload.get("checkpoint_scope"),
        "recognized_format_contract": True,
        "weights_only": payload.get("weights_only"),
        "model_tensor_count": len(model),
        "model_numel": int(sum(int(value.numel()) for value in model.values())),
        "model_schema_uid": state_dict_schema_uid(model),
        "recorded_model_schema_uid": payload.get("model_schema_uid"),
        "source_checkpoint": dict(source) if isinstance(source, Mapping) else {},
        "run_args_path": str(resolved_run_args) if resolved_run_args else "",
        "architecture": cfg.get("static_architecture_id"),
        "objective": cfg.get("static_training_objective_id"),
        "workspace8_head_variant": cfg.get("static_workspace8_head_variant"),
        "selector_protocol": cfg.get("static_workspace8_selector_protocol"),
        "tau_low_logit": cfg.get("static_workspace8_tau_low_logit"),
        "max_refined_edges": cfg.get("static_trunk_max_refined_edges"),
    }
    recorded = metadata["recorded_model_schema_uid"]
    if recorded not in (None, "") and str(recorded) != metadata["model_schema_uid"]:
        raise ValueError("FROZEN_TRUNK_MODEL_SCHEMA_UID_MISMATCH")

    signature = inspect.signature(StaticApoLigandPriorTrunk.forward)
    parameters = []
    for name, parameter in signature.parameters.items():
        if name == "self":
            continue
        parameters.append(
            {
                "name": name,
                "required": parameter.default is inspect.Parameter.empty,
                "default": (
                    None
                    if parameter.default is inspect.Parameter.empty
                    else repr(parameter.default)
                ),
            }
        )
    contract = {
        "contract": PT_V1_INVENTORY_CONTRACT,
        "static_forward_class": (
            "multiflowdock.models.static_apo_ligand_prior_trunk."
            "StaticApoLigandPriorTrunk"
        ),
        "forward_parameters": parameters,
        "data_fields_used_by_frozen_static_forward": list(_KNOWN_STATIC_FORWARD_FIELDS),
        "ligand_static_chemistry_fields": list(_FROZEN_TRUNK_CHEMISTRY_FIELDS),
        "seed_contract": _seed_contract(payload, run_args),
        "forbidden_static_forward_information": [
            "holo_coordinates",
            "true_pocket_labels",
            "current_x_t",
            "time_t",
            "seed_position_or_orientation_relative_to_apo_protein",
        ],
        "note": (
            "The Python signature proves callable inputs. Actual checkpoint training "
            "semantics are separately bound by checkpoint metadata and run_args."
        ),
    }
    return metadata, contract


def _load_selection_manifest(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            text = line.strip()
            if not text:
                continue
            payload = json.loads(text)
            if not isinstance(payload, dict):
                raise TypeError(f"SAMPLE_MANIFEST_ROW_OBJECT_REQUIRED:{line_number}")
            sample_id = ""
            for key in ("raw_sample_id", "sample_id", "complex_id", "id"):
                if str(payload.get(key, "")).strip():
                    sample_id = str(payload[key]).strip()
                    break
            if not sample_id:
                raise ValueError(f"SAMPLE_MANIFEST_ID_MISSING:{line_number}")
            rows.append({**payload, "raw_sample_id": sample_id})
    if not rows:
        raise ValueError("SAMPLE_MANIFEST_EMPTY")
    return rows


def _dataset_family(value: Any) -> str:
    token = "".join(char.lower() for char in str(value) if char.isalnum())
    if "apobind" in token:
        return "apobind"
    if "apo2mol" in token:
        return "apo2mol"
    return token


def _select_samples(
    cache_roots: Sequence[Path],
    manifest: Path | None,
    limit: int,
    *,
    allowed_ids_by_cache: Sequence[set[str]] | None = None,
) -> list[dict[str, Any]]:
    inventories = [set(list_complex_ids(root)) for root in cache_roots]
    if allowed_ids_by_cache is not None:
        if len(allowed_ids_by_cache) != len(cache_roots):
            raise ValueError("PT_V1_ALLOWED_ID_ROOT_COUNT_MISMATCH")
        inventories = [
            values & set(allowed_ids_by_cache[index])
            for index, values in enumerate(inventories)
        ]
    if manifest is not None:
        requested = _load_selection_manifest(manifest)
        selected: list[dict[str, Any]] = []
        for row in requested:
            sample_id = str(row["raw_sample_id"])
            # ``root_index`` belongs to the AIDocking preflight root list.  It
            # is provenance, not a PT-V1 cache index.  Only the inventory's
            # explicit ``cache_root_index`` may bind a cache by position.
            explicit = row.get("cache_root_index")
            if explicit is not None:
                root_index = int(explicit)
                if root_index < 0 or root_index >= len(cache_roots):
                    raise ValueError(f"SAMPLE_MANIFEST_CACHE_ROOT_INDEX_RANGE:{sample_id}")
                if sample_id not in inventories[root_index]:
                    raise FileNotFoundError(
                        f"SAMPLE_MANIFEST_ID_NOT_IN_CACHE_ROOT:{sample_id}:{root_index}"
                    )
            else:
                matches = [i for i, values in enumerate(inventories) if sample_id in values]
                if len(matches) > 1 and str(row.get("dataset", "")).strip():
                    dataset_family = _dataset_family(row["dataset"])
                    narrowed = [
                        index
                        for index in matches
                        if dataset_family
                        in _dataset_family(cache_roots[index].name)
                    ]
                    if len(narrowed) == 1:
                        matches = narrowed
                if len(matches) != 1:
                    raise ValueError(
                        f"SAMPLE_MANIFEST_ID_CACHE_ROOT_AMBIGUOUS:{sample_id}:matches={matches}"
                    )
                root_index = matches[0]
            selected.append(
                {
                    **row,
                    "raw_sample_id": sample_id,
                    "cache_root_index": root_index,
                    "aidocking_root_index": row.get("root_index"),
                }
            )
        return selected

    if limit <= 0:
        raise ValueError("PT_V1_INVENTORY_REQUIRES_POSITIVE_LIMIT_WITHOUT_MANIFEST")

    cost_ordered: list[list[tuple[int, str]]] = []
    for root, values in zip(cache_roots, inventories):
        rows = []
        for sample_id in values:
            try:
                cost = int((root / sample_id / "graph.pt").stat().st_size)
            except OSError:
                cost = 0
            rows.append((cost, sample_id))
        cost_ordered.append(sorted(rows, key=lambda item: (item[0], item[1])))

    active = [index for index, rows in enumerate(cost_ordered) if rows]
    if not active:
        raise ValueError("PT_V1_AIDOCKING_INTERSECTION_EMPTY")
    quotas = [0] * len(cache_roots)
    for offset in range(limit):
        quotas[active[offset % len(active)]] += 1
    # Reallocate quota from an unexpectedly small root to roots with capacity.
    deficit = 0
    for index, rows in enumerate(cost_ordered):
        if quotas[index] > len(rows):
            deficit += quotas[index] - len(rows)
            quotas[index] = len(rows)
    while deficit > 0:
        progressed = False
        for index in active:
            if quotas[index] < len(cost_ordered[index]) and deficit > 0:
                quotas[index] += 1
                deficit -= 1
                progressed = True
        if not progressed:
            break

    chosen_by_root: list[list[tuple[int, str]]] = []
    for rows, quota in zip(cost_ordered, quotas):
        if quota <= 0:
            chosen_by_root.append([])
            continue
        if quota == 1:
            positions = [len(rows) // 2]
        else:
            positions = [
                round(position * (len(rows) - 1) / (quota - 1))
                for position in range(quota)
            ]
        chosen_by_root.append([rows[position] for position in positions])

    selected = []
    max_quota = max((len(rows) for rows in chosen_by_root), default=0)
    for position in range(max_quota):
        for root_index, rows in enumerate(chosen_by_root):
            if position >= len(rows):
                continue
            cost, sample_id = rows[position]
            selected.append(
                {
                    "raw_sample_id": sample_id,
                    "cache_root_index": root_index,
                    "dataset": _dataset_family(cache_roots[root_index].name),
                    "selection_strategy": (
                        "PT_V1_AIDOCKING_INTERSECTION_COST_STRATIFIED_V1"
                    ),
                    "graph_pt_bytes": int(cost),
                }
            )
    if len(selected) < limit:
        raise ValueError(f"PT_V1_INVENTORY_INSUFFICIENT_SAMPLES:{len(selected)}<{limit}")
    return selected[:limit]


def _aidocking_index(root: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    manifest = _read_json(root / "root_manifest.json")
    rows = manifest.get("samples")
    if not isinstance(rows, list):
        raise TypeError(f"AIDOCKING_ROOT_SAMPLE_INDEX_REQUIRED:{root}")
    index: dict[str, dict[str, Any]] = {}
    for raw in rows:
        row = dict(raw)
        sample_id = str(row.get("raw_sample_id", ""))
        if not sample_id or sample_id in index:
            raise ValueError(f"AIDOCKING_ROOT_DUPLICATE_OR_EMPTY_ID:{root}:{sample_id}")
        index[sample_id] = row
    return manifest, index


def _frozen_root_verification_records(path: Path) -> list[dict[str, Any]]:
    payload = _read_json(path)
    rows = payload.get("roots")
    if not isinstance(rows, list) or not rows:
        raise ValueError("FROZEN_AIDOCKING_ROOT_VERIFICATION_RECORDS_MISSING")
    return [dict(row) for row in rows]


def _bind_frozen_root_verification(
    *,
    root: Path,
    root_manifest: Mapping[str, Any],
    current_sha256: str,
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    root_build_uid = str(root_manifest.get("root_build_uid", ""))
    matches = [
        dict(record)
        for record in records
        if str(record.get("root_build_uid", "")) == root_build_uid
    ]
    if len(matches) != 1:
        raise ValueError(
            "FROZEN_AIDOCKING_ROOT_VERIFICATION_UID_MATCH_COUNT:"
            f"root={root}:uid={root_build_uid}:count={len(matches)}"
        )
    record = matches[0]
    before = str(record.get("root_manifest_sha256_before", ""))
    after = str(record.get("root_manifest_sha256_after", before))
    if not before or before != current_sha256 or after != current_sha256:
        raise ValueError(
            "FROZEN_AIDOCKING_ROOT_MANIFEST_HASH_MISMATCH:"
            f"root={root}:current={current_sha256}:before={before}:after={after}"
        )
    if record.get("root_manifest_unchanged") is False:
        raise ValueError("FROZEN_AIDOCKING_ROOT_EVIDENCE_RECORDED_MUTATION")
    if str(record.get("sample_manifest_sha256", "")) != str(
        root_manifest.get("sample_manifest_sha256", "")
    ):
        raise ValueError("FROZEN_AIDOCKING_SAMPLE_MANIFEST_HASH_MISMATCH")
    return {
        "mode": "FROZEN_V7_ROOT_VERIFICATION_EVIDENCE",
        "evidence_record": record,
    }


def _compare_aidocking_sample(root: Path, row: Mapping[str, Any], v1_ligand_n: int | None) -> dict[str, Any]:
    sample_id = str(row["raw_sample_id"])
    sample_dir = root / "samples" / str(row["sample_directory"])
    manifest = _read_json(sample_dir / "artifact_manifest.json")
    provenance = _read_json(sample_dir / "provenance.json")
    identity, identity_meta, target, target_meta = read_admitted_ligand_pair(
        sample_dir / "input" / "ligand_identity.sdf",
        sample_dir / "target" / "ligand_holo_target.sdf",
        bind_target_coordinates_to_identity=True,
    )
    mapping = validate_aidocking_atom_mapping_provenance(
        provenance,
        identity_atom_count=identity.GetNumAtoms(),
        target_atom_count=target.GetNumAtoms(),
    )
    aidocking_n = int(identity.GetNumAtoms())
    count_match = None if v1_ligand_n is None else int(v1_ligand_n) == aidocking_n
    raw_mapping = mapping.get("identity_raw", {})
    raw_source_n = int(raw_mapping.get("source_count", -1))
    raw_retained_n = int(raw_mapping.get("retained_source_count", -1))
    raw_dropped_n = int(raw_mapping.get("dropped_source_count", -1))
    raw_rebind_supported = bool(
        v1_ligand_n is not None
        and int(v1_ligand_n) == raw_source_n
        and raw_retained_n == aidocking_n
        and raw_dropped_n == raw_source_n - aidocking_n
        and raw_dropped_n > 0
    )
    if count_match is True:
        status = "PASS"
        blocker_reason = ""
    elif raw_rebind_supported:
        status = "REBIND_REQUIRED"
        blocker_reason = "V1_RAW_ORDER_TO_AIDOCKING_ARTIFACT_ORDER_REBIND_REQUIRED"
    elif v1_ligand_n is None:
        status = "BLOCKED"
        blocker_reason = "V1_MODEL_LIGAND_ATOM_COUNT_UNRESOLVED"
    else:
        status = "BLOCKED"
        blocker_reason = "V1_AIDOCKING_LIGAND_ATOM_COUNT_UNEXPLAINED"
    return {
        "status": status,
        "raw_sample_id": sample_id,
        "aidocking_root": str(root),
        "sample_uid": manifest.get("sample_uid"),
        "ligand_identity_uid": identity_meta.graph_identity.identity_uid,
        "ligand_atom_order_uid": identity_meta.artifact_atom_order_uid,
        "target_atom_order_uid": target_meta.artifact_atom_order_uid,
        "aidocking_identity_atom_count": aidocking_n,
        "v1_ligand_atom_count": v1_ligand_n,
        "v1_vs_aidocking_atom_count_match": count_match,
        "v1_raw_to_aidocking_artifact_rebind_supported": raw_rebind_supported,
        "blocker_reason": blocker_reason,
        "aidocking_mapping_validation": mapping,
        "pt_canonical_mapping_status": "NOT_BUILT_IN_PREFLIGHT",
    }


def audit_pt_v1_to_v2_field_inventory(
    *,
    cache_roots: Sequence[str | Path],
    aidocking_roots: Sequence[str | Path],
    checkpoint: str | Path,
    output_dir: str | Path,
    sample_manifest: str | Path | None = None,
    sample_limit: int = 64,
    run_args_path: str | Path | None = None,
    verify_aidocking_roots: bool = True,
    aidocking_verification_evidence: str | Path | None = None,
    allowed_output_root: str | Path | None = None,
) -> dict[str, Any]:
    """Inventory trusted V1 PT artifacts without normalizing or rewriting them."""

    output_kwargs: dict[str, Any] = {}
    if allowed_output_root is not None:
        output_kwargs["allowed_root"] = allowed_output_root
    out = require_audit_output_path(output_dir, **output_kwargs)
    caches = [Path(root).expanduser().resolve() for root in cache_roots]
    aidocking = [Path(root).expanduser().resolve() for root in aidocking_roots]
    if not caches:
        raise ValueError("PT_V1_INVENTORY_REQUIRES_CACHE_ROOT")
    for root in [*caches, *aidocking]:
        if not root.is_dir():
            raise NotADirectoryError(root)
        if root == out or out.is_relative_to(root):
            raise ValueError(f"PT_V1_INVENTORY_OUTPUT_OVERLAPS_INPUT:{root}")

    checkpoint_metadata, trunk_contract = inspect_frozen_trunk_checkpoint(
        checkpoint, run_args_path=run_args_path
    )
    _write_json(out / "frozen_trunk_checkpoint_metadata.json", checkpoint_metadata)
    _write_json(out / "frozen_trunk_input_contract.json", trunk_contract)

    root_records = []
    aidocking_indices = []
    frozen_verification_path = (
        Path(aidocking_verification_evidence).expanduser().resolve()
        if aidocking_verification_evidence is not None
        else None
    )
    frozen_verification_records = None
    if frozen_verification_path is not None:
        if not frozen_verification_path.is_file():
            raise FileNotFoundError(frozen_verification_path)
        frozen_verification_records = _frozen_root_verification_records(
            frozen_verification_path
        )
    for root in aidocking:
        manifest_before = sha256_file(root / "root_manifest.json")
        manifest, index = _aidocking_index(root)
        if frozen_verification_records is not None:
            verification = _bind_frozen_root_verification(
                root=root,
                root_manifest=manifest,
                current_sha256=manifest_before,
                records=frozen_verification_records,
            )
        elif verify_aidocking_roots:
            # Strict verification remains the unique authority.  Block only
            # RDKit's repeated diagnostic stream; verifier exceptions and all
            # semantic/hash checks remain fully active.
            with rdBase.BlockLogs():
                verification = verify_aidocking_v2_root(root)
        else:
            verification = {"mode": "SKIPPED_DIAGNOSTIC_ONLY"}
        aidocking_indices.append(index)
        root_records.append(
            {
                "root": str(root),
                "root_manifest_sha256_before": manifest_before,
                "root_build_uid": manifest.get("root_build_uid"),
                "dataset": manifest.get("dataset"),
                "release": manifest.get("release"),
                "sample_manifest_sha256": manifest.get("sample_manifest_sha256"),
                "verification": verification,
                "verification_evidence_path": (
                    str(frozen_verification_path) if frozen_verification_path else ""
                ),
            }
        )

    manifest_path = (
        Path(sample_manifest).expanduser().resolve() if sample_manifest is not None else None
    )
    if manifest_path is not None and not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    allowed_ids_by_cache = None
    if aidocking_indices:
        allowed_ids_by_cache = []
        for cache in caches:
            family = _dataset_family(cache.name)
            matching_indices = [
                index
                for index, record in enumerate(root_records)
                if _dataset_family(record.get("dataset", "")) == family
            ]
            if len(matching_indices) != 1:
                raise ValueError(
                    "PT_V1_CACHE_TO_AIDOCKING_DATASET_MATCH_COUNT:"
                    f"cache={cache}:family={family}:matches={matching_indices}"
                )
            allowed_ids_by_cache.append(set(aidocking_indices[matching_indices[0]]))
    selection = _select_samples(
        caches,
        manifest_path,
        int(sample_limit),
        allowed_ids_by_cache=allowed_ids_by_cache,
    )
    _write_jsonl(out / "sample_manifest.jsonl", selection)
    _write_json(
        out / "run_config.json",
        {
            "contract": PT_V1_INVENTORY_CONTRACT,
            "scope": PT_V1_INVENTORY_SCOPE,
            "cache_roots": [str(path) for path in caches],
            "aidocking_roots": [str(path) for path in aidocking],
            "checkpoint": str(Path(checkpoint).expanduser().resolve()),
            "run_args_path": (
                str(Path(run_args_path).expanduser().resolve())
                if run_args_path is not None
                else ""
            ),
            "sample_manifest": str(manifest_path) if manifest_path else "",
            "sample_manifest_sha256": (
                sha256_file(manifest_path) if manifest_path is not None else ""
            ),
            "sample_limit_without_manifest": int(sample_limit),
            "automatic_selection_strategy": (
                "PT_V1_AIDOCKING_INTERSECTION_COST_STRATIFIED_V1"
                if manifest_path is None
                else "EXPLICIT_SAMPLE_MANIFEST"
            ),
            "aidocking_verification_evidence": (
                str(frozen_verification_path) if frozen_verification_path else ""
            ),
            "verify_aidocking_roots": bool(verify_aidocking_roots),
            "read_only": True,
            "normalization_or_repair_performed": False,
        },
    )

    samples = []
    fields = []
    risks = []
    mapping_rows = []
    failures = []
    for selection_index, selected in enumerate(selection):
        sample_id = str(selected["raw_sample_id"])
        root_index = int(selected["cache_root_index"])
        try:
            result = audit_v1_sample(caches[root_index], sample_id)
            sample = {"selection_index": selection_index, **result["sample"]}
            samples.append(sample)
            fields.extend(result["fields"])
            risks.extend(result["risks"])
            v1_ligand_n = sample["domain_counts"].get("ligand_atom")
            matches = [i for i, index in enumerate(aidocking_indices) if sample_id in index]
            if len(matches) > 1 and str(selected.get("dataset", "")).strip():
                selected_family = _dataset_family(selected["dataset"])
                narrowed = [
                    index
                    for index in matches
                    if _dataset_family(root_records[index].get("dataset", ""))
                    == selected_family
                ]
                if len(narrowed) == 1:
                    matches = narrowed
            if len(matches) == 1:
                aidocking_index = matches[0]
                mapping_rows.append(
                    _compare_aidocking_sample(
                        aidocking[aidocking_index],
                        aidocking_indices[aidocking_index][sample_id],
                        v1_ligand_n,
                    )
                )
            elif aidocking:
                mapping_rows.append(
                    {
                        "raw_sample_id": sample_id,
                        "status": "UNRESOLVED",
                        "reason": f"AIDOCKING_ID_MATCH_COUNT:{len(matches)}",
                    }
                )
        except Exception as exc:
            failures.append(
                {
                    "selection_index": selection_index,
                    "raw_sample_id": sample_id,
                    "cache_root_index": root_index,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )

    for record, root in zip(root_records, aidocking):
        after = sha256_file(root / "root_manifest.json")
        record["root_manifest_sha256_after"] = after
        record["root_manifest_unchanged"] = after == record["root_manifest_sha256_before"]
        if not record["root_manifest_unchanged"]:
            raise RuntimeError(f"AIDOCKING_ROOT_CHANGED_DURING_PT_V1_INVENTORY:{root}")

    field_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in fields:
        field_groups[(str(row["artifact"]), str(row["field"]))].append(row)
    field_summary = []
    for (artifact, field), rows in sorted(field_groups.items()):
        shapes = Counter(json.dumps(row.get("shape"), separators=(",", ":")) for row in rows)
        dtypes = Counter(str(row.get("dtype")) for row in rows)
        field_summary.append(
            {
                "artifact": artifact,
                "field": field,
                "present_sample_count": len(rows),
                "shapes": dict(sorted(shapes.items())),
                "dtypes": dict(sorted(dtypes.items())),
                "nonfinite_sample_count": sum(row.get("finite") is False for row in rows),
                "all_zero_sample_count": sum(row.get("all_zero") is True for row in rows),
                "v2_dispositions": sorted(set(str(row["v2_disposition"]) for row in rows)),
            }
        )

    disposition_counts = Counter(str(row["v2_disposition"]) for row in fields)
    risk_counts = Counter(str(row["reason"]) for row in risks)
    mapping_rebind_required = [
        row for row in mapping_rows if row.get("status") == "REBIND_REQUIRED"
    ]
    mapping_hard_blockers = [
        row
        for row in mapping_rows
        if row.get("status") not in {"PASS", "REBIND_REQUIRED"}
    ]
    mapping_blockers = [*mapping_rebind_required, *mapping_hard_blockers]
    seed_resolved = trunk_contract["seed_contract"]["status"] == "RESOLVED"
    if failures:
        status = "BLOCKED_SAMPLE_AUDIT_FAILURES"
    elif not seed_resolved:
        status = "BLOCKED_FROZEN_TRUNK_SEED_CONTRACT_UNRESOLVED"
    elif mapping_hard_blockers:
        status = "BLOCKED_V1_AIDOCKING_MAPPING_COMPARISON"
    elif mapping_rebind_required:
        status = "BLOCKED_V1_AIDOCKING_RAW_TO_ARTIFACT_REBIND_REQUIRED"
    else:
        status = "PASS"
    summary = {
        "contract": PT_V1_INVENTORY_CONTRACT,
        "scope": PT_V1_INVENTORY_SCOPE,
        "status": status,
        "read_only": True,
        "normalization_or_repair_performed": False,
        "selected_sample_count": len(selection),
        "audited_sample_count": len(samples),
        "failed_sample_count": len(failures),
        "mapping_blocker_count": len(mapping_blockers),
        "mapping_rebind_required_count": len(mapping_rebind_required),
        "mapping_hard_blocker_count": len(mapping_hard_blockers),
        "mapping_status_counts": dict(
            sorted(Counter(str(row.get("status", "")) for row in mapping_rows).items())
        ),
        "field_row_count": len(fields),
        "risk_row_count": len(risks),
        "disposition_counts": dict(sorted(disposition_counts.items())),
        "risk_counts": dict(sorted(risk_counts.items())),
        "aidocking_root_records": root_records,
        "checkpoint_sha256": checkpoint_metadata["checkpoint_sha256"],
        "seed_contract_status": trunk_contract["seed_contract"]["status"],
        "next_gate": (
            "REVIEW_FIELD_DISPOSITIONS_AND_FAILURES_THEN_HARDEN_PT_V2_BUILDER;"
            "THIS_INVENTORY_DOES_NOT_AUTHORIZE_FULL_PT"
        ),
    }
    _write_jsonl(out / "sample_audit.jsonl", samples)
    _write_jsonl(out / "field_inventory.jsonl", fields)
    _write_json(out / "field_summary.json", {"fields": field_summary})
    _write_jsonl(out / "silent_fix_risk.jsonl", risks)
    _write_jsonl(
        out / "shape_mismatch.jsonl",
        [
            row
            for row in risks
            if row.get("reason") == "KNOWN_INDEX_SPACE_LEADING_DIMENSION_MISMATCH"
        ],
    )
    _write_jsonl(out / "mapping_comparison.jsonl", mapping_rows)
    _write_jsonl(out / "failures.jsonl", failures)
    _write_json(out / "root_verification.json", {"roots": root_records})
    _write_json(out / "summary.json", summary)

    evidence_hashes = {}
    for path in sorted(out.iterdir()):
        if path.is_file() and path.name != "evidence_hashes.json":
            evidence_hashes[path.name] = sha256_file(path)
    _write_json(out / "evidence_hashes.json", evidence_hashes)
    return summary


__all__ = [
    "PT_V1_INVENTORY_CONTRACT",
    "audit_pt_v1_to_v2_field_inventory",
    "audit_v1_sample",
    "classify_v1_field",
    "inspect_frozen_trunk_checkpoint",
]
