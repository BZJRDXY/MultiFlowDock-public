from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import torch


COMPONENT_CHECKPOINT_CONTRACT = "coflowdock-model-component-v1"
STATIC_TRUNK_COMPONENT = "static_trunk"
DENOISER_COMPONENT = "denoiser"
COMPONENT_NAMES = (STATIC_TRUNK_COMPONENT, DENOISER_COMPONENT)
COMPONENT_DIRECTORY_NAMES = {
    STATIC_TRUNK_COMPONENT: "trunk",
    DENOISER_COMPONENT: "denoiser",
}
CHECKPOINT_SCOPES = {
    "legacy-split",
    "trunk-only",
    "denoiser-only",
    "joint",
}


def _validated_leaf_name(value: str, *, field: str) -> str:
    name = str(value).strip()
    if not name or name in {".", ".."} or Path(name).name != name:
        raise ValueError(f"INVALID_{field.upper()}:{name!r}")
    return name


def _validated_scope(value: str) -> str:
    scope = str(value).strip().lower()
    if scope not in CHECKPOINT_SCOPES:
        raise ValueError(
            f"INVALID_COMPONENT_CHECKPOINT_SCOPE:{scope!r}:"
            f"allowed={sorted(CHECKPOINT_SCOPES)}"
        )
    return scope


def component_checkpoint_filename(
    *, component: str, checkpoint_scope: str, source_stem: str
) -> str:
    if component not in COMPONENT_NAMES:
        raise ValueError(f"UNKNOWN_CHECKPOINT_COMPONENT:{component}")
    scope = _validated_scope(checkpoint_scope)
    stem = _validated_leaf_name(source_stem, field="component_checkpoint_stem")
    prefix = COMPONENT_DIRECTORY_NAMES[component]
    return f"{prefix}__{scope}__{stem}.pt"


def _normalized_key(key: str) -> str:
    text = str(key)
    return text[len("module.") :] if text.startswith("module.") else text


def checkpoint_component_for_key(key: str) -> str:
    """Return the single owning component for a full-model state-dict key.

    ``static_trunk.*`` is the apo/ligand Static Trunk itself.  Everything else,
    including ``static_fusion.*``, belongs to the state-dependent denoiser side:
    the fusion module adapts Static outputs to Dynamic inputs and is not part of
    the independently executable Static prior.
    """

    return (
        STATIC_TRUNK_COMPONENT
        if _normalized_key(key).startswith("static_trunk.")
        else DENOISER_COMPONENT
    )


def partition_model_state_dict(
    state_dict: Mapping[str, Any],
) -> dict[str, dict[str, torch.Tensor]]:
    parts: dict[str, dict[str, torch.Tensor]] = {
        STATIC_TRUNK_COMPONENT: {},
        DENOISER_COMPONENT: {},
    }
    for raw_key, value in state_dict.items():
        if not torch.is_tensor(value):
            raise TypeError(
                "MODEL_STATE_DICT_NON_TENSOR_VALUE:"
                f"key={raw_key!r}:type={type(value).__name__}"
            )
        key = _normalized_key(str(raw_key))
        owner = checkpoint_component_for_key(key)
        if key in parts[owner]:
            raise ValueError(f"MODEL_STATE_DICT_DUPLICATE_NORMALIZED_KEY:{key}")
        parts[owner][key] = value.detach().cpu()

    if not parts[STATIC_TRUNK_COMPONENT]:
        raise ValueError("MODEL_STATE_DICT_HAS_NO_STATIC_TRUNK_TENSORS")
    if not parts[DENOISER_COMPONENT]:
        raise ValueError("MODEL_STATE_DICT_HAS_NO_DENOISER_TENSORS")
    return parts


def state_dict_schema_uid(state_dict: Mapping[str, torch.Tensor]) -> str:
    rows = []
    for key in sorted(state_dict):
        value = state_dict[key]
        rows.append(
            {
                "key": str(key),
                "shape": list(value.shape),
                "dtype": str(value.dtype),
            }
        )
    blob = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_component_checkpoint_root_layout(path: str | Path) -> Path:
    """Require the shared component root to contain only module directories."""

    root = Path(path).expanduser().resolve()
    if root.exists() and not root.is_dir():
        raise NotADirectoryError(f"COMPONENT_CHECKPOINT_ROOT_NOT_DIRECTORY:{root}")
    allowed = set(COMPONENT_DIRECTORY_NAMES.values())
    unexpected = []
    if root.is_dir():
        unexpected = sorted(child.name for child in root.iterdir() if child.name not in allowed)
    if unexpected:
        raise RuntimeError(
            "COMPONENT_CHECKPOINT_ROOT_LAYOUT_VIOLATION:"
            f"root={root}:unexpected={unexpected}"
        )
    return root


def _source_metadata(
    payload: Mapping[str, Any],
    source_path: Path,
    *,
    checkpoint_sha256: str | None = None,
) -> dict[str, Any]:
    fields = (
        "checkpoint_format",
        "runtime_feature_contract_id",
        "tag",
        "epoch",
        "global_step",
        "optimizer_step",
        "static_arch_update_step",
        "static_architecture_id",
        "static_training_objective_id",
        "completed_steps_in_epoch",
        "steps_per_epoch_at_save",
        "resume_epoch_exact",
        "resume_completed_steps_in_epoch_exact",
    )
    result = {key: payload[key] for key in fields if key in payload}
    result.update(
        {
            "checkpoint_path": str(source_path.resolve()),
            "checkpoint_sha256": str(checkpoint_sha256 or sha256_file(source_path)),
        }
    )
    return result


def build_component_payloads(
    payload: Mapping[str, Any],
    *,
    source_checkpoint_path: str | Path,
    source_metadata: Mapping[str, Any] | None = None,
    checkpoint_scope: str = "legacy-split",
    checkpoint_pair_uid: str = "",
) -> dict[str, dict[str, Any]]:
    state = payload.get("model")
    if not isinstance(state, Mapping):
        raise ValueError("SOURCE_CHECKPOINT_MODEL_STATE_MISSING")
    parts = partition_model_state_dict(state)
    source_path = Path(source_checkpoint_path)
    source = (
        dict(source_metadata)
        if source_metadata is not None
        else _source_metadata(payload, source_path)
    )
    cfg = payload.get("cfg") if isinstance(payload.get("cfg"), dict) else {}
    scope = _validated_scope(checkpoint_scope)

    outputs: dict[str, dict[str, Any]] = {}
    for component, component_state in parts.items():
        component_payload: dict[str, Any] = {
            "checkpoint_format": "coflowdock_component_weights_v1",
            "component_contract": COMPONENT_CHECKPOINT_CONTRACT,
            "component": component,
            "checkpoint_scope": scope,
            "checkpoint_pair_uid": str(checkpoint_pair_uid),
            "component_key_policy": (
                "static_trunk.*"
                if component == STATIC_TRUNK_COMPONENT
                else "all model keys except static_trunk.*; includes static_fusion.*"
            ),
            "weights_only": True,
            "optimizer_state_included": False,
            "scaler_state_included": False,
            "rng_state_included": False,
            "source_checkpoint": dict(source),
            "model_tensor_count": len(component_state),
            "model_numel": int(sum(int(value.numel()) for value in component_state.values())),
            "model_schema_uid": state_dict_schema_uid(component_state),
            "model": component_state,
            "cfg": dict(cfg),
        }
        if "static_workspace8_state" in payload:
            component_payload["static_workspace8_state"] = payload[
                "static_workspace8_state"
            ]
        if "static_phase2_source" in payload:
            component_payload["static_phase2_source"] = payload["static_phase2_source"]
        outputs[component] = component_payload
    return outputs


def _atomic_torch_save(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        torch.save(dict(payload), tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _atomic_json_write(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        tmp.write_text(
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_component_checkpoint_bundle(
    payload: Mapping[str, Any],
    *,
    source_checkpoint_path: str | Path,
    output_dir: str | Path,
    stem: str | None = None,
    run_name: str | None = None,
    checkpoint_scope: str = "legacy-split",
) -> dict[str, Any]:
    source_path = Path(source_checkpoint_path)
    output = validate_component_checkpoint_root_layout(output_dir)
    bundle_stem = _validated_leaf_name(
        str(stem or source_path.stem), field="component_checkpoint_stem"
    )
    bundle_run_name = _validated_leaf_name(
        str(run_name or source_path.parent.name),
        field="component_checkpoint_run_name",
    )
    scope = _validated_scope(checkpoint_scope)
    source_sha256 = sha256_file(source_path)
    checkpoint_pair_uid = hashlib.sha256(
        json.dumps(
            {
                "component_contract": COMPONENT_CHECKPOINT_CONTRACT,
                "source_checkpoint_sha256": source_sha256,
                "run_name": bundle_run_name,
                "source_stem": bundle_stem,
                "checkpoint_scope": scope,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    source = _source_metadata(
        payload,
        source_path,
        checkpoint_sha256=source_sha256,
    )
    components = build_component_payloads(
        payload,
        source_checkpoint_path=source_path,
        source_metadata=source,
        checkpoint_scope=scope,
        checkpoint_pair_uid=checkpoint_pair_uid,
    )
    files: dict[str, dict[str, Any]] = {}
    union_keys: set[str] = set()
    for component in COMPONENT_NAMES:
        component_payload = components[component]
        model_state = component_payload["model"]
        overlap = union_keys.intersection(model_state)
        if overlap:
            raise RuntimeError(
                "COMPONENT_PARTITION_OVERLAP:" + ",".join(sorted(overlap)[:10])
            )
        union_keys.update(model_state)
        module_dir_name = COMPONENT_DIRECTORY_NAMES[component]
        path = (
            output
            / module_dir_name
            / bundle_run_name
            / component_checkpoint_filename(
                component=component,
                checkpoint_scope=scope,
                source_stem=bundle_stem,
            )
        )
        _atomic_torch_save(component_payload, path)
        files[component] = {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "bytes": int(path.stat().st_size),
            "tensor_count": int(component_payload["model_tensor_count"]),
            "numel": int(component_payload["model_numel"]),
            "schema_uid": str(component_payload["model_schema_uid"]),
        }

    source_state = payload["model"]
    normalized_source_keys = {_normalized_key(str(key)) for key in source_state}
    if union_keys != normalized_source_keys:
        missing = sorted(normalized_source_keys - union_keys)
        extra = sorted(union_keys - normalized_source_keys)
        raise RuntimeError(
            "COMPONENT_PARTITION_NOT_CLOSED:"
            f"missing={missing[:10]}:extra={extra[:10]}"
        )
    manifest = {
        "component_contract": COMPONENT_CHECKPOINT_CONTRACT,
        "status": "PASS",
        "checkpoint_scope": scope,
        "checkpoint_pair_uid": checkpoint_pair_uid,
        "source_checkpoint": source,
        "partition": {
            "static_trunk": "static_trunk.*",
            "denoiser": "complement of static_trunk.*; includes static_fusion.*",
            "disjoint": True,
            "union_equals_source_model": True,
        },
        "source_model_tensor_count": len(normalized_source_keys),
        "component_model_tensor_count": sum(
            int(item["tensor_count"]) for item in files.values()
        ),
        "components": files,
        "resume_semantics": (
            "weights_only; component files never authorize optimizer/scaler/RNG "
            "or exact-resume restoration"
        ),
    }
    merged, merged_provenance = merge_component_checkpoint_states(
        static_trunk_path=files[STATIC_TRUNK_COMPONENT]["path"],
        denoiser_path=files[DENOISER_COMPONENT]["path"],
        expected_static_trunk_sha256=files[STATIC_TRUNK_COMPONENT]["sha256"],
        expected_denoiser_sha256=files[DENOISER_COMPONENT]["sha256"],
    )
    normalized_source_state = {
        _normalized_key(str(key)): value for key, value in source_state.items()
    }
    if set(merged) != set(normalized_source_state):
        raise RuntimeError("COMPONENT_RELOAD_KEY_CLOSURE_FAILED")
    mismatched = [
        key
        for key in sorted(normalized_source_state)
        if not torch.equal(normalized_source_state[key].detach().cpu(), merged[key])
    ]
    if mismatched:
        raise RuntimeError(
            "COMPONENT_RELOAD_TENSOR_MISMATCH:" + ",".join(mismatched[:10])
        )
    manifest["reload_verification"] = {
        "status": "PASS",
        "tensor_count": len(merged),
        "merged_schema_uid": merged_provenance["merged_schema_uid"],
        "keys_equal_source": True,
        "tensors_bitwise_equal_source": True,
    }
    manifest_paths = {
        component: str(Path(files[component]["path"]).with_suffix(".manifest.json").resolve())
        for component in COMPONENT_NAMES
    }
    manifest["manifest_paths"] = manifest_paths
    manifest_sha256: dict[str, str] = {}
    for component in COMPONENT_NAMES:
        manifest_path = Path(manifest_paths[component])
        _atomic_json_write(manifest, manifest_path)
        manifest_sha256[component] = sha256_file(manifest_path)
    manifest["manifest_sha256"] = manifest_sha256
    return manifest


def load_component_checkpoint(
    path: str | Path,
    *,
    expected_component: str,
) -> dict[str, Any]:
    if expected_component not in COMPONENT_NAMES:
        raise ValueError(f"UNKNOWN_CHECKPOINT_COMPONENT:{expected_component}")
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"component checkpoint not found: {source}")
    payload = torch.load(source, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError("COMPONENT_CHECKPOINT_PAYLOAD_NOT_DICT")
    if payload.get("component_contract") != COMPONENT_CHECKPOINT_CONTRACT:
        raise ValueError(
            "COMPONENT_CHECKPOINT_CONTRACT_MISMATCH:"
            f"{payload.get('component_contract')!r}"
        )
    if payload.get("component") != expected_component:
        raise ValueError(
            "COMPONENT_CHECKPOINT_KIND_MISMATCH:"
            f"expected={expected_component}:actual={payload.get('component')!r}"
        )
    scope = _validated_scope(str(payload.get("checkpoint_scope", "")))
    expected_prefix = (
        f"{COMPONENT_DIRECTORY_NAMES[expected_component]}__{scope}__"
    )
    if not source.name.startswith(expected_prefix):
        raise ValueError(
            "COMPONENT_CHECKPOINT_FILENAME_SCOPE_MISMATCH:"
            f"expected_prefix={expected_prefix!r}:actual={source.name!r}"
        )
    pair_uid = str(payload.get("checkpoint_pair_uid", ""))
    if len(pair_uid) != 64 or any(ch not in "0123456789abcdef" for ch in pair_uid):
        raise ValueError(f"INVALID_COMPONENT_CHECKPOINT_PAIR_UID:{pair_uid!r}")
    if not bool(payload.get("weights_only", False)):
        raise ValueError("COMPONENT_CHECKPOINT_MUST_BE_WEIGHTS_ONLY")
    state = payload.get("model")
    if not isinstance(state, dict) or not state:
        raise ValueError("COMPONENT_CHECKPOINT_MODEL_STATE_MISSING")
    for key, value in state.items():
        if not torch.is_tensor(value):
            raise TypeError(f"COMPONENT_STATE_NON_TENSOR:{key}")
        owner = checkpoint_component_for_key(str(key))
        if owner != expected_component:
            raise ValueError(
                "COMPONENT_CHECKPOINT_KEY_OWNERSHIP_MISMATCH:"
                f"component={expected_component}:key={key}:owner={owner}"
            )
    observed_uid = state_dict_schema_uid(state)
    expected_uid = str(payload.get("model_schema_uid", ""))
    if expected_uid and observed_uid != expected_uid:
        raise ValueError(
            "COMPONENT_CHECKPOINT_SCHEMA_UID_MISMATCH:"
            f"expected={expected_uid}:observed={observed_uid}"
        )
    return payload


def merge_component_checkpoint_states(
    *,
    static_trunk_path: str | Path | None = None,
    denoiser_path: str | Path | None = None,
    expected_static_trunk_sha256: str | None = None,
    expected_denoiser_sha256: str | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    requested = {
        STATIC_TRUNK_COMPONENT: static_trunk_path,
        DENOISER_COMPONENT: denoiser_path,
    }
    expected_hashes = {
        STATIC_TRUNK_COMPONENT: str(expected_static_trunk_sha256 or "").lower(),
        DENOISER_COMPONENT: str(expected_denoiser_sha256 or "").lower(),
    }
    merged: dict[str, torch.Tensor] = {}
    provenance: dict[str, Any] = {
        "component_contract": COMPONENT_CHECKPOINT_CONTRACT,
        "weights_only": True,
        "components": {},
    }
    for component, path in requested.items():
        if not path:
            continue
        observed_sha256 = sha256_file(path)
        expected_sha256 = expected_hashes[component]
        if expected_sha256 and observed_sha256.lower() != expected_sha256:
            raise RuntimeError(
                "COMPONENT_CHECKPOINT_SHA256_MISMATCH:"
                f"component={component}:expected={expected_sha256}:"
                f"observed={observed_sha256}"
            )
        payload = load_component_checkpoint(path, expected_component=component)
        overlap = set(merged).intersection(payload["model"])
        if overlap:
            raise ValueError(
                "COMPONENT_CHECKPOINT_MERGE_OVERLAP:"
                + ",".join(sorted(overlap)[:10])
            )
        merged.update(payload["model"])
        provenance["components"][component] = {
            "path": str(Path(path).resolve()),
            "sha256": observed_sha256,
            "source_checkpoint": payload.get("source_checkpoint", {}),
            "tensor_count": int(payload.get("model_tensor_count", 0)),
            "numel": int(payload.get("model_numel", 0)),
            "schema_uid": str(payload.get("model_schema_uid", "")),
            "checkpoint_scope": str(payload.get("checkpoint_scope", "")),
            "checkpoint_pair_uid": str(payload.get("checkpoint_pair_uid", "")),
        }
    if not merged:
        raise ValueError("NO_COMPONENT_CHECKPOINT_REQUESTED")
    pair_uids = {
        str(item.get("checkpoint_pair_uid", ""))
        for item in provenance["components"].values()
    }
    if len(provenance["components"]) > 1 and len(pair_uids) != 1:
        raise ValueError(
            "COMPONENT_CHECKPOINT_PAIR_UID_MISMATCH:"
            f"observed={sorted(pair_uids)}"
        )
    provenance["checkpoint_pair_uid"] = next(iter(pair_uids))
    provenance["merged_tensor_count"] = len(merged)
    provenance["merged_schema_uid"] = state_dict_schema_uid(merged)
    return merged, provenance


def load_component_states_into_model(
    model: torch.nn.Module,
    state_dict: Mapping[str, torch.Tensor],
    *,
    components: set[str],
    allow_prefix_migration: tuple[str, ...] = (),
) -> dict[str, Any]:
    unknown = sorted(set(components) - set(COMPONENT_NAMES))
    if unknown:
        raise ValueError("UNKNOWN_MODEL_COMPONENTS:" + ",".join(unknown))
    current = {
        _normalized_key(str(key)): value
        for key, value in model.state_dict().items()
    }
    expected = {
        key
        for key in current
        if checkpoint_component_for_key(key) in components
    }
    provided = {_normalized_key(str(key)) for key in state_dict}
    missing = sorted(expected - provided)
    unexpected = sorted(provided - expected)
    shape_mismatch = []
    for raw_key, value in state_dict.items():
        key = _normalized_key(str(raw_key))
        if key not in current:
            continue
        if tuple(value.shape) != tuple(current[key].shape):
            shape_mismatch.append(
                (key, tuple(value.shape), tuple(current[key].shape))
            )
    migration_prefixes = tuple(str(prefix) for prefix in allow_prefix_migration)

    def migration_allowed(key: str) -> bool:
        return any(str(key).startswith(prefix) for prefix in migration_prefixes)

    missing_other = [key for key in missing if not migration_allowed(key)]
    unexpected_other = [key for key in unexpected if not migration_allowed(key)]
    shape_mismatch_other = [
        row for row in shape_mismatch if not migration_allowed(str(row[0]))
    ]
    if missing_other or unexpected_other or shape_mismatch_other:
        raise RuntimeError(
            "COMPONENT_CHECKPOINT_EXACT_LOAD_FAILED:"
            f"components={sorted(components)}:"
            f"missing={missing_other[:10]}:unexpected={unexpected_other[:10]}:"
            f"shape_mismatch={shape_mismatch_other[:10]}"
        )
    normalized_state = {
        _normalized_key(str(key)): value
        for key, value in state_dict.items()
        if _normalized_key(str(key)) in current
        and tuple(value.shape) == tuple(current[_normalized_key(str(key))].shape)
    }
    incompatible = model.load_state_dict(normalized_state, strict=False)
    load_unexpected = list(getattr(incompatible, "unexpected_keys", []))
    # Missing keys outside the requested component(s) are expected because
    # component loading is intentionally modular.
    load_missing_in_component = [
        key
        for key in getattr(incompatible, "missing_keys", [])
        if checkpoint_component_for_key(key) in components
        and not migration_allowed(key)
    ]
    if load_unexpected or load_missing_in_component:
        raise RuntimeError(
            "COMPONENT_CHECKPOINT_MODEL_LOAD_REPORTED_INCOMPATIBILITY:"
            f"missing={load_missing_in_component[:10]}:"
            f"unexpected={load_unexpected[:10]}"
        )
    return {
        "components": sorted(components),
        "loaded_tensor_count": len(normalized_state),
        "loaded_numel": int(sum(int(value.numel()) for value in normalized_state.values())),
        "loaded_schema_uid": state_dict_schema_uid(normalized_state),
        "exact_component_coverage": not bool(migration_prefixes),
        "allowed_migration_prefixes": list(migration_prefixes),
        "migration_missing": [key for key in missing if migration_allowed(key)],
        "migration_unexpected": [key for key in unexpected if migration_allowed(key)],
        "migration_shape_mismatch": [
            row for row in shape_mismatch if migration_allowed(str(row[0]))
        ],
    }
