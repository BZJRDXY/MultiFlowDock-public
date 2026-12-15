from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Mapping


AIDOCKING_V2_CONTRACT = "coflowdock-aidocking-v2-manifest-6"
PT_V2_CONTRACT = "coflowdock-pt-v2-manifest-5"
ROOT_MANIFEST_CONTRACT = "coflowdock-data-v2-root-manifest-1"


class BuildProfile(str, Enum):
    INPUT_ONLY = "input_only"
    STATIC_TRAINING = "static_training"
    GENERATOR_TRAINING = "generator_training"


INPUT_ARTIFACT_TYPES = frozenset(
    {
        "input_graph",
        "torsion_v2_topology",
        "ligand_static_chemistry_input",
        "protein_atom_input",
        "protein_flex_topology_input",
        "protein_esm_input",
        "source_metadata",
    }
)

TARGET_ARTIFACT_TYPES = frozenset(
    {
        "target_graph",
        "protein_endpoint_target",
        "alignment_target_provenance",
    }
)

ALL_PT_ARTIFACT_TYPES = INPUT_ARTIFACT_TYPES | TARGET_ARTIFACT_TYPES


def required_pt_artifacts(profile: BuildProfile | str) -> frozenset[str]:
    profile = profile if isinstance(profile, BuildProfile) else BuildProfile(str(profile))
    if profile is BuildProfile.INPUT_ONLY:
        return INPUT_ARTIFACT_TYPES
    if profile in {BuildProfile.STATIC_TRAINING, BuildProfile.GENERATOR_TRAINING}:
        return INPUT_ARTIFACT_TYPES | TARGET_ARTIFACT_TYPES
    raise ValueError(profile)


def require_manifest_keys(
    manifest: Mapping[str, Any],
    *,
    contract: str,
    required: set[str],
) -> None:
    if str(manifest.get("contract_version", "")) != contract:
        raise ValueError(
            f"manifest contract mismatch: actual={manifest.get('contract_version')!r} "
            f"expected={contract!r}"
        )
    missing = sorted(required - set(manifest))
    if missing:
        raise ValueError(f"manifest missing required keys={missing}")


def safe_raw_sample_component(raw_sample_id: str) -> str:
    """Validate the V1-compatible human-readable V2 sample directory name.

    The cryptographic ``sample_uid`` remains the immutable identity in every
    manifest. The physical directory uses the exact validated raw sample ID so
    existing exclusion files and human inspection use one stable name.
    """

    value = str(raw_sample_id)
    if not value or value.strip() != value or value in {".", ".."}:
        raise ValueError(f"invalid raw_sample_id path component={raw_sample_id!r}")
    if len(value) > 200:
        raise ValueError(f"raw_sample_id path component too long={raw_sample_id!r}")
    forbidden = ("/", "\\", "\x00", ":", "<", ">", '"', "|", "?", "*")
    if any(ch in value for ch in forbidden):
        raise ValueError(f"unsafe raw_sample_id path component={raw_sample_id!r}")
    if any(ord(ch) < 32 for ch in value):
        raise ValueError(f"control character in raw_sample_id={raw_sample_id!r}")
    if value.endswith("."):
        raise ValueError(f"trailing dot in raw_sample_id={raw_sample_id!r}")
    windows_reserved = {
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
    if value.split(".", 1)[0].upper() in windows_reserved:
        raise ValueError(f"reserved raw_sample_id path component={raw_sample_id!r}")
    return value


def resolved_within(root: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


OPTIMIZED_REACHABILITY_FATAL_FAILURE_CODES = frozenset({
    "BOND_ANGLE_INVARIANCE_FAILURE",
    "BOND_LENGTH_INVARIANCE_FAILURE",
    "CHIRALITY_CHANGED",
    "OPTIMIZED_REACHABILITY_RMSD_RECHECK_MISMATCH",
    "OPTIMIZER_FAILURE",
    "SEED_QUAD_GEOMETRY_INVALID",
    "TARGET_QUAD_GEOMETRY_INVALID",
    "TARGET_THETA_REPLAY_SKIPPED_INVALID_ACTION",
})
