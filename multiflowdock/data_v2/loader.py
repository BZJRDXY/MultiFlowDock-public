from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
from multiflowdock.chemistry.torsion_v2.schema import sha256_json
from multiflowdock.data.torsion_v2_adapter import validate_torsion_v2_payload
from multiflowdock.data_v2_candidate.identity import (
    artifact_uid,
    build_uid,
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
)

from .contracts import (
    ALL_PT_ARTIFACT_TYPES,
    INPUT_ARTIFACT_TYPES,
    PT_V2_CONTRACT,
    TARGET_ARTIFACT_TYPES,
    BuildProfile,
    require_manifest_keys,
    required_pt_artifacts,
    resolved_within,
    safe_raw_sample_component,
)
from .pt_schema_v2 import (
    validate_ligand_torsion_targets,
    validate_protein_geometry_input,
    validate_protein_targets,
)


def _payload_equal(left: Any, right: Any) -> bool:
    if torch.is_tensor(left) or torch.is_tensor(right):
        try:
            return bool(torch.equal(torch.as_tensor(left), torch.as_tensor(right)))
        except Exception:
            return False
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        if not isinstance(left, Mapping) or not isinstance(right, Mapping):
            return False
        if set(left) != set(right):
            return False
        return all(_payload_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        if not isinstance(left, (list, tuple)) or not isinstance(
            right, (list, tuple)
        ):
            return False
        return len(left) == len(right) and all(
            _payload_equal(a, b) for a, b in zip(left, right)
        )
    try:
        return bool(left == right)
    except Exception:
        return False


def _read_json(path: Path) -> dict[str, Any]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise TypeError(f"JSON object expected: {path}")
    return obj


def _merge_input_payload(
    inputs: dict[str, Any], payload: Mapping[str, Any], *, owner: str,
) -> None:
    """One equality/ownership gate shared by pre-publication and load paths."""
    for key, value in payload.items():
        if key in inputs:
            if _payload_equal(inputs[key], value):
                continue
            raise ValueError(
                f"PT_V2_INPUT_SIDECAR_KEY_COLLISION_NONIDENTICAL:{key} owner={owner}"
            )
        inputs[key] = value


def _merge_target_payload(
    inputs: Mapping[str, Any],
    targets: dict[str, Any],
    payload: Mapping[str, Any],
    *,
    owner: str,
) -> None:
    """Keep targets disjoint; endpoint order UIDs only attest input index spaces."""
    for key, value in payload.items():
        if key in inputs:
            if owner != "protein_endpoint_target" or key not in {
                "protein_residue_order_uid", "protein_atom_order_uid",
            }:
                raise ValueError(f"PT_V2_INPUT_TARGET_KEY_COLLISION:{key}")
            if not isinstance(value, str) or not value or not _payload_equal(inputs[key], value):
                raise ValueError(
                    f"PT_V2_SHARED_INPUT_TARGET_CONTRACT_MISMATCH:{key}:owner={owner}"
                )
            # The input owns this metadata. Never import/overwrite input from a target.
            continue
        if key in targets:
            if _payload_equal(targets[key], value):
                continue
            raise ValueError(
                f"PT_V2_TARGET_KEY_COLLISION_NONIDENTICAL:{key} owner={owner}"
            )
        targets[key] = value


def _validate_ligand_mapping(graph: Mapping[str, Any], manifest: Mapping[str, Any]) -> None:
    """Validate the published artifact <-> canonical heavy bijection, not a new mapping."""
    n = int(torch.as_tensor(graph["lig_atom_feat"]).shape[0])
    count = torch.as_tensor(graph["ligand_artifact_atom_count"])
    integer_dtypes = {torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8}
    if count.ndim != 0 or count.dtype not in integer_dtypes or int(count) != n or n <= 0:
        raise ValueError("PT_V2_LIGAND_MAPPING_ATOM_COUNT")
    maps = []
    for key in (
        "ligand_canonical_heavy_to_artifact_atom",
        "ligand_artifact_to_canonical_heavy_atom",
    ):
        value = torch.as_tensor(graph[key])
        if value.dtype not in integer_dtypes or tuple(value.shape) != (n,):
            raise ValueError(f"PT_V2_LIGAND_MAPPING_SHAPE_OR_DTYPE:{key}")
        value = value.to(dtype=torch.long)
        if not torch.equal(value.sort().values, torch.arange(n, device=value.device)):
            raise ValueError(f"PT_V2_LIGAND_MAPPING_NOT_PERMUTATION:{key}")
        maps.append(value)
    canonical_to_artifact, artifact_to_canonical = maps
    order = torch.arange(n, device=canonical_to_artifact.device)
    if not torch.equal(artifact_to_canonical[canonical_to_artifact], order) or not torch.equal(
        canonical_to_artifact[artifact_to_canonical], order
    ):
        raise ValueError("PT_V2_LIGAND_MAPPING_INVERSE_MISMATCH")
    for key in ("ligand_identity_uid", "ligand_atom_order_uid", "ligand_mapping_uid"):
        if not graph.get(key) or graph[key] != manifest[key]:
            raise ValueError(f"PT_V2_LIGAND_MAPPING_MANIFEST_UID_MISMATCH:{key}")
    # Reuse the identity builder's exact mapping-UID definition. A self-consistent
    # permutation pair must not be silently substituted under an old UID.
    expected = sha256_json({
        "identity_uid": graph["ligand_identity_uid"],
        "atom_order_uid": graph["ligand_atom_order_uid"],
        "canonical_to_source": canonical_to_artifact.tolist(),
        "source_atom_count": n,
    })
    if graph["ligand_mapping_uid"] != expected:
        raise ValueError("PT_V2_LIGAND_MAPPING_UID_CONTENT_MISMATCH")


def _validated_canonical_seed(graph: Mapping[str, Any]) -> tuple[torch.Tensor, float]:
    """Fail closed before declaring an input seed valid to the legacy collate."""
    n = int(torch.as_tensor(graph["lig_atom_feat"]).shape[0])
    seed = torch.as_tensor(graph["lig_atom_pos_seed"])
    if n <= 0 or tuple(seed.shape) != (n, 3) or not seed.is_floating_point():
        raise ValueError("PT_V2_CANONICAL_SEED_SHAPE_OR_DTYPE")
    if not bool(torch.isfinite(seed).all()):
        raise ValueError("PT_V2_CANONICAL_SEED_NONFINITE")
    energy = torch.as_tensor(graph["canonical_seed_energy"], dtype=torch.float64)
    if energy.ndim != 0 or not math.isfinite(float(energy)):
        raise ValueError("PT_V2_CANONICAL_SEED_ENERGY_INVALID")
    optimizer_status = graph.get("canonical_seed_optimizer_status")
    if not isinstance(optimizer_status, int) or optimizer_status < 0:
        raise ValueError("PT_V2_CANONICAL_SEED_OPTIMIZER_STATUS_INVALID")
    if not isinstance(graph.get("canonical_seed_optimizer_converged"), bool):
        raise ValueError("PT_V2_CANONICAL_SEED_CONVERGENCE_PROVENANCE_INVALID")
    for key in (
        "canonical_seed_uid",
        "canonical_seed_protocol_signature",
        "canonical_seed_force_field",
        "canonical_seed_embedding_strategy",
    ):
        if not isinstance(graph.get(key), str) or not graph[key].strip():
            raise ValueError(f"PT_V2_CANONICAL_SEED_PROVENANCE_MISSING:{key}")
    if graph.get("canonical_seed_semantics") != (
        "LOWEST_FINITE_ENERGY_PREFER_CONVERGED_AFTER_BOUNDED_REFINEMENT_UNDER_PINNED_PROTOCOL"
    ):
        raise ValueError("PT_V2_CANONICAL_SEED_SEMANTICS_MISMATCH")
    return seed, float(energy)


@dataclass(frozen=True)
class StrictPTV2Sample:
    complex_id: str
    inputs: dict[str, Any]
    targets: dict[str, Any] | None
    artifacts: dict[str, dict[str, Any]]
    meta: dict[str, Any]
    qc: dict[str, Any]
    opened_artifacts: tuple[str, ...]


class StrictPTV2Loader:
    """Hash-validating loader with an explicit INPUT/TARGET visibility gate."""

    def __init__(
        self,
        root: str | Path,
        *,
        profile: BuildProfile | str,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.profile = profile if isinstance(profile, BuildProfile) else BuildProfile(str(profile))
        root_manifest = _read_json(self.root / "root_manifest.json")
        if str(root_manifest.get("contract_version", "")) != PT_V2_CONTRACT:
            raise ValueError("PT_V2_ROOT_MANIFEST_CONTRACT_MISMATCH")
        root_profile = BuildProfile(str(root_manifest.get("profile", "")))
        if (
            root_profile is not self.profile
            and self.profile is not BuildProfile.INPUT_ONLY
        ):
            raise ValueError(
                f"PT_V2_PROFILE_MISMATCH root={root_manifest.get('profile')!r} "
                f"requested={self.profile.value!r}"
            )
        expected_samples = root_manifest.get("samples")
        if not isinstance(expected_samples, list):
            raise TypeError("PT_V2_ROOT_SAMPLE_INDEX_MISSING")
        expected_hash = sha256_bytes(canonical_json_bytes(expected_samples))
        if expected_hash != str(root_manifest.get("sample_manifest_sha256", "")):
            raise ValueError("PT_V2_ROOT_SAMPLE_INDEX_HASH_MISMATCH")
        require_manifest_keys(
            root_manifest,
            contract=PT_V2_CONTRACT,
            required={
                "root_build_uid",
                "root_protocol_bundle",
                "root_software_versions",
                "root_build_parameters",
            },
        )
        expected_root_uid = build_uid(
            manifest_sha256=str(root_manifest["sample_manifest_sha256"]),
            protocol_bundle=dict(root_manifest["root_protocol_bundle"]),
            software_versions=dict(root_manifest["root_software_versions"]),
            build_parameters=dict(root_manifest["root_build_parameters"]),
        )
        if str(root_manifest["root_build_uid"]) != expected_root_uid:
            raise ValueError("PT_V2_ROOT_BUILD_UID_MISMATCH")
        root_protocol_bundle = dict(root_manifest["root_protocol_bundle"])
        if root_protocol_bundle.get("pt") != PT_V2_CONTRACT:
            raise ValueError("PT_V2_ROOT_PROTOCOL_BUNDLE_MISMATCH")
        if root_protocol_bundle.get("aidocking_root_build_uid") != str(
            root_manifest.get("aidocking_root_build_uid", "")
        ):
            raise ValueError("PT_V2_AIDOCKING_ROOT_UID_BINDING_MISMATCH")
        root_parameters = dict(root_manifest["root_build_parameters"])
        for key in (
            "profile",
            "selection_limit",
            "fixed_sample_manifest_sha256",
            "esm_model_sha256",
            "esm_protocol",
        ):
            if root_parameters.get(key) != root_manifest.get(key):
                raise ValueError(f"PT_V2_ROOT_SEMANTIC_METADATA_MISMATCH:{key}")
        if int(root_parameters.get("n_selected", -1)) != int(
            root_manifest.get("n_published", -2)
        ):
            raise ValueError("PT_V2_ROOT_SEMANTIC_METADATA_MISMATCH:n_published")
        discovered_dirs = sorted(
            p for p in (self.root / "samples").iterdir() if p.is_dir()
        )
        if len(discovered_dirs) != int(root_manifest.get("n_published", -1)):
            raise ValueError("PT_V2_ROOT_SAMPLE_COUNT_MISMATCH")
        dirs_by_uid: dict[str, Path] = {}
        actual_by_uid: dict[str, dict[str, str]] = {}
        for path in discovered_dirs:
            manifest = _read_json(path / "artifact_manifest.json")
            uid = str(manifest.get("sample_uid", ""))
            if not uid or uid in dirs_by_uid:
                raise ValueError(f"PT_V2_DUPLICATE_OR_EMPTY_SAMPLE_UID:{uid}")
            dirs_by_uid[uid] = path
            raw_sample_id = str(manifest.get("raw_sample_id", ""))
            sample_directory = safe_raw_sample_component(raw_sample_id)
            if (
                path.name != sample_directory
                or str(manifest.get("sample_directory", ""))
                != sample_directory
            ):
                raise ValueError(
                    f"PT_V2_SAMPLE_DIRECTORY_NAME_MISMATCH:{path.name}:"
                    f"expected={sample_directory}"
                )
            actual_by_uid[uid] = {
                "sample_uid": uid,
                "build_uid": str(manifest.get("build_uid", "")),
                "raw_sample_id": raw_sample_id,
                "sample_directory": sample_directory,
                "sample_manifest_sha256": sha256_file(
                    path / "artifact_manifest.json"
                ),
            }
        expected_normalized = [
            {
                "sample_uid": str(row.get("sample_uid", "")),
                "build_uid": str(row.get("build_uid", "")),
                "raw_sample_id": str(row.get("raw_sample_id", "")),
                "sample_directory": str(row.get("sample_directory", "")),
                "sample_manifest_sha256": str(
                    row.get("sample_manifest_sha256", "")
                ),
            }
            for row in expected_samples
        ]
        expected_uids = [row["sample_uid"] for row in expected_normalized]
        if (
            len(set(expected_uids)) != len(expected_uids)
            or set(dirs_by_uid) != set(expected_uids)
            or any(actual_by_uid[row["sample_uid"]] != row for row in expected_normalized)
        ):
            raise ValueError(
                "PT_V2_ROOT_SAMPLE_INDEX_MISMATCH "
                f"expected={expected_uids[:3]} actual={list(dirs_by_uid)[:3]}"
            )
        self.sample_dirs = [dirs_by_uid[uid] for uid in expected_uids]

    def __len__(self) -> int:
        return len(self.sample_dirs)

    def _manifest(self, index: int) -> tuple[Path, dict[str, Any]]:
        sample_dir = self.sample_dirs[int(index)]
        manifest = _read_json(sample_dir / "artifact_manifest.json")
        require_manifest_keys(
            manifest,
            contract=PT_V2_CONTRACT,
            required={
                "sample_uid",
                "source_snapshot_uid",
                "build_uid",
                "raw_sample_id",
                "sample_directory",
                "profile",
                "ligand_identity_uid",
                "ligand_mapping_uid",
                "ligand_atom_order_uid",
                "protein_residue_order_uid",
                "protein_atom_order_uid",
                "artifacts",
                "qc",
            },
        )
        stored_profile = BuildProfile(str(manifest["profile"]))
        if stored_profile is not self.profile and self.profile is not BuildProfile.INPUT_ONLY:
            raise ValueError("PT_V2_SAMPLE_PROFILE_MISMATCH")
        return sample_dir, manifest

    def load_index(self, index: int) -> StrictPTV2Sample:
        sample_dir, manifest = self._manifest(index)
        entries = manifest["artifacts"]
        if not isinstance(entries, list):
            raise TypeError("PT V2 artifacts must be a list")
        by_type: dict[str, Mapping[str, Any]] = {}
        relative_paths: set[str] = set()
        for entry in entries:
            atype = str(entry.get("artifact_type", ""))
            if not atype or atype in by_type:
                raise ValueError(f"PT_V2_DUPLICATE_OR_EMPTY_ARTIFACT_TYPE:{atype}")
            if atype not in ALL_PT_ARTIFACT_TYPES:
                raise ValueError(f"PT_V2_UNKNOWN_ARTIFACT_TYPE:{atype}")
            rel = str(entry.get("relative_path", ""))
            if not rel or rel in relative_paths:
                raise ValueError(f"PT_V2_DUPLICATE_OR_EMPTY_RELATIVE_PATH:{rel}")
            relative_paths.add(rel)
            by_type[atype] = entry
        expected_artifact_set = required_pt_artifacts(
            BuildProfile(str(manifest["profile"]))
        )
        if set(by_type) != expected_artifact_set:
            raise ValueError(
                "PT_V2_ARTIFACT_SET_MISMATCH:"
                f"expected={sorted(expected_artifact_set)} actual={sorted(by_type)}"
            )
        missing = sorted(required_pt_artifacts(self.profile) - set(by_type))
        if missing:
            raise ValueError(f"PT_V2_REQUIRED_ARTIFACTS_MISSING:{missing}")

        allowed_visibility = {"INPUT"}
        if self.profile is not BuildProfile.INPUT_ONLY:
            allowed_visibility.add("TARGET")
        loaded: dict[str, Any] = {}
        opened: list[str] = []
        for atype in sorted(required_pt_artifacts(self.profile)):
            entry = by_type[atype]
            visibility = str(entry.get("visibility", ""))
            if visibility not in allowed_visibility:
                raise PermissionError(
                    f"PT_V2_VISIBILITY_DENIED artifact={atype} visibility={visibility}"
                )
            if atype in INPUT_ARTIFACT_TYPES:
                expected_visibility = "INPUT"
            elif atype in TARGET_ARTIFACT_TYPES:
                expected_visibility = "TARGET"
            else:  # required_pt_artifacts currently makes this unreachable.
                raise ValueError(f"PT_V2_UNKNOWN_REQUIRED_ARTIFACT_TYPE:{atype}")
            if visibility != expected_visibility:
                raise ValueError(
                    "PT_V2_ARTIFACT_TYPE_VISIBILITY_MISMATCH:"
                    f"{atype}:{visibility}:{expected_visibility}"
                )
            rel = str(entry.get("relative_path", ""))
            expected_prefix = "input/" if visibility == "INPUT" else "target/"
            if not rel.startswith(expected_prefix):
                raise ValueError(
                    "PT_V2_ARTIFACT_PATH_VISIBILITY_MISMATCH:"
                    f"{atype}:{visibility}:{rel}"
                )
            path = sample_dir / rel
            if not resolved_within(sample_dir, path) or not path.is_file():
                raise ValueError(f"PT_V2_ARTIFACT_PATH_INVALID:{rel}")
            if sha256_file(path) != str(entry.get("content_sha256", "")):
                raise ValueError(f"PT_V2_ARTIFACT_HASH_MISMATCH:{rel}")
            dependencies = [str(x) for x in entry.get("dependency_uids", [])]
            expected_dependencies = sorted(
                {
                    str(manifest["sample_uid"]),
                    str(manifest["source_snapshot_uid"]),
                    str(manifest["build_uid"]),
                }
            )
            if sorted(dependencies) != expected_dependencies:
                raise ValueError(f"PT_V2_ARTIFACT_DEPENDENCY_UID_MISMATCH:{atype}")
            expected_artifact_uid = artifact_uid(
                artifact_type=atype,
                schema_version=str(entry.get("schema_version", "")),
                producer_protocol=str(entry.get("producer_protocol", "")),
                dependency_uids=dependencies,
                content_sha256=str(entry.get("content_sha256", "")),
            )
            if str(entry.get("artifact_uid", "")) != expected_artifact_uid:
                raise ValueError(f"PT_V2_ARTIFACT_UID_MISMATCH:{atype}")
            if path.suffix == ".json":
                payload = _read_json(path)
            elif path.suffix == ".pt":
                payload = torch.load(path, map_location="cpu", weights_only=True)
            else:
                raise ValueError(f"PT_V2_UNSUPPORTED_ARTIFACT_FORMAT:{path.suffix}")
            if not isinstance(payload, dict):
                raise TypeError(f"PT_V2_ARTIFACT_NOT_MAPPING:{atype}")
            if sorted(payload) != sorted(str(x) for x in entry.get("payload_keys", [])):
                raise ValueError(f"PT_V2_ARTIFACT_PAYLOAD_KEYS_MISMATCH:{atype}")
            loaded[atype] = payload
            opened.append(rel)

        input_graph = dict(loaded["input_graph"])
        _validate_ligand_mapping(input_graph, manifest)
        _validated_canonical_seed(input_graph)
        validate_torsion_v2_payload(
            loaded["torsion_v2_topology"],
            expected_identity_uid=str(manifest["ligand_identity_uid"]),
            expected_mapping_uid=str(manifest["ligand_mapping_uid"]),
        )
        for key, value in loaded["torsion_v2_topology"].items():
            if key not in input_graph or not _payload_equal(input_graph[key], value):
                raise ValueError(
                    f"PT_V2_GRAPH_TORSION_TOPOLOGY_MISMATCH:{key}"
                )
        inputs = dict(input_graph)
        for atype in (
            "ligand_static_chemistry_input",
            "protein_atom_input",
            "protein_flex_topology_input",
            "protein_esm_input",
        ):
            _merge_input_payload(inputs, loaded[atype], owner=atype)
        ligand_count = int(torch.as_tensor(inputs["lig_atom_feat"]).shape[0])
        chemistry = loaded["ligand_static_chemistry_input"]
        for key in (
            "lig_partial_charge",
            "lig_is_hbond_donor",
            "lig_is_hbond_acceptor",
            "lig_is_aromatic",
            "lig_is_hydrophobe",
        ):
            if tuple(torch.as_tensor(chemistry[key]).shape) != (ligand_count,):
                raise ValueError(f"PT_V2_LIGAND_STATIC_CHEMISTRY_SHAPE:{key}")
        if str(chemistry["lig_static_chem_identity_uid"]) != str(
            manifest["ligand_identity_uid"]
        ) or str(chemistry["lig_static_chem_atom_order_uid"]) != str(
            manifest["ligand_atom_order_uid"]
        ):
            raise ValueError("PT_V2_LIGAND_STATIC_CHEMISTRY_IDENTITY_MISMATCH")
        validate_protein_geometry_input(
            loaded["protein_atom_input"],
            loaded["protein_flex_topology_input"],
        )
        atom_input = loaded["protein_atom_input"]
        if (
            str(atom_input["protein_residue_order_uid"])
            != str(manifest["protein_residue_order_uid"])
            or str(atom_input["protein_atom_order_uid"])
            != str(manifest["protein_atom_order_uid"])
        ):
            raise ValueError("PT_V2_PROTEIN_ORDER_UID_MANIFEST_MISMATCH")
        targets: dict[str, Any] | None = None
        if self.profile is not BuildProfile.INPUT_ONLY:
            target_graph = loaded["target_graph"]
            target_identity_contract = {
                "target_ligand_identity_uid": str(
                    manifest["ligand_identity_uid"]
                ),
                "target_ligand_atom_order_uid": str(
                    manifest["ligand_atom_order_uid"]
                ),
            }
            for key, expected in target_identity_contract.items():
                if key not in target_graph:
                    raise ValueError(
                        f"PT_V2_TARGET_IDENTITY_FIELD_MISSING:{key}"
                    )
                actual = str(target_graph[key])
                if actual != expected:
                    raise ValueError(
                        f"PT_V2_TARGET_IDENTITY_FIELD_MISMATCH:"
                        f"{key}:actual={actual}:expected={expected}"
                    )
            validate_ligand_torsion_targets(inputs, target_graph)
            targets = {}
            for atype in (
                "target_graph",
                "protein_endpoint_target",
                "alignment_target_provenance",
            ):
                _merge_target_payload(inputs, targets, loaded[atype], owner=atype)
            validate_protein_targets(
                loaded["protein_atom_input"],
                loaded["protein_flex_topology_input"],
                loaded["protein_endpoint_target"],
                loaded["alignment_target_provenance"],
            )
        meta = {
            "data_contract_version": PT_V2_CONTRACT,
            "sample_uid": manifest["sample_uid"],
            "source_snapshot_uid": manifest["source_snapshot_uid"],
            "build_uid": manifest["build_uid"],
            "raw_sample_id": manifest["raw_sample_id"],
            "profile": manifest["profile"],
            "opened_artifacts": opened,
        }
        return StrictPTV2Sample(
            complex_id=str(manifest["raw_sample_id"]),
            inputs=inputs,
            targets=targets,
            artifacts={str(key): dict(value) for key, value in loaded.items()},
            meta=meta,
            qc=dict(manifest["qc"]),
            opened_artifacts=tuple(opened),
        )


def adapt_strict_pt_v2_for_frozen_trunk(
    sample: StrictPTV2Sample,
) -> dict[str, Any]:
    """Create the explicit compatibility view consumed by the frozen Trunk.

    The strict sample keeps INPUT and TARGET disjoint.  Historical field names
    are introduced only here, never serialized into the PT V2 artifacts.
    """

    graph = dict(sample.artifacts["input_graph"])
    seed, energy = _validated_canonical_seed(graph)
    seed_aliases = {
        "sidecar_lig_atom_pos_seed": seed,
        "sidecar_atom_count": torch.tensor(seed.shape[0], dtype=torch.long),
        "sidecar_canonical_seed_valid": torch.tensor(1, dtype=torch.uint8),
        "sidecar_canonical_conf_energy": torch.tensor(energy, dtype=torch.float64),
    }
    for key, value in seed_aliases.items():
        if key in graph and not _payload_equal(graph[key], value):
            raise ValueError(f"PT_V2_FROZEN_TRUNK_INPUT_COLLISION:{key}")
        graph[key] = value
    for artifact_type in (
        "ligand_static_chemistry_input",
        "protein_atom_input",
        "protein_flex_topology_input",
        "protein_esm_input",
    ):
        for key, value in sample.artifacts[artifact_type].items():
            output_key = f"sidecar_{key}"
            if output_key in graph and not _payload_equal(graph[output_key], value):
                raise ValueError(
                    f"PT_V2_FROZEN_TRUNK_INPUT_COLLISION:{output_key}:{artifact_type}"
                )
            graph[output_key] = value
    atom_input = sample.artifacts["protein_atom_input"]
    flex_input = sample.artifacts["protein_flex_topology_input"]
    graph["sidecar_prot_atom_pos"] = atom_input["prot_atom_pos_apo"]
    graph["sidecar_prot_chi_valid"] = flex_input["prot_chi_input_valid"]
    graph["sidecar_prot_chi_axis_bonds"] = flex_input["prot_chi_axis"]
    graph["sidecar_prot_chi_dihedral_quads"] = flex_input["prot_chi_quad"]
    counts = torch.as_tensor(flex_input["prot_chi_group_ptr"], dtype=torch.long)
    counts = counts[1:] - counts[:-1]
    graph["sidecar_prot_chi_group_cid"] = torch.repeat_interleave(
        torch.arange(int(counts.numel()), dtype=torch.long), counts
    )
    if sample.targets is not None:
        # Explicit loss-only provenance for the legacy packed collator. Never
        # masquerade as a V1 schema and never stamp INPUT_ONLY samples.
        graph["sidecar_pt_v2_endpoint_contract"] = PT_V2_CONTRACT
        for key, value in sample.targets.items():
            if key in graph:
                raise ValueError(f"PT_V2_FROZEN_TRUNK_TARGET_COLLISION:{key}")
            graph[key] = value
        target_graph = sample.artifacts["target_graph"]
        graph["lig_atom_pos_crystal"] = target_graph[
            "target_lig_atom_pos_holo_apo"
        ]
        graph["lig_atom_pos_proj"] = target_graph[
            "target_lig_atom_pos_reachable_projection"
        ]
        endpoint = sample.artifacts["protein_endpoint_target"]
        provenance = sample.artifacts["alignment_target_provenance"]
        atom_keys = [
            f"{str(chain)}:{int(resseq)}:{str(icode)}:{str(name).strip()}"
            for chain, resseq, icode, name in zip(
                atom_input["prot_atom_chain"],
                torch.as_tensor(atom_input["prot_atom_resseq"]).tolist(),
                atom_input["prot_atom_icode"],
                atom_input["prot_atom_name"],
            )
        ]
        graph.update(
            {
                "sidecar_apo_res_pos": flex_input["prot_res_frame_apo_t"],
                "sidecar_holo_res_pos_aligned": endpoint["target_res_frame_t"],
                "sidecar_holo_res_valid": endpoint["target_res_frame_valid"],
                "sidecar_res_frame_valid": flex_input[
                    "prot_res_frame_input_valid"
                ],
                "sidecar_common_res_mask": (
                    torch.as_tensor(provenance["target_mapping_confidence"]) > 0
                ).to(torch.uint8),
                "sidecar_missing_residue_mask": (
                    torch.as_tensor(provenance["target_mapping_confidence"]) <= 0
                ).to(torch.uint8),
                "sidecar_res_frame_rotvec_delta": endpoint[
                    "target_res_frame_delta_rotvec"
                ],
                "sidecar_protein_atom_keys": atom_keys,
                "sidecar_protein_atom_pos_apo": atom_input["prot_atom_pos_apo"],
                "sidecar_protein_atom_res_index": atom_input[
                    "prot_atom_res_index"
                ],
                "sidecar_protein_atom_is_sidechain": atom_input[
                    "prot_atom_is_sidechain"
                ],
                "sidecar_stable_core_mask": provenance[
                    "target_stable_core_mask"
                ],
                "sidecar_stable_core_valid": provenance[
                    "target_alignment_valid"
                ],
                "sidecar_chi_apo_by_flex_chi": flex_input["prot_chi_apo_rad"],
                "sidecar_chi_holo_by_flex_chi": endpoint["target_chi_rad"],
            }
        )
        compatibility_aliases = {
            "protein_atom_pos_holo_aligned": "target_prot_atom_pos_holo_aligned",
            "protein_atom_holo_valid": "target_prot_atom_valid",
            "target_res_frame_valid_mask": "target_res_frame_valid",
            "target_res_tr_by_res": "target_res_frame_delta_trans",
            "target_res_rot_by_res": "target_res_frame_delta_rotvec",
            "target_chi_by_flex_chi": "target_chi_delta_rad",
            "chi_valid_by_flex_chi": "target_chi_valid",
            "chi_loss_weight_by_flex_chi": "target_chi_loss_weight",
        }
        for alias, canonical in compatibility_aliases.items():
            graph[f"sidecar_{alias}"] = endpoint[canonical]
    return graph


class PTV2GraphDataset(torch.utils.data.Dataset):
    """Compatibility dataset returning the current ``CacheGraph`` shape."""

    def __init__(
        self,
        root: str | Path,
        *,
        profile: BuildProfile | str = BuildProfile.INPUT_ONLY,
        legacy_packed_batch_compat: bool = False,
    ) -> None:
        self.loader = StrictPTV2Loader(root, profile=profile)
        self.legacy_packed_batch_compat = bool(legacy_packed_batch_compat)
        self.cache_root = Path(root)
        self.ids = [
            self.loader._manifest(index)[1]["raw_sample_id"]
            for index in range(len(self.loader))
        ]

    def __len__(self) -> int:
        return len(self.loader)

    def __getitem__(self, index: int) -> CacheGraph:
        from multiflowdock.data.cache_dataset import CacheGraph

        sample = self.loader.load_index(index)
        graph = adapt_strict_pt_v2_for_frozen_trunk(sample)
        if self.legacy_packed_batch_compat:
            graph = adapt_input_only_graph_for_legacy_packed_batch(graph)
        return CacheGraph(
            complex_id=sample.complex_id,
            graph=graph,
            meta=sample.meta,
            qc=sample.qc,
        )


def adapt_input_only_graph_for_legacy_packed_batch(
    graph: Mapping[str, Any],
) -> dict[str, Any]:
    """Explicitly add non-target placeholders required by the legacy batch API.

    The strict loader never calls this function.  Callers opting into a legacy
    model interface can use it while retaining an unambiguous zero validity
    marker.
    """

    out = dict(graph)
    if "lig_atom_pos_proj" in out or "lig_atom_pos_crystal" in out:
        raise ValueError("PT_V2_LEGACY_ADAPTER_WOULD_OVERWRITE_TARGET_KEYS")
    seed = out["lig_atom_pos_seed"]
    out["lig_atom_pos_proj"] = seed.clone() if torch.is_tensor(seed) else seed
    out["lig_atom_pos_crystal"] = (
        seed.clone() if torch.is_tensor(seed) else seed
    )
    out["v2_target_placeholder_mask"] = torch.tensor(0, dtype=torch.uint8)
    out["v2_target_placeholder_semantics"] = (
        "EXPLICIT_LEGACY_PACKEDBATCH_ADAPTER_NOT_A_TARGET"
    )
    return out
