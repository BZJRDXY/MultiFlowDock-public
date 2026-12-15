from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from multiflowdock.data_v2 import loader as loader_module
from multiflowdock.data_v2.pt_schema_v2 import (
    LIGAND_TORSION_TARGET_PROTOCOL, PROTEIN_GEOMETRY_INPUT_PROTOCOL,
    PROTEIN_ENDPOINT_TARGET_PROTOCOL,
)
from multiflowdock.chemistry.protein_bonds import PROTEIN_BOND_PROTOCOL
from multiflowdock.chemistry.torsion_v2.schema import sha256_json
from multiflowdock.data_v2.contracts import (
    INPUT_ARTIFACT_TYPES,
    PT_V2_CONTRACT,
    TARGET_ARTIFACT_TYPES,
    BuildProfile,
)
from multiflowdock.data_v2_candidate.identity import (
    artifact_uid,
    build_uid as make_build_uid,
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
)


def _write_manifest(path: Path, payload: dict) -> None:
    path.write_bytes(canonical_json_bytes(payload))


def _mapping_uid() -> str:
    return sha256_json({
        "identity_uid": "identity", "atom_order_uid": "atom-order",
        "canonical_to_source": [1, 0], "source_atom_count": 2,
    })


def _build_minimal_pt_root(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "pt_v2"
    sample_dir = root / "samples" / "sample1"
    sample_dir.mkdir(parents=True)
    sample_uid = "sample:sha256:" + "1" * 64
    source_uid = "source:sha256:" + "2" * 64
    build_uid = "build:sha256:" + "3" * 64
    dependencies = [sample_uid, source_uid, build_uid]
    artifact_types = sorted(INPUT_ARTIFACT_TYPES | TARGET_ARTIFACT_TYPES)
    entries = []
    for atype in artifact_types:
        visibility = "INPUT" if atype in INPUT_ARTIFACT_TYPES else "TARGET"
        rel = f"{visibility.lower()}/{atype}.pt"
        path = sample_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if atype == "input_graph":
            payload = {
                "lig_atom_pos_seed": torch.tensor([[0.3, 0.2, 0.1], [1.4, -0.1, 0.5]]),
                "lig_atom_feat": torch.zeros((2, 4)),
                "canonical_seed_uid": "seed-fixture",
                "canonical_seed_protocol_signature": "seed-protocol-fixture",
                "canonical_seed_energy": -2.5,
                "canonical_seed_optimizer_status": 0,
                "canonical_seed_optimizer_converged": True,
                "canonical_seed_force_field": "MMFF94s",
                "canonical_seed_embedding_strategy": "ETKDGv3",
                "canonical_seed_semantics": "LOWEST_FINITE_ENERGY_PREFER_CONVERGED_AFTER_BOUNDED_REFINEMENT_UNDER_PINNED_PROTOCOL",
                "ligand_identity_uid": "identity",
                "ligand_atom_order_uid": "atom-order",
                "ligand_mapping_uid": _mapping_uid(),
                "ligand_canonical_heavy_to_artifact_atom": torch.tensor([1, 0]),
                "ligand_artifact_to_canonical_heavy_atom": torch.tensor([1, 0]),
                "ligand_artifact_atom_count": 2,
                "prot_res_feat": torch.zeros((1, 4)),
                "prot_res_pos": torch.zeros((1, 3)),
                "anchor_feat": torch.zeros((1, 4)),
                "anchor_pos": torch.zeros((1, 3)),
                "lig_bond_edge_index": torch.tensor([[0, 1], [1, 0]]),
                "lig_bond_edge_attr": torch.zeros((2, 4)),
                "prot_res_edge_index": torch.zeros((2, 0), dtype=torch.long),
                "prot_res_edge_attr": torch.zeros((0, 4)),
                "prot_res_edge_type": torch.zeros((0,), dtype=torch.long),
                "edge_anchor_res_index": torch.tensor([[0], [0]]),
                "edge_anchor_res_weight": torch.ones((1,)),
                "rotatable_bonds": torch.zeros((0, 2), dtype=torch.long),
                "protein_residue_order_uid": "res-order",
                "protein_atom_order_uid": "protein-atom-order",
                "torsion_v2_schema": "fixture-v1",
                "torsion_v2_dihedral_quads": torch.zeros((0, 4), dtype=torch.long),
                "torsion_v2_action_valid_mask": torch.zeros((0,), dtype=torch.bool),
            }
        elif atype == "torsion_v2_topology":
            payload = {
                "torsion_v2_schema": "fixture-v1",
                "torsion_v2_dihedral_quads": torch.zeros((0, 4), dtype=torch.long),
                "torsion_v2_action_valid_mask": torch.zeros((0,), dtype=torch.bool),
            }
        elif atype == "target_graph":
            payload = {
                "target_ligand_identity_uid": "identity",
                "target_ligand_atom_order_uid": "atom-order",
                "target_lig_atom_pos_holo_apo": torch.zeros((2, 3)),
                "target_lig_atom_valid": torch.ones((2,), dtype=torch.uint8),
                "target_lig_atom_pos_reachable_projection": torch.zeros((2, 3)),
                "ligand_torsion_target_protocol": LIGAND_TORSION_TARGET_PROTOCOL,
                "target_lig_torsion_semantics": "MEASURED_HOLO_MINUS_SEED_NOT_OPTIMIZED_PROJECTION",
                "target_lig_torsion_delta_rad": torch.zeros((0,)),
                "target_lig_torsion_valid": torch.zeros((0,), dtype=torch.uint8),
                "torsion_v2_reachability": {
                    "seed_geometry_valid_mask": [], "target_geometry_valid_mask": [],
                    "target_delta_rad": [],
                },
            }
        elif atype == "ligand_static_chemistry_input":
            payload = {
                "lig_static_chem_protocol": "fixture",
                "lig_static_chem_protocol_uid": "fixture",
                "lig_static_chem_identity_uid": "identity",
                "lig_static_chem_atom_order_uid": "atom-order",
                "lig_partial_charge": torch.zeros((2,)),
                "lig_is_hbond_donor": torch.zeros((2,), dtype=torch.uint8),
                "lig_is_hbond_acceptor": torch.zeros((2,), dtype=torch.uint8),
                "lig_is_aromatic": torch.zeros((2,), dtype=torch.uint8),
                "lig_is_hydrophobe": torch.zeros((2,), dtype=torch.uint8),
            }
        elif atype == "protein_atom_input":
            payload = {
                "prot_atom_bond_protocol": PROTEIN_BOND_PROTOCOL,
                "prot_atom_bond_index": torch.tensor([[0, 1], [1, 2]]),
                "prot_atom_bond_source": ["residue_template", "residue_template"],
                "prot_res_ids": ["A:1:_:ALA"],
                "protein_residue_order_uid": "res-order",
                "protein_atom_order_uid": "protein-atom-order",
                "prot_atom_pos_apo": torch.tensor([[0., 1., 0.], [0., 0., 0.], [1., 0., 0.]]),
                "prot_atom_name": ["N", "CA", "C"],
                "prot_atom_chain": ["A", "A", "A"],
                "prot_atom_resseq": torch.tensor([1, 1, 1]),
                "prot_atom_icode": ["_", "_", "_"],
                "prot_atom_resname": ["ALA", "ALA", "ALA"],
                "prot_atom_res_index": torch.tensor([0, 0, 0]),
                "prot_observed_segment_id": torch.tensor([0]),
                "prot_peptide_res_pair_index": torch.zeros((2, 0), dtype=torch.long),
                "prot_peptide_atom_pair_index": torch.zeros((2, 0), dtype=torch.long),
                "prot_chain_break_after": torch.ones((1,), dtype=torch.uint8),
                "prot_res_is_modified": torch.zeros((1,), dtype=torch.uint8),
                "prot_res_is_disulfide": torch.zeros((1,), dtype=torch.uint8),
                "prot_res_has_covalent_crosslink": torch.zeros((1,), dtype=torch.uint8),
            }
        elif atype == "protein_flex_topology_input":
            payload = {
                "protein_geometry_input_protocol": PROTEIN_GEOMETRY_INPUT_PROTOCOL,
                "prot_res_ids": ["A:1:_:ALA"],
                "protein_residue_order_uid": "res-order",
                "protein_atom_order_uid": "protein-atom-order",
                "prot_res_frame_apo_R": torch.eye(3).reshape(1, 3, 3),
                "prot_res_frame_apo_t": torch.zeros((1, 3)),
                "prot_res_frame_input_valid": torch.ones((1,), dtype=torch.uint8),
                "prot_res_frame_action_valid": torch.ones((1,), dtype=torch.uint8),
                "prot_chi_res_index": torch.zeros((0,), dtype=torch.long),
                "prot_chi_order": torch.zeros((0,), dtype=torch.long),
                "prot_chi_quad": torch.zeros((0, 4), dtype=torch.long),
                "prot_chi_axis": torch.zeros((0, 2), dtype=torch.long),
                "prot_chi_group_ptr": torch.zeros((1,), dtype=torch.long),
                "prot_chi_group_index": torch.zeros((0,), dtype=torch.long),
                "prot_chi_apo_rad": torch.zeros((0,)),
                "prot_chi_period_rad": torch.zeros((0,)),
                "prot_chi_symmetry_class": torch.zeros((0,), dtype=torch.long),
                "prot_chi_input_valid": torch.zeros((0,), dtype=torch.uint8),
                "prot_chi_action_valid": torch.zeros((0,), dtype=torch.uint8),
            }
        elif atype == "protein_endpoint_target":
            payload = {
                "protein_endpoint_target_protocol": PROTEIN_ENDPOINT_TARGET_PROTOCOL,
                "protein_residue_order_uid": "res-order",
                "protein_atom_order_uid": "protein-atom-order",
                "target_prot_atom_pos_holo_aligned": torch.zeros((3, 3)),
                "target_prot_atom_valid": torch.ones((3,), dtype=torch.uint8),
                "target_res_frame_R": torch.eye(3).reshape(1, 3, 3),
                "target_res_frame_t": torch.zeros((1, 3)),
                "target_res_frame_delta_trans": torch.zeros((1, 3)),
                "target_res_frame_delta_rotvec": torch.zeros((1, 3)),
                "target_res_frame_valid": torch.ones((1,), dtype=torch.uint8),
                "target_res_frame_loss_weight": torch.ones((1,)),
                "target_chi_rad": torch.zeros((0,)),
                "target_chi_delta_rad": torch.zeros((0,)),
                "target_chi_valid": torch.zeros((0,), dtype=torch.uint8),
                "target_chi_loss_weight": torch.zeros((0,)),
            }
        elif atype == "alignment_target_provenance":
            payload = {
                "target_alignment_R": torch.eye(3),
                "target_alignment_t": torch.zeros((3,)),
                "alignment_visibility": "TARGET_ONLY_ALIGNMENT_GAUGE",
            }
        else:
            # Real input sidecars own artifact-specific schema/version keys.
            # A shared generic ``schema`` key would deliberately violate the
            # strict merge ownership contract before this test reaches its
            # input-only visibility assertion.
            payload = {f"{atype}_schema": atype}
        torch.save(payload, path)
        digest = sha256_file(path)
        schema = f"{atype}-test-v1"
        producer = "pt-v2-loader-contract-test"
        entries.append(
            {
                "artifact_type": atype,
                "schema_version": schema,
                "producer_protocol": producer,
                "relative_path": rel,
                "visibility": visibility,
                "content_sha256": digest,
                "dependency_uids": dependencies,
                "payload_keys": list(payload),
                "artifact_uid": artifact_uid(
                    artifact_type=atype,
                    schema_version=schema,
                    producer_protocol=producer,
                    dependency_uids=dependencies,
                    content_sha256=digest,
                ),
            }
        )
    manifest = {
        "contract_version": PT_V2_CONTRACT,
        "sample_uid": sample_uid,
        "source_snapshot_uid": source_uid,
        "build_uid": build_uid,
        "raw_sample_id": "sample1",
        "sample_directory": "sample1",
        "profile": BuildProfile.GENERATOR_TRAINING.value,
        "ligand_identity_uid": "identity",
        "ligand_mapping_uid": _mapping_uid(),
        "ligand_atom_order_uid": "atom-order",
        "protein_residue_order_uid": "res-order",
        "protein_atom_order_uid": "protein-atom-order",
        "artifacts": entries,
        "qc": {},
    }
    manifest_path = sample_dir / "artifact_manifest.json"
    _write_manifest(manifest_path, manifest)
    sample_rows = [
        {
            "sample_uid": sample_uid,
            "build_uid": build_uid,
            "raw_sample_id": "sample1",
            "sample_directory": "sample1",
            "sample_manifest_sha256": sha256_file(manifest_path),
        }
    ]
    sample_index_sha256 = sha256_bytes(canonical_json_bytes(sample_rows))
    aidocking_root_build_uid = "build:sha256:" + "4" * 64
    esm_model_sha256 = "5" * 64
    esm_protocol = {"backend": "fixture"}
    root_protocol_bundle = {
        "pt": PT_V2_CONTRACT,
        "aidocking_root_build_uid": aidocking_root_build_uid,
    }
    root_software_versions = {"fixture": "1"}
    root_build_parameters = {
        "profile": BuildProfile.GENERATOR_TRAINING.value,
        "selection_limit": 0,
        "n_selected": 1,
        "esm_model_sha256": esm_model_sha256,
        "esm_protocol": esm_protocol,
    }
    root_manifest = {
        "contract_version": PT_V2_CONTRACT,
        "profile": BuildProfile.GENERATOR_TRAINING.value,
        "n_published": 1,
        "selection_limit": 0,
        "esm_model_sha256": esm_model_sha256,
        "esm_protocol": esm_protocol,
        "aidocking_root_build_uid": aidocking_root_build_uid,
        "samples": sample_rows,
        "sample_manifest_sha256": sample_index_sha256,
        "root_protocol_bundle": root_protocol_bundle,
        "root_software_versions": root_software_versions,
        "root_build_parameters": root_build_parameters,
        "root_build_uid": make_build_uid(
            manifest_sha256=sample_index_sha256,
            protocol_bundle=root_protocol_bundle,
            software_versions=root_software_versions,
            build_parameters=root_build_parameters,
        ),
    }
    _write_manifest(root / "root_manifest.json", root_manifest)
    return root, manifest_path


def _rebind_root_manifest(root: Path, sample_manifest: Path) -> None:
    root_path = root / "root_manifest.json"
    root_manifest = json.loads(root_path.read_text(encoding="utf-8"))
    root_manifest["samples"][0]["sample_manifest_sha256"] = sha256_file(
        sample_manifest
    )
    root_manifest["sample_manifest_sha256"] = sha256_bytes(
        canonical_json_bytes(root_manifest["samples"])
    )
    root_manifest["root_build_uid"] = make_build_uid(
        manifest_sha256=root_manifest["sample_manifest_sha256"],
        protocol_bundle=root_manifest["root_protocol_bundle"],
        software_versions=root_manifest["root_software_versions"],
        build_parameters=root_manifest["root_build_parameters"],
    )
    _write_manifest(root_path, root_manifest)


def test_input_only_is_pure_and_does_not_open_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _build_minimal_pt_root(tmp_path)
    monkeypatch.setattr(
        loader_module,
        "validate_torsion_v2_payload",
        lambda *args, **kwargs: None,
    )
    loader = loader_module.StrictPTV2Loader(
        root, profile=BuildProfile.INPUT_ONLY
    )
    sample = loader.load_index(0)
    assert not any(path.startswith("target/") for path in sample.opened_artifacts)
    assert sample.targets is None
    assert "target_lig_atom_pos_holo_apo" not in sample.inputs


def test_physical_sample_directory_is_bound_to_raw_sample_id(
    tmp_path: Path,
) -> None:
    root, _ = _build_minimal_pt_root(tmp_path)
    original = root / "samples" / "sample1"
    original.rename(root / "samples" / ("a" * 64))
    with pytest.raises(ValueError, match="SAMPLE_DIRECTORY_NAME_MISMATCH"):
        loader_module.StrictPTV2Loader(
            root, profile=BuildProfile.INPUT_ONLY
        )


def test_unknown_artifact_type_is_rejected_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, manifest_path = _build_minimal_pt_root(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts"][0]["artifact_type"] = "unknown_payload"
    _write_manifest(manifest_path, manifest)
    _rebind_root_manifest(root, manifest_path)
    monkeypatch.setattr(
        loader_module,
        "validate_torsion_v2_payload",
        lambda *args, **kwargs: None,
    )
    loader = loader_module.StrictPTV2Loader(
        root, profile=BuildProfile.INPUT_ONLY
    )
    with pytest.raises(ValueError, match="UNKNOWN_ARTIFACT_TYPE"):
        loader.load_index(0)


def test_supervised_target_identity_is_disjoint_and_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _build_minimal_pt_root(tmp_path)
    monkeypatch.setattr(
        loader_module,
        "validate_torsion_v2_payload",
        lambda *args, **kwargs: None,
    )
    loader = loader_module.StrictPTV2Loader(
        root, profile=BuildProfile.GENERATOR_TRAINING
    )
    sample = loader.load_index(0)
    assert sample.inputs["ligand_identity_uid"] == "identity"
    assert sample.targets is not None
    assert sample.targets["target_ligand_identity_uid"] == "identity"
    assert sample.targets["target_ligand_atom_order_uid"] == "atom-order"
    assert set(sample.inputs).isdisjoint(sample.targets)
    for key in ("protein_residue_order_uid", "protein_atom_order_uid"):
        assert sample.inputs[key] == sample.artifacts["protein_endpoint_target"][key]
        assert key not in sample.targets


def _replace_input_fields(
    root: Path, manifest_path: Path, updates: dict, *, artifact_type: str = "input_graph",
) -> None:
    """Rehash a corrupted artifact so tests exercise semantics, not hash rejection."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = next(x for x in manifest["artifacts"] if x["artifact_type"] == artifact_type)
    path = manifest_path.parent / entry["relative_path"]
    graph = torch.load(path, weights_only=True)
    graph.update(updates)
    torch.save(graph, path)
    entry["content_sha256"] = sha256_file(path)
    entry["payload_keys"] = list(graph)
    entry["artifact_uid"] = artifact_uid(
        artifact_type=entry["artifact_type"], schema_version=entry["schema_version"],
        producer_protocol=entry["producer_protocol"], dependency_uids=entry["dependency_uids"],
        content_sha256=entry["content_sha256"],
    )
    _write_manifest(manifest_path, manifest)
    _rebind_root_manifest(root, manifest_path)


@pytest.mark.parametrize("key,value,reason", [
    ("protein_residue_order_uid", "wrong", "SHARED_INPUT_TARGET_CONTRACT_MISMATCH"),
    ("protein_atom_order_uid", "wrong", "SHARED_INPUT_TARGET_CONTRACT_MISMATCH"),
    ("protein_residue_order_uid", "", "SHARED_INPUT_TARGET_CONTRACT_MISMATCH"),
    ("protein_atom_order_uid", None, "SHARED_INPUT_TARGET_CONTRACT_MISMATCH"),
    ("ligand_identity_uid", "identity", "INPUT_TARGET_KEY_COLLISION"),
    ("prot_res_pos", torch.zeros((1, 3)), "INPUT_TARGET_KEY_COLLISION"),
])
def test_endpoint_shared_metadata_is_narrow_and_fail_closed(
    tmp_path, monkeypatch, key, value, reason,
):
    root, manifest = _build_minimal_pt_root(tmp_path)
    _replace_input_fields(
        root, manifest, {key: value}, artifact_type="protein_endpoint_target",
    )
    monkeypatch.setattr(loader_module, "validate_torsion_v2_payload", lambda *a, **kw: None)
    with pytest.raises(ValueError, match=f"PT_V2_{reason}:{key}"):
        loader_module.StrictPTV2Loader(
            root, profile=BuildProfile.GENERATOR_TRAINING,
        ).load_index(0)


@pytest.mark.parametrize("updates,reason", [
    ({"ligand_artifact_atom_count": 3}, "ATOM_COUNT"),
    ({"ligand_artifact_atom_count": 2.0}, "ATOM_COUNT"),
    ({"ligand_canonical_heavy_to_artifact_atom": torch.tensor([1])}, "SHAPE_OR_DTYPE"),
    ({"ligand_canonical_heavy_to_artifact_atom": torch.tensor([1., 0.])}, "SHAPE_OR_DTYPE"),
    ({"ligand_artifact_to_canonical_heavy_atom": torch.tensor([0, 0])}, "NOT_PERMUTATION"),
    ({"ligand_artifact_to_canonical_heavy_atom": torch.tensor([2, 0])}, "NOT_PERMUTATION"),
    ({"ligand_artifact_to_canonical_heavy_atom": torch.tensor([-1, 0])}, "NOT_PERMUTATION"),
    ({"ligand_artifact_to_canonical_heavy_atom": torch.tensor([0, 1])}, "INVERSE_MISMATCH"),
    ({"ligand_identity_uid": "other"}, "MANIFEST_UID_MISMATCH"),
    ({"ligand_atom_order_uid": "other"}, "MANIFEST_UID_MISMATCH"),
    ({"ligand_mapping_uid": "other"}, "MANIFEST_UID_MISMATCH"),
    ({"ligand_canonical_heavy_to_artifact_atom": torch.tensor([0, 1]),
      "ligand_artifact_to_canonical_heavy_atom": torch.tensor([0, 1])}, "UID_CONTENT_MISMATCH"),
])
def test_ligand_mapping_fail_closed_after_hash_verification(tmp_path, updates, reason):
    root, manifest = _build_minimal_pt_root(tmp_path)
    _replace_input_fields(root, manifest, updates)
    with pytest.raises(ValueError, match="PT_V2_LIGAND_MAPPING_.*" + reason):
        loader_module.StrictPTV2Loader(root, profile=BuildProfile.INPUT_ONLY).load_index(0)


@pytest.mark.parametrize("updates,reason", [
    ({"lig_atom_pos_seed": torch.zeros((1, 3))}, "SHAPE_OR_DTYPE"),
    ({"lig_atom_pos_seed": torch.zeros((2, 3), dtype=torch.long)}, "SHAPE_OR_DTYPE"),
    ({"lig_atom_pos_seed": torch.full((2, 3), float("nan"))}, "NONFINITE"),
    ({"canonical_seed_energy": float("nan")}, "ENERGY_INVALID"),
    ({"canonical_seed_optimizer_status": -1}, "OPTIMIZER_STATUS_INVALID"),
    ({"canonical_seed_optimizer_converged": "no"}, "CONVERGENCE_PROVENANCE_INVALID"),
    ({"canonical_seed_uid": ""}, "PROVENANCE_MISSING"),
    ({"canonical_seed_protocol_signature": None}, "PROVENANCE_MISSING"),
    ({"canonical_seed_embedding_strategy": ""}, "PROVENANCE_MISSING"),
    ({"canonical_seed_semantics": "unverified"}, "SEMANTICS_MISMATCH"),
])
def test_seed_fail_closed_before_compatibility_valid_flag(tmp_path, updates, reason):
    root, manifest = _build_minimal_pt_root(tmp_path)
    _replace_input_fields(root, manifest, updates)
    with pytest.raises(ValueError, match="PT_V2_CANONICAL_SEED_" + reason):
        loader_module.StrictPTV2Loader(root, profile=BuildProfile.INPUT_ONLY).load_index(0)


def test_finite_nonconverged_seed_is_accepted_with_explicit_provenance(
    tmp_path, monkeypatch
) -> None:
    root, manifest = _build_minimal_pt_root(tmp_path)
    _replace_input_fields(
        root,
        manifest,
        {
            "canonical_seed_optimizer_converged": False,
            "canonical_seed_optimizer_status": 1,
        },
    )
    monkeypatch.setattr(
        loader_module, "validate_torsion_v2_payload", lambda *a, **kw: None
    )
    sample = loader_module.StrictPTV2Loader(
        root, profile=BuildProfile.INPUT_ONLY
    ).load_index(0)
    seed, energy = loader_module._validated_canonical_seed(
        sample.artifacts["input_graph"]
    )
    assert tuple(seed.shape) == (2, 3)
    assert energy == pytest.approx(-2.5)


def test_input_seed_reaches_packed_static_inputs_without_targets(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from multiflowdock.data.cache_dataset import CacheGraph
    from multiflowdock.data.collate import collate_packed
    from multiflowdock.data.static_trunk_features import build_static_trunk_forward_inputs

    root, _ = _build_minimal_pt_root(tmp_path)
    # Only topology validation is stubbed: fixture has no actual ligand torsions.
    monkeypatch.setattr(loader_module, "validate_torsion_v2_payload", lambda *a, **kw: None)
    sample = loader_module.StrictPTV2Loader(root, profile=BuildProfile.INPUT_ONLY).load_index(0)
    graph = loader_module.adapt_strict_pt_v2_for_frozen_trunk(sample)
    assert "sidecar_lig_atom_pos_seed" not in sample.artifacts["input_graph"]
    assert "sidecar_canonical_pool_index" not in graph
    assert not any(key.startswith("target_") for key in graph)
    graph = loader_module.adapt_input_only_graph_for_legacy_packed_batch(graph)
    item = CacheGraph(complex_id="sample1", graph=graph, meta=sample.meta, qc=sample.qc)
    batch = collate_packed([item])
    assert batch.static_lig_atom_seed_valid.tolist() == [1]
    assert batch.static_lig_atom_seed_energy.tolist() == [-2.5]
    assert torch.equal(batch.static_lig_atom_pos_seed, graph["lig_atom_pos_seed"])
    static = build_static_trunk_forward_inputs(
        batch, device=torch.device("cpu"), cfg=SimpleNamespace(
            static_ligand_seed_source="rdkit_min_energy_sidecar",
        ),
    )
    assert torch.equal(static.lig_atom_pos_seed, graph["lig_atom_pos_seed"])
