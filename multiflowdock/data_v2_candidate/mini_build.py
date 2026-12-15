from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .chemistry import identity_graph_from_mol, parse_ligand_identity, read_sdf_first
from .contracts import candidate_registry
from .identity import (
    build_uid,
    canonical_json_bytes,
    canonical_tree_hash,
    runtime_versions,
    sample_uid,
    sha256_bytes,
    sha256_file,
    source_snapshot_uid,
)
from .loader import InputCompatibilityAdapter, LoadMode, StrictV2Loader
from .publish import ArtifactPayload, publish_sample_atomic


def build_fixture_sample(
    *,
    raw_ligand_sdf: str | Path,
    output_root: str | Path,
    dataset: str = "synthetic",
    release: str = "fixture-v1",
    raw_sample_id: str = "sample-001",
    component_identity: str = "fixture-component",
) -> dict[str, Any]:
    ligand = Path(raw_ligand_sdf)
    parser_result, identity_mol = parse_ligand_identity(ligand)
    if identity_mol is None:
        raise RuntimeError(f"fixture ligand parse failed: {parser_result}")
    suid = sample_uid(
        dataset=dataset,
        release=release,
        raw_sample_id=raw_sample_id,
        component_identity=component_identity,
    )
    source_sha = sha256_file(ligand)
    ssuid = source_snapshot_uid(
        sample_uid_value=suid,
        sources=[{"role": "ligand_identity_source", "content_sha256": source_sha}],
    )
    manifest_payload = {
        "dataset": dataset,
        "release": release,
        "raw_sample_id": raw_sample_id,
        "component_identity": component_identity,
        "sample_uid": suid,
        "source_snapshot_uid": ssuid,
        "source_sha256": source_sha,
    }
    manifest_sha = sha256_bytes(canonical_json_bytes(manifest_payload))
    buid = build_uid(
        manifest_sha256=manifest_sha,
        protocol_bundle={"mini_build": "data-v2-candidate-mini-build-v1"},
        software_versions=runtime_versions(),
        build_parameters={"artifact_format": "canonical-json", "target_fixture": True},
    )
    graph = identity_graph_from_mol(identity_mol)
    graph.pop("identity_graph_status", None)
    graph["identity_graph_status"] = "IDENTITY_ONLY_NO_TARGET_READ"
    source_meta = {
        "sample_uid": suid,
        "source_snapshot_uid": ssuid,
        "dataset": dataset,
        "release": release,
    }
    target_mol = read_sdf_first(ligand, sanitize=False, remove_hs=False)
    coords: list[list[float]] = []
    if target_mol is not None and target_mol.GetNumConformers() > 0:
        conf = target_mol.GetConformer()
        coords = [
            [float(conf.GetAtomPosition(i).x), float(conf.GetAtomPosition(i).y), float(conf.GetAtomPosition(i).z)]
            for i, atom in enumerate(target_mol.GetAtoms())
            if atom.GetAtomicNum() > 1
        ]
    target = {
        "lig_atom_pos_target": coords,
        "target_status": "SYNTHETIC_FIXTURE_ONLY_NOT_PRODUCTION_TARGET",
    }
    final = publish_sample_atomic(
        root=output_root,
        sample_uid=suid,
        source_snapshot_uid=ssuid,
        build_uid=buid,
        registry=candidate_registry(),
        artifacts=[
            ArtifactPayload("identity_graph", graph),
            ArtifactPayload("source_metadata", source_meta),
            ArtifactPayload("geometry_target_fixture", target),
        ],
    )
    return {
        "sample_dir": str(final),
        "sample_uid": suid,
        "source_snapshot_uid": ssuid,
        "build_uid": buid,
        "tree_hash": canonical_tree_hash(output_root),
    }


def verify_input_only_after_target_deletion(root: str | Path) -> dict[str, Any]:
    root_p = Path(root)
    for target_dir in root_p.glob("samples/*/target"):
        if target_dir.is_dir():
            import shutil

            shutil.rmtree(target_dir)
    loader = StrictV2Loader(root=root_p, registry=candidate_registry(), mode=LoadMode.INPUT_ONLY)
    sample = loader.load_index(0)
    adapted = InputCompatibilityAdapter()(sample)
    return {
        "sample_uid": sample.sample_uid,
        "input_key_count": len(adapted),
        "target_key_count": len(sample.targets),
        "adapter_integration_status": InputCompatibilityAdapter.integration_status,
    }

