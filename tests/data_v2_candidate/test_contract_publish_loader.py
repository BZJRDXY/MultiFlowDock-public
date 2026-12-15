import json
import shutil
from pathlib import Path

import pytest

from multiflowdock.data_v2_candidate.contracts import (
    ArtifactRegistry,
    ArtifactSpec,
    ArtifactVisibility,
    candidate_registry,
)
from multiflowdock.data_v2_candidate.errors import (
    ArtifactIntegrityError,
    ContractError,
    ProtectedKeyCollisionError,
)
from multiflowdock.data_v2_candidate.identity import (
    artifact_uid,
    build_uid,
    canonical_tree_hash,
    sample_uid,
    source_snapshot_uid,
)
from multiflowdock.data_v2_candidate.loader import (
    InputCompatibilityAdapter,
    LoadedV2Sample,
    LoadMode,
    StrictV2Loader,
)
from multiflowdock.data_v2_candidate.mini_build import build_fixture_sample


def test_four_uid_layers_are_distinct():
    s = sample_uid(dataset="d", release="r", raw_sample_id="x", component_identity="c")
    ss = source_snapshot_uid(
        sample_uid_value=s,
        sources=[{"role": "apo", "content_sha256": "a" * 64}],
    )
    b = build_uid(
        manifest_sha256="b" * 64,
        protocol_bundle={"p": "1"},
        software_versions={"python": "3"},
        build_parameters={"x": 1},
    )
    a = artifact_uid(
        artifact_type="x",
        schema_version="1",
        producer_protocol="p",
        dependency_uids=[s, ss, b],
        content_sha256="c" * 64,
    )
    assert len({s, ss, a, b}) == 4
    assert s.startswith("sample:")
    assert ss.startswith("source_snapshot:")
    assert a.startswith("artifact:")
    assert b.startswith("build:")


def test_protected_key_collision_rejected():
    r = ArtifactRegistry()
    r.register(
        ArtifactSpec(
            artifact_type="a",
            schema_version="1",
            visibility=ArtifactVisibility.INPUT,
            producer_protocol="p",
            required_keys=frozenset({"x"}),
            protected_keys=frozenset({"x"}),
        )
    )
    with pytest.raises(ProtectedKeyCollisionError):
        r.register(
            ArtifactSpec(
                artifact_type="b",
                schema_version="1",
                visibility=ArtifactVisibility.TARGET,
                producer_protocol="p",
                required_keys=frozenset({"x"}),
                protected_keys=frozenset({"x"}),
            )
        )


def test_deterministic_build_and_input_only_after_target_delete(tmp_path, authoritative_fixture):
    root1 = tmp_path / "build1"
    root2 = tmp_path / "build2"
    r1 = build_fixture_sample(raw_ligand_sdf=authoritative_fixture["sdf"], output_root=root1)
    r2 = build_fixture_sample(raw_ligand_sdf=authoritative_fixture["sdf"], output_root=root2)
    assert r1["tree_hash"] == r2["tree_hash"]
    assert canonical_tree_hash(root1) == canonical_tree_hash(root2)

    sample_dir = next((root1 / "samples").iterdir())
    assert (sample_dir / "artifact_manifest.json").is_file()
    shutil.rmtree(sample_dir / "target")
    loader = StrictV2Loader(root=root1, registry=candidate_registry(), mode=LoadMode.INPUT_ONLY)
    sample = loader.load_index(0)
    assert sample.targets == {}
    adapted = InputCompatibilityAdapter()(sample)
    assert "lig_atom_atomic_num" in adapted
    assert InputCompatibilityAdapter.integration_status.startswith("UNRESOLVED")

    training_loader = StrictV2Loader(root=root1, registry=candidate_registry(), mode=LoadMode.TRAINING)
    with pytest.raises(FileNotFoundError):
        training_loader.load_index(0)


def test_manifest_visibility_and_typed_collate(tmp_path, authoritative_fixture):
    from multiflowdock.data_v2_candidate.collate import collate_orchestrated

    root = tmp_path / "build"
    build_fixture_sample(raw_ligand_sdf=authoritative_fixture["sdf"], output_root=root)
    # A directory without the final manifest is not visible to the strict loader.
    hidden = root / "samples" / "unpublished"
    (hidden / "input").mkdir(parents=True)
    (hidden / "input" / "identity_graph.json").write_text("{}", encoding="utf-8")

    training_loader = StrictV2Loader(
        root=root, registry=candidate_registry(), mode=LoadMode.TRAINING
    )
    assert len(training_loader) == 1
    sample = training_loader.load_index(0)
    registry = candidate_registry()
    batch = collate_orchestrated(
        [sample], mode=LoadMode.TRAINING, registry=registry
    )
    assert "lig_atom_atomic_num" in batch["inputs"]
    assert "lig_atom_pos_target" in batch["targets"]

    input_loader = StrictV2Loader(
        root=root, registry=candidate_registry(), mode=LoadMode.INPUT_ONLY
    )
    input_sample = input_loader.load_index(0)
    input_batch = collate_orchestrated(
        [input_sample], mode=LoadMode.INPUT_ONLY, registry=registry
    )
    assert "lig_atom_atomic_num" in input_batch["inputs"]
    assert input_batch["targets"] == {}


def test_candidate_publisher_refuses_overwrite(tmp_path, authoritative_fixture):
    from multiflowdock.data_v2_candidate.publish import ArtifactPayload, publish_sample_atomic

    root = tmp_path / "build"
    result = build_fixture_sample(
        raw_ligand_sdf=authoritative_fixture["sdf"], output_root=root
    )
    loader = StrictV2Loader(root=root, registry=candidate_registry(), mode=LoadMode.TRAINING)
    sample = loader.load_index(0)
    with pytest.raises(ContractError):
        publish_sample_atomic(
            root=root,
            sample_uid=sample.sample_uid,
            source_snapshot_uid=sample.source_snapshot_uid,
            build_uid=sample.build_uid,
            registry=candidate_registry(),
            artifacts=[
                ArtifactPayload(
                    "source_metadata",
                    {
                        "sample_uid": sample.sample_uid,
                        "source_snapshot_uid": sample.source_snapshot_uid,
                    },
                )
            ],
            overwrite=True,
        )


def test_training_rejects_manifest_without_required_target(
    tmp_path, authoritative_fixture
):
    root = tmp_path / "build"
    build_fixture_sample(
        raw_ligand_sdf=authoritative_fixture["sdf"], output_root=root
    )
    sample_dir = next((root / "samples").iterdir())
    manifest_path = sample_dir / "artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts"] = [
        entry
        for entry in manifest["artifacts"]
        if entry["artifact_type"] != "geometry_target_fixture"
    ]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    loader = StrictV2Loader(
        root=root, registry=candidate_registry(), mode=LoadMode.TRAINING
    )
    with pytest.raises(ContractError, match="required artifact"):
        loader.load_index(0)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", "tampered-schema"),
        ("producer_protocol", "tampered-protocol"),
        ("payload_keys", ["tampered_key"]),
        ("dependency_uids", ["sample:x", "source:x", "build:x"]),
    ],
)
def test_manifest_contract_tampering_rejected(
    tmp_path, authoritative_fixture, field, value
):
    root = tmp_path / field
    build_fixture_sample(
        raw_ligand_sdf=authoritative_fixture["sdf"], output_root=root
    )
    sample_dir = next((root / "samples").iterdir())
    manifest_path = sample_dir / "artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts"][0][field] = value
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    loader = StrictV2Loader(
        root=root, registry=candidate_registry(), mode=LoadMode.TRAINING
    )
    with pytest.raises((ContractError, ArtifactIntegrityError)):
        loader.load_index(0)


def test_publisher_rejects_payload_identity_mismatch(tmp_path):
    from multiflowdock.data_v2_candidate.publish import (
        ArtifactPayload,
        publish_sample_atomic,
    )

    with pytest.raises(ContractError, match="identity mismatch"):
        publish_sample_atomic(
            root=tmp_path / "build",
            sample_uid="sample:expected",
            source_snapshot_uid="source_snapshot:expected",
            build_uid="build:expected",
            registry=candidate_registry(),
            artifacts=[
                ArtifactPayload(
                    "source_metadata",
                    {
                        "sample_uid": "sample:wrong",
                        "source_snapshot_uid": "source_snapshot:expected",
                    },
                )
            ],
            required_mode=None,
        )


def test_collate_preserves_optional_artifact_sample_alignment():
    from multiflowdock.data_v2_candidate.collate import collate_orchestrated

    registry = candidate_registry()
    registry.register(
        ArtifactSpec(
            artifact_type="optional_probe",
            schema_version="1",
            visibility=ArtifactVisibility.INPUT,
            producer_protocol="probe-v1",
            required_keys=frozenset({"probe_value"}),
        )
    )

    def sample(index: int, *, with_optional: bool) -> LoadedV2Sample:
        payloads = {
            "identity_graph": {"lig_atom_atomic_num": [6]},
            "source_metadata": {
                "sample_uid": f"sample:{index}",
                "source_snapshot_uid": f"source_snapshot:{index}",
            },
            "geometry_target_fixture": {
                "lig_atom_pos_target": [[0.0, 0.0, 0.0]],
            },
        }
        visibilities = {
            "identity_graph": "INPUT",
            "source_metadata": "INPUT",
            "geometry_target_fixture": "TARGET",
        }
        if with_optional:
            payloads["optional_probe"] = {"probe_value": index}
            visibilities["optional_probe"] = "INPUT"
        return LoadedV2Sample(
            sample_uid=f"sample:{index}",
            source_snapshot_uid=f"source_snapshot:{index}",
            build_uid="build:test",
            inputs={},
            targets={},
            artifact_payloads=payloads,
            artifact_visibilities=visibilities,
        )

    batch = collate_orchestrated(
        [sample(1, with_optional=True), sample(2, with_optional=False)],
        mode=LoadMode.TRAINING,
        registry=registry,
    )
    assert batch["artifact_valid_mask"]["optional_probe"] == [True, False]
    assert batch["inputs"]["probe_value"] == [1, None]


def test_incomplete_publication_requires_explicit_quarantine_recovery(
    tmp_path, authoritative_fixture
):
    from multiflowdock.data_v2_candidate.publish import (
        ArtifactPayload,
        publish_sample_atomic,
    )

    root = tmp_path / "build"
    fixture = build_fixture_sample(
        raw_ligand_sdf=authoritative_fixture["sdf"], output_root=root
    )
    existing = Path(fixture["sample_dir"])
    manifest = json.loads(
        (existing / "artifact_manifest.json").read_text(encoding="utf-8")
    )
    artifacts = []
    for entry in manifest["artifacts"]:
        payload = json.loads(
            (existing / entry["relative_path"]).read_text(encoding="utf-8")
        )
        artifacts.append(ArtifactPayload(entry["artifact_type"], payload))
    (existing / "artifact_manifest.json").unlink()

    kwargs = dict(
        root=root,
        sample_uid=manifest["sample_uid"],
        source_snapshot_uid=manifest["source_snapshot_uid"],
        build_uid=manifest["build_uid"],
        registry=candidate_registry(),
        artifacts=artifacts,
    )
    with pytest.raises(ContractError, match="incomplete unpublished"):
        publish_sample_atomic(**kwargs)
    rebuilt = publish_sample_atomic(**kwargs, recover_incomplete=True)
    assert (rebuilt / "artifact_manifest.json").is_file()
    assert len(list((root / ".quarantine").iterdir())) == 1

