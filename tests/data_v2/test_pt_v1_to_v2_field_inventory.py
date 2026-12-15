from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from multiflowdock.data_v2.pt_v1_inventory import (
    _select_samples,
    audit_pt_v1_to_v2_field_inventory,
    audit_v1_sample,
    classify_v1_field,
    inspect_frozen_trunk_checkpoint,
)
from multiflowdock.train.checkpoint_components import (
    COMPONENT_CHECKPOINT_CONTRACT,
    state_dict_schema_uid,
)


def _checkpoint(path: Path) -> Path:
    state = {
        "static_trunk.protein_input.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4),
        "static_trunk.ligand_input.weight": torch.arange(8, dtype=torch.float32).reshape(2, 4),
    }
    torch.save(
        {
            "checkpoint_format": "coflowdock_component_weights_v1",
            "component_contract": COMPONENT_CHECKPOINT_CONTRACT,
            "component": "static_trunk",
            "checkpoint_scope": "trunk-only",
            "weights_only": True,
            "model_schema_uid": state_dict_schema_uid(state),
            "model": state,
            "cfg": {
                "static_architecture_id": "test_static",
                "static_training_objective_id": "test_objective",
                "static_ligand_seed_source": "rdkit_min_energy_sidecar",
                "static_ligand_seed_sidecar_name": "ligand_rdkit_min_energy_sidecar.pt",
            },
        },
        path,
    )
    return path


def _v1_cache(root: Path) -> Path:
    sample = root / "sample_a"
    sample.mkdir(parents=True)
    torch.save(
        {
            "lig_atom_feat": torch.ones(3, 5),
            "lig_atom_pos_seed": torch.zeros(3, 3),
            "prot_res_feat": torch.ones(4, 6),
            "prot_res_pos": torch.zeros(4, 3),
        },
        sample / "graph.pt",
    )
    torch.save(
        {
            "lig_partial_charge": torch.tensor([0.1, -0.2]),
            "lig_is_hbond_donor": torch.zeros(3, dtype=torch.bool),
        },
        sample / "energy_sidecar.pt",
    )
    torch.save(
        {
            "target_res_frame_delta_trans": torch.zeros(4, 3),
            "moving_res_mask": torch.ones(4, dtype=torch.bool),
        },
        sample / "protein_endpoint_sidecar.pt",
    )
    (sample / "meta.json").write_text("{}\n", encoding="utf-8")
    (sample / "qc.json").write_text('{"ok": true}\n', encoding="utf-8")
    return root


def test_field_disposition_is_conservative() -> None:
    assert (
        classify_v1_field(
            artifact_name="energy_sidecar.pt", field="lig_partial_charge"
        )
        == "REBUILD_INPUT"
    )
    assert (
        classify_v1_field(
            artifact_name="interaction_sidecar.pt", field="nci_pair_label"
        )
        == "DROP_FROM_SUPERVISED_FM_CORE"
    )
    assert (
        classify_v1_field(artifact_name="mystery.pt", field="unseen_field")
        == "UNRESOLVED_NEEDS_REVIEW"
    )


def test_v1_sample_inventory_reports_without_repairing(tmp_path: Path) -> None:
    cache = _v1_cache(tmp_path / "cache")
    sample_dir = cache / "sample_a"
    before = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sample_dir.glob("*.pt")
    }
    result = audit_v1_sample(cache.resolve(), "sample_a")
    after = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sample_dir.glob("*.pt")
    }
    assert before == after
    reasons = {row["reason"] for row in result["risks"]}
    assert "KNOWN_INDEX_SPACE_LEADING_DIMENSION_MISMATCH" in reasons
    assert "ALL_ZERO_TARGET_LIKE_TENSOR_REQUIRES_PROVENANCE_CHECK" in reasons
    charge = next(row for row in result["fields"] if row["field"] == "lig_partial_charge")
    assert charge["shape"] == [2]
    assert charge["v2_disposition"] == "REBUILD_INPUT"


def test_v1_numpy_graph_arrays_define_model_domain_counts(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    sample = cache / "sample_numpy"
    sample.mkdir(parents=True)
    torch.save(
        {
            # Historical V1 graphs store these model arrays as NumPy, while
            # n_atom may describe the pre-heavy-filter RAW molecule.
            "lig_atom_feat": np.ones((3, 5), dtype=np.float32),
            "lig_atom_pos_seed": np.zeros((3, 3), dtype=np.float32),
            "prot_res_feat": np.ones((4, 6), dtype=np.float32),
            "prot_res_pos": np.zeros((4, 3), dtype=np.float32),
            "n_atom": 7,
            "n_res": 4,
        },
        sample / "graph.pt",
    )
    (sample / "meta.json").write_text("{}\n", encoding="utf-8")
    (sample / "qc.json").write_text('{"ok": true}\n', encoding="utf-8")

    result = audit_v1_sample(cache.resolve(), "sample_numpy")
    assert result["sample"]["domain_counts"] == {
        "ligand_atom": 3,
        "protein_residue": 4,
    }
    ligand = next(
        row for row in result["fields"] if row["field"] == "lig_atom_feat"
    )
    assert ligand["kind"] == "ndarray"
    assert ligand["shape"] == [3, 5]
    assert ligand["finite"] is True


def test_v1_conflicting_model_domain_counts_fail_closed(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    sample = cache / "sample_conflict"
    sample.mkdir(parents=True)
    torch.save(
        {
            "lig_atom_feat": np.ones((3, 5), dtype=np.float32),
            "lig_atom_pos_seed": np.zeros((4, 3), dtype=np.float32),
        },
        sample / "graph.pt",
    )
    (sample / "meta.json").write_text("{}\n", encoding="utf-8")
    (sample / "qc.json").write_text('{"ok": true}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="GRAPH_MODEL_DOMAIN_COUNT_CONFLICT"):
        audit_v1_sample(cache.resolve(), "sample_conflict")


def test_edge_and_pointer_index_spaces_are_not_node_leading_false_positives(
    tmp_path: Path,
) -> None:
    cache = tmp_path / "cache"
    sample = cache / "sample_edges"
    sample.mkdir(parents=True)
    torch.save(
        {
            "prot_res_feat": np.ones((4, 6), dtype=np.float32),
            "prot_res_pos": np.zeros((4, 3), dtype=np.float32),
            "prot_res_edge_index": np.zeros((2, 7), dtype=np.int64),
            "prot_res_edge_attr": np.ones((7, 3), dtype=np.float32),
            "prot_res_edge_type": np.zeros((7,), dtype=np.int64),
        },
        sample / "graph.pt",
    )
    torch.save(
        {"prot_res_atom_ptr": np.asarray([0, 2, 5, 7, 9], dtype=np.int64)},
        sample / "protein_atom_static.pt",
    )
    (sample / "meta.json").write_text("{}\n", encoding="utf-8")
    (sample / "qc.json").write_text('{"ok": true}\n', encoding="utf-8")

    result = audit_v1_sample(cache.resolve(), "sample_edges")
    mismatch_fields = {
        row["field"]
        for row in result["risks"]
        if "INDEX_SPACE" in str(row.get("reason", ""))
    }
    assert not {
        "prot_res_edge_index",
        "prot_res_edge_attr",
        "prot_res_edge_type",
        "prot_res_atom_ptr",
    } & mismatch_fields


def test_frozen_trunk_contract_binds_checkpoint_and_seed(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path / "trunk.pt")
    metadata, contract = inspect_frozen_trunk_checkpoint(checkpoint)
    assert metadata["component"] == "static_trunk"
    assert metadata["model_tensor_count"] == 2
    assert contract["seed_contract"] == {
        "status": "RESOLVED",
        "source": "rdkit_min_energy_sidecar",
        "sidecar_name": "ligand_rdkit_min_energy_sidecar.pt",
        "authority": "checkpoint_cfg",
    }
    names = {row["name"] for row in contract["forward_parameters"]}
    assert "lig_atom_pos_seed" in names
    assert "sidecar_lig_partial_charge" in names


def test_formal_training_component_checkpoint_is_accepted(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path / "trunk_training_component.pt")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    payload["checkpoint_format"] = "coflowdock_training_component_v1"
    payload["component_contract"] = "coflowdock-training-component-v1"
    payload.pop("weights_only", None)
    payload.pop("model_schema_uid", None)
    torch.save(payload, checkpoint)

    metadata, contract = inspect_frozen_trunk_checkpoint(checkpoint)
    assert metadata["recognized_format_contract"] is True
    assert metadata["checkpoint_scope"] == "trunk-only"
    assert metadata["model_tensor_count"] == 2
    assert contract["seed_contract"]["status"] == "RESOLVED"


def test_joint_component_checkpoint_is_rejected(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path / "joint.pt")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    payload["checkpoint_scope"] = "joint"
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="FROZEN_TRUNK_CHECKPOINT_SCOPE_MISMATCH"):
        inspect_frozen_trunk_checkpoint(checkpoint)


def test_inventory_core_writes_only_fresh_audit_output(tmp_path: Path) -> None:
    allowed = tmp_path / "outputs"
    allowed.mkdir()
    cache = _v1_cache(tmp_path / "cache")
    checkpoint = _checkpoint(tmp_path / "trunk.pt")
    output = allowed / "inventory_run"

    summary = audit_pt_v1_to_v2_field_inventory(
        cache_roots=[cache],
        aidocking_roots=[],
        checkpoint=checkpoint,
        output_dir=output,
        sample_limit=1,
        verify_aidocking_roots=False,
        allowed_output_root=allowed,
    )
    assert summary["status"] == "PASS"
    assert summary["audited_sample_count"] == 1
    assert (output / "summary.json").is_file()
    assert (output / "frozen_trunk_input_contract.json").is_file()
    assert (output / "field_inventory.jsonl").is_file()
    hashes = json.loads((output / "evidence_hashes.json").read_text(encoding="utf-8"))
    assert "summary.json" in hashes

    with pytest.raises(FileExistsError):
        audit_pt_v1_to_v2_field_inventory(
            cache_roots=[cache],
            aidocking_roots=[],
            checkpoint=checkpoint,
            output_dir=output,
            sample_limit=1,
            verify_aidocking_roots=False,
            allowed_output_root=allowed,
        )


def test_inventory_rejects_output_outside_allowed_root(tmp_path: Path) -> None:
    cache = _v1_cache(tmp_path / "cache")
    checkpoint = _checkpoint(tmp_path / "trunk.pt")
    allowed = tmp_path / "outputs"
    allowed.mkdir()
    with pytest.raises(ValueError, match="AUDIT_OUTPUT_PATH_OUTSIDE_ALLOWED_ROOT"):
        audit_pt_v1_to_v2_field_inventory(
            cache_roots=[cache],
            aidocking_roots=[],
            checkpoint=checkpoint,
            output_dir=tmp_path / "bad_output",
            sample_limit=1,
            verify_aidocking_roots=False,
            allowed_output_root=allowed,
        )


def test_unresolved_seed_is_not_reported_as_pass(tmp_path: Path) -> None:
    allowed = tmp_path / "outputs"
    allowed.mkdir()
    cache = _v1_cache(tmp_path / "cache")
    checkpoint = _checkpoint(tmp_path / "trunk.pt")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    payload["cfg"].pop("static_ligand_seed_source")
    payload["cfg"].pop("static_ligand_seed_sidecar_name")
    torch.save(payload, checkpoint)

    summary = audit_pt_v1_to_v2_field_inventory(
        cache_roots=[cache],
        aidocking_roots=[],
        checkpoint=checkpoint,
        output_dir=allowed / "unresolved_seed",
        sample_limit=1,
        verify_aidocking_roots=False,
        allowed_output_root=allowed,
    )
    assert summary["status"] == "BLOCKED_FROZEN_TRUNK_SEED_CONTRACT_UNRESOLVED"


def test_aidocking_root_index_is_not_reused_as_cache_index(tmp_path: Path) -> None:
    allowed = tmp_path / "outputs"
    allowed.mkdir()
    empty_cache = tmp_path / "apobind_cache"
    empty_cache.mkdir()
    populated_cache = _v1_cache(tmp_path / "apo2mol_cache")
    checkpoint = _checkpoint(tmp_path / "trunk.pt")
    manifest = tmp_path / "positive.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "raw_sample_id": "sample_a",
                "dataset": "Apo2Mol",
                "root_index": 0,
                "smoke_role": "POSITIVE_PT_BUILD_CANDIDATE",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    summary = audit_pt_v1_to_v2_field_inventory(
        cache_roots=[empty_cache, populated_cache],
        aidocking_roots=[],
        checkpoint=checkpoint,
        output_dir=allowed / "root_index_separation",
        sample_manifest=manifest,
        verify_aidocking_roots=False,
        allowed_output_root=allowed,
    )
    assert summary["status"] == "PASS"
    selected = json.loads(
        (allowed / "root_index_separation" / "sample_manifest.jsonl")
        .read_text(encoding="utf-8")
        .strip()
    )
    assert selected["aidocking_root_index"] == 0
    assert selected["cache_root_index"] == 1


def test_automatic_selection_is_cost_stratified_not_lexical(tmp_path: Path) -> None:
    allowed = tmp_path / "outputs"
    allowed.mkdir()
    cache = tmp_path / "apo2mol_cache"
    cache.mkdir()
    sizes = {}
    for index in range(6):
        sample_id = f"sample_{index}"
        sample = cache / sample_id
        sample.mkdir()
        graph = {
            "lig_atom_feat": torch.ones(index + 1, 5),
            "lig_atom_pos_seed": torch.zeros(index + 1, 3),
            "prot_res_feat": torch.ones(index + 2, 6),
            "prot_res_pos": torch.zeros(index + 2, 3),
            "padding": torch.zeros(index * 100, dtype=torch.float32),
        }
        torch.save(graph, sample / "graph.pt")
        (sample / "meta.json").write_text("{}\n", encoding="utf-8")
        (sample / "qc.json").write_text('{"ok": true}\n', encoding="utf-8")
        sizes[sample_id] = (sample / "graph.pt").stat().st_size
    checkpoint = _checkpoint(tmp_path / "trunk.pt")

    summary = audit_pt_v1_to_v2_field_inventory(
        cache_roots=[cache],
        aidocking_roots=[],
        checkpoint=checkpoint,
        output_dir=allowed / "cost_selection",
        sample_limit=3,
        verify_aidocking_roots=False,
        allowed_output_root=allowed,
    )
    assert summary["status"] == "PASS"
    selected = [
        json.loads(line)
        for line in (allowed / "cost_selection" / "sample_manifest.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    selected_costs = [row["graph_pt_bytes"] for row in selected]
    assert min(selected_costs) == min(sizes.values())
    assert max(selected_costs) == max(sizes.values())
    assert all(
        row["selection_strategy"]
        == "PT_V1_AIDOCKING_INTERSECTION_COST_STRATIFIED_V1"
        for row in selected
    )


def test_automatic_selection_excludes_ids_absent_from_aidocking_root(
    tmp_path: Path,
) -> None:
    cache = tmp_path / "apo2mol_cache"
    cache.mkdir()
    for index, sample_id in enumerate(("10gs", "shared_low", "shared_high")):
        sample = cache / sample_id
        sample.mkdir()
        (sample / "graph.pt").write_bytes(b"x" * (index + 1) * 100)

    selected = _select_samples(
        [cache],
        None,
        2,
        allowed_ids_by_cache=[{"shared_low", "shared_high"}],
    )
    assert {row["raw_sample_id"] for row in selected} == {
        "shared_low",
        "shared_high",
    }
    assert all(row["raw_sample_id"] != "10gs" for row in selected)
