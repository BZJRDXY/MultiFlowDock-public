from __future__ import annotations

import json
from pathlib import Path

import pytest

rdkit = pytest.importorskip("rdkit")
from rdkit import Chem
from rdkit.Chem import AllChem

from multiflowdock.data_v2.aidocking import (
    AuthorityRecord,
    _artifact_to_raw_mapping_uid,
    _expected_authority_evidence_uid,
    _read_single_sdf_molecule,
    read_admitted_ligand_identity,
    build_aidocking_v2_root,
    load_authority_manifest,
    verify_aidocking_v2_root,
)
from multiflowdock.data_v2_candidate.discovery import DatasetKind
from multiflowdock.data_v2_candidate.selection import load_fixed_sample_manifest
from multiflowdock.data_v2.contracts import safe_raw_sample_component


def _write_one_sdf(path: Path, smiles: str) -> None:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=7) == 0
    mol = Chem.RemoveHs(mol)
    path.write_text(Chem.MolToMolBlock(mol) + "\n$$$$\n", encoding="utf-8")


def _write_protein_pdb(path: Path) -> None:
    path.write_text(
        "ATOM      1  N   ALA A   1      11.000  12.000  13.000  1.00 20.00           N  \n"
        "ATOM      2  CA  ALA A   1      12.000  12.000  13.000  1.00 20.00           C  \n"
        "END\n",
        encoding="utf-8",
    )


def _raw_apo2mol(tmp_path: Path) -> Path:
    root = tmp_path / "raw"
    sample = root / "sample1"
    sample.mkdir(parents=True)
    _write_protein_pdb(sample / "receptor_apo_prot.pdb")
    _write_protein_pdb(sample / "receptor_holo_prot.pdb")
    _write_one_sdf(sample / "ligand.sdf", "OCCC")
    return root


def test_single_record_sdf_rejects_multiple_records(tmp_path: Path) -> None:
    first = tmp_path / "first.sdf"
    second = tmp_path / "second.sdf"
    _write_one_sdf(first, "CCO")
    _write_one_sdf(second, "CC")
    combined = tmp_path / "combined.sdf"
    combined.write_bytes(first.read_bytes() + second.read_bytes())
    with pytest.raises(ValueError, match="AMBIGUOUS_MULTIRECORD_LIGAND"):
        _read_single_sdf_molecule(combined)


def test_build_admission_rejects_strict_valid_multi_fragment_identity(
    tmp_path: Path,
) -> None:
    path = tmp_path / "salt.sdf"
    _write_one_sdf(path, "CCO.CC")
    with pytest.raises(ValueError, match="MULTI_FRAGMENT_LIGAND"):
        read_admitted_ligand_identity(path)


@pytest.mark.parametrize(
    "raw_id",
    [
        "../escape",
        "nested/sample",
        "nested\\sample",
        "bad:name",
        "bad?name",
        "bad*name",
        "CON",
        "bad.",
    ],
)
def test_human_readable_sample_directory_rejects_unsafe_raw_ids(raw_id: str) -> None:
    with pytest.raises(ValueError):
        safe_raw_sample_component(raw_id)


def test_target_preserves_raw_coordinate_order_and_root_binds_manifest(
    tmp_path: Path,
) -> None:
    raw = _raw_apo2mol(tmp_path)
    out = tmp_path / "aidocking"
    summary = build_aidocking_v2_root(
        raw_root=raw,
        output_root=out,
        dataset=DatasetKind.APO2MOL,
        release="fixture-v1",
    )
    assert summary["n_published"] == 1
    row = summary["samples"][0]
    sample_dir = next((out / "samples").iterdir())
    assert sample_dir.name == row["raw_sample_id"]
    assert row["sample_directory"] == row["raw_sample_id"]
    identity = _read_single_sdf_molecule(sample_dir / "input" / "ligand_identity.sdf")
    target = _read_single_sdf_molecule(
        sample_dir / "target" / "ligand_holo_target.sdf"
    )
    assert [a.GetAtomicNum() for a in identity.GetAtoms()] == [
        a.GetAtomicNum() for a in target.GetAtoms()
    ]
    assert row["sample_manifest_sha256"]
    verify_aidocking_v2_root(out)

    manifest_path = sample_dir / "artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["target_atom_order_uid"] = "tampered"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="SAMPLE_MANIFEST_HASH_MISMATCH"):
        verify_aidocking_v2_root(out)


def test_root_semantic_metadata_is_bound_by_root_build_uid(tmp_path: Path) -> None:
    raw = _raw_apo2mol(tmp_path)
    out = tmp_path / "aidocking"
    build_aidocking_v2_root(
        raw_root=raw,
        output_root=out,
        dataset=DatasetKind.APO2MOL,
        release="fixture-v1",
    )
    root_manifest_path = out / "root_manifest.json"
    root_manifest = json.loads(root_manifest_path.read_text(encoding="utf-8"))
    root_manifest["release"] = "tampered-release"
    root_manifest_path.write_text(json.dumps(root_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="ROOT_SEMANTIC_METADATA_MISMATCH"):
        verify_aidocking_v2_root(out)


def test_fixed_sample_manifest_is_ordered_and_duplicate_free(tmp_path: Path) -> None:
    manifest = tmp_path / "fixed.jsonl"
    manifest.write_text(
        json.dumps({"raw_sample_id": "b"})
        + "\n"
        + json.dumps({"raw_sample_id": "a"})
        + "\n",
        encoding="utf-8",
    )
    raw_ids, digest = load_fixed_sample_manifest(manifest)
    assert raw_ids == ["b", "a"]
    assert len(digest) == 64
    manifest.write_text(
        json.dumps({"raw_sample_id": "a"})
        + "\n"
        + json.dumps({"raw_sample_id": "a"})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="DUPLICATE_RAW_SAMPLE_ID"):
        load_fixed_sample_manifest(manifest)


def test_apobind_authority_evidence_uid_binds_exact_source_hashes(
    tmp_path: Path,
) -> None:
    sources = {}
    for field in (
        "identity_sdf",
        "raw_ligand_sdf",
        "apo_pdb",
        "holo_pdb",
        "ligand_target_sdf",
        "entry_mmcif",
        "ccd_cif",
    ):
        path = tmp_path / f"{field}.dat"
        path.write_text(field, encoding="utf-8")
        sources[field] = str(path)
    artifact_to_raw_atom = [0, 2, 3]
    record = AuthorityRecord(
        raw_sample_id="sample1",
        component_identity="CCD:LIG",
        authority="PDB_ENTRY_MMCIF_PLUS_CCD",
        authority_decision_status="PASS",
        authority_evidence_uid="",
        entry_id="1abc",
        entity_id="2",
        asym_id="B",
        comp_id="LIG",
        raw_to_ccd_mapping_uid="4" * 64,
        artifact_to_raw_atom_json=json.dumps(artifact_to_raw_atom),
        artifact_to_raw_mapping_uid=_artifact_to_raw_mapping_uid(
            "sample1", artifact_to_raw_atom
        ),
        authority_manifest_sha256="",
        **sources,
    )
    evidence_uid = _expected_authority_evidence_uid(
        record, resolved_paths=sources
    )
    row = {
        field: getattr(record, field)
        for field in AuthorityRecord.__dataclass_fields__
        if field != "authority_manifest_sha256"
    }
    row["authority_evidence_uid"] = evidence_uid
    manifest = tmp_path / "authority.jsonl"
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
    loaded = load_authority_manifest(manifest)
    assert loaded["sample1"].authority_evidence_uid == evidence_uid

    row["authority_evidence_uid"] = "5" * 64
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="evidence UID mismatch"):
        load_authority_manifest(manifest)


def test_apobind_raw_valid_rows_publish_without_global_authority_requirement(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw_apobind"
    for raw_id in ("1abc", "2abc"):
        sample = raw / raw_id
        sample.mkdir(parents=True)
        _write_protein_pdb(sample / f"{raw_id}_apo.pdb")
        _write_protein_pdb(sample / f"{raw_id}_protein_nowat.pdb")
        _write_one_sdf(sample / f"{raw_id}_ligand.sdf", "CCO")

    summary = build_aidocking_v2_root(
        raw_root=raw,
        output_root=tmp_path / "aidocking",
        dataset=DatasetKind.APOBIND,
        release="v2019-other-PL",
        workers=2,
    )
    assert summary["n_discovered"] == 2
    assert summary["n_selected"] == 2
    assert summary["n_authority_rows_selected"] == 0
    assert summary["n_published"] == 2
    assert summary["n_failed"] == 0
