from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("rdkit")
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

from multiflowdock.data_v2.aidocking import (
    AuthorityRecord,
    IdentitySdfSerializationRoundtripUnsupported,
    _artifact_to_raw_mapping_uid,
    _expected_authority_evidence_uid,
    load_authority_manifest,
    validate_identity_sdf_serialization_roundtrip,
)
from multiflowdock.data_v2.production_workspace import (
    PRODUCTION_SELECTION_PROTOCOL,
    load_production_workspace_manifest,
    prepare_production_workspace,
    revise_production_workspace_selection,
)
from multiflowdock.data_v2_candidate.identity import sha256_file
import multiflowdock.data_v2.production_workspace as production_workspace


def _pdb(path: Path) -> None:
    path.write_text(
        "ATOM      1  CA  ALA A   1      12.000  12.000  13.000  1.00 20.00           C  \nEND\n",
        encoding="utf-8",
    )


def _sdf(path: Path, smiles: str = "CCO") -> None:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=17) == 0
    mol = Chem.RemoveHs(mol)
    path.write_text(Chem.MolToMolBlock(mol) + "\n$$$$\n", encoding="utf-8")


def _invalid_and_recovered(raw_path: Path, recovered_path: Path) -> None:
    editable = Chem.RWMol()
    for atomic_number in (6, 7, 6, 6, 6):
        editable.AddAtom(Chem.Atom(atomic_number))
    for neighbor in (0, 2, 3, 4):
        editable.AddBond(1, neighbor, Chem.BondType.SINGLE)
    mol = editable.GetMol()
    conformer = Chem.Conformer(mol.GetNumAtoms())
    for atom_index in range(mol.GetNumAtoms()):
        conformer.SetAtomPosition(atom_index, Point3D(float(atom_index), 0.0, 0.0))
    mol.AddConformer(conformer)
    raw_path.write_text(Chem.MolToMolBlock(mol) + "\n$$$$\n", encoding="utf-8")
    recovered = Chem.Mol(mol)
    recovered.GetAtomWithIdx(1).SetFormalCharge(1)
    Chem.SanitizeMol(recovered)
    recovered_path.write_text(
        Chem.MolToMolBlock(recovered) + "\n$$$$\n", encoding="utf-8"
    )


def test_production_workspace_selects_strict_valid_and_excludes_invalid(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw"
    good = raw / "good"
    bad = raw / "bad"
    good.mkdir(parents=True)
    bad.mkdir(parents=True)
    for sample in (good, bad):
        _pdb(sample / "receptor_apo_prot.pdb")
        _pdb(sample / "receptor_holo_prot.pdb")
    _sdf(good / "ligand.sdf")
    (bad / "ligand.sdf").write_text("not an sdf\n$$$$\n", encoding="utf-8")
    root = tmp_path / "Apo2Mol_AIDocking_V2"
    result = prepare_production_workspace(
        raw_root=raw,
        dataset_root=root,
        dataset="apo2mol",
        release="fixture",
        workers=1,
        expected_discovered=2,
        expected_selected=1,
        expected_excluded=1,
        expected_raw_strict_valid=1,
        expected_authority_selected=0,
    )
    assert result["status"] == "FROZEN"
    manifest = load_production_workspace_manifest(root)
    assert manifest["n_selected"] == 1
    selected = [
        json.loads(line)
        for line in (root / manifest["selection_manifest"])
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [row["raw_sample_id"] for row in selected] == ["good"]


def test_identity_sdf_roundtrip_gate_rejects_stereo_loss() -> None:
    identity = Chem.MolFromSmiles("C[C@H](F)Cl")
    assert identity is not None
    validate_identity_sdf_serialization_roundtrip(identity)

    stripped = Chem.Mol(identity)
    for atom in stripped.GetAtoms():
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    payload = (Chem.MolToMolBlock(stripped) + "\n$$$$\n").encode("utf-8")
    with pytest.raises(
        IdentitySdfSerializationRoundtripUnsupported,
        match="IDENTITY_SDF_SERIALIZATION_ROUNDTRIP_UNSUPPORTED",
    ):
        validate_identity_sdf_serialization_roundtrip(
            identity,
            serialized_payload=payload,
        )


def test_production_workspace_excludes_identity_not_losslessly_serializable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = tmp_path / "raw"
    sample = raw / "unsupported"
    sample.mkdir(parents=True)
    _pdb(sample / "receptor_apo_prot.pdb")
    _pdb(sample / "receptor_holo_prot.pdb")
    _sdf(sample / "ligand.sdf")

    def _reject(*_args, **_kwargs):
        raise IdentitySdfSerializationRoundtripUnsupported(
            "IDENTITY_SDF_SERIALIZATION_ROUNDTRIP_UNSUPPORTED:"
            "chemistry_identity_uid,physical_atom_order_uid"
        )

    monkeypatch.setattr(
        production_workspace,
        "validate_identity_sdf_serialization_roundtrip",
        _reject,
    )
    root = tmp_path / "workspace"
    result = prepare_production_workspace(
        raw_root=raw,
        dataset_root=root,
        dataset="apo2mol",
        release="fixture",
        workers=1,
        expected_discovered=1,
        expected_selected=0,
        expected_excluded=1,
        expected_raw_strict_valid=0,
        expected_authority_selected=0,
    )
    assert result["n_selected"] == 0
    manifest = load_production_workspace_manifest(root)
    excluded = [
        json.loads(line)
        for line in (root / manifest["exclusions_manifest"])
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert excluded[0]["raw_sample_id"] == "unsupported"
    assert excluded[0]["reason"].startswith(
        "IDENTITY_SDF_SERIALIZATION_ROUNDTRIP_UNSUPPORTED"
    )


def test_unpublished_workspace_selection_can_be_revised_to_strict_subset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = tmp_path / "raw"
    sample = raw / "newly_unsupported"
    sample.mkdir(parents=True)
    _pdb(sample / "receptor_apo_prot.pdb")
    _pdb(sample / "receptor_holo_prot.pdb")
    _sdf(sample / "ligand.sdf")
    root = tmp_path / "workspace"
    prepare_production_workspace(
        raw_root=raw,
        dataset_root=root,
        dataset="apo2mol",
        release="fixture",
        workers=1,
        expected_selected=1,
        expected_excluded=0,
    )

    def _reject(*_args, **_kwargs):
        raise IdentitySdfSerializationRoundtripUnsupported(
            "IDENTITY_SDF_SERIALIZATION_ROUNDTRIP_UNSUPPORTED:"
            "chemistry_identity_uid"
        )

    monkeypatch.setattr(
        production_workspace,
        "validate_identity_sdf_serialization_roundtrip",
        _reject,
    )
    result = revise_production_workspace_selection(
        root,
        reason="admission gate gained lossless SDF roundtrip validation",
        workers=1,
        expected_selected=0,
        expected_excluded=1,
        expected_removed_ids=("newly_unsupported",),
    )
    assert result["selection_revision"] == 2
    assert result["removed_raw_sample_ids"] == ["newly_unsupported"]
    revised = load_production_workspace_manifest(root)
    assert revised["selection_protocol"] == PRODUCTION_SELECTION_PROTOCOL
    assert revised["n_selected"] == 0
    assert revised["n_excluded"] == 1
    history = revised["selection_revision_history"]
    assert len(history) == 1
    assert (root / history[0]["parent_manifest_archive"]).is_file()


def test_production_workspace_freezes_authority_dependencies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = tmp_path / "raw"
    sample = raw / "1abc"
    sample.mkdir(parents=True)
    _pdb(sample / "1abc_apo.pdb")
    _pdb(sample / "1abc_protein_nowat.pdb")
    raw_ligand = sample / "1abc_ligand.sdf"
    recovered = tmp_path / "recovered.sdf"
    _invalid_and_recovered(raw_ligand, recovered)
    entry = tmp_path / "1abc.cif.gz"
    ccd = tmp_path / "LIG.cif"
    entry.write_bytes(b"official-entry")
    ccd.write_bytes(b"official-ccd")
    mapping = list(range(5))
    paths = {
        "identity_sdf": str(recovered),
        "raw_ligand_sdf": str(raw_ligand),
        "apo_pdb": str(sample / "1abc_apo.pdb"),
        "holo_pdb": str(sample / "1abc_protein_nowat.pdb"),
        "ligand_target_sdf": str(recovered),
        "entry_mmcif": str(entry),
        "ccd_cif": str(ccd),
    }
    record = AuthorityRecord(
        raw_sample_id="1abc",
        component_identity="CCD:LIG",
        authority="PDB_ENTRY_MMCIF_PLUS_OFFICIAL_CCD",
        authority_decision_status="PASS",
        authority_evidence_uid="",
        entry_id="1abc",
        entity_id="1",
        asym_id="A",
        comp_id="LIG",
        raw_to_ccd_mapping_uid="7" * 64,
        artifact_to_raw_atom_json=json.dumps(mapping),
        artifact_to_raw_mapping_uid=_artifact_to_raw_mapping_uid("1abc", mapping),
        **paths,
    )
    row = {
        key: getattr(record, key)
        for key in AuthorityRecord.__dataclass_fields__
        if key != "authority_manifest_sha256"
    }
    row["authority_evidence_uid"] = _expected_authority_evidence_uid(
        record,
        resolved_paths=paths,
    )
    legacy_outputs = tmp_path / "legacy_outputs"
    authority_source_root = legacy_outputs / "authority_evidence"
    authority_source_root.mkdir(parents=True)
    # The production implementation intentionally accepts only sources below
    # known historical evidence roots, while refusing to move the broad root
    # itself. Unit tests substitute an equivalent temporary parent root instead
    # of weakening production safety.
    monkeypatch.setattr(
        production_workspace,
        "SERVER_LEGACY_EVIDENCE_ROOTS",
        (legacy_outputs.resolve(),),
    )
    source_manifest = authority_source_root / "authority_manifest.jsonl"
    source_manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
    summary_path = authority_source_root / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "status": "PASS_WITH_EXCLUSIONS",
                "original_selected_n": 1,
                "final_pass_n": 1,
                "final_fail_n": 0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    evidence_path = authority_source_root / "evidence_hashes.json"
    evidence_path.write_text(
        json.dumps(
            {
                "authority_manifest.jsonl": sha256_file(source_manifest),
                "summary.json": sha256_file(summary_path),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    trust_path = authority_source_root / "authority_merge_manifest.json"
    trust_path.write_text(
        json.dumps(
            {
                "contract_version": "coflowdock-apobind-authority-trust-chain-v1",
                "producer_contract": "coflowdock-apobind-authority-repair-merge-v1",
                "status": "PASS_WITH_EXCLUSIONS",
                "original_selected_n": 1,
                "final_pass_n": 1,
                "final_fail_n": 0,
                "coverage_ok": True,
                "authority_manifest": "authority_manifest.jsonl",
                "authority_manifest_sha256": sha256_file(source_manifest),
                "summary": "summary.json",
                "summary_sha256": sha256_file(summary_path),
                "evidence_hashes": "evidence_hashes.json",
                "evidence_hashes_sha256": sha256_file(evidence_path),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    root = tmp_path / "APObind_AIDocking_V2"
    result = prepare_production_workspace(
        raw_root=raw,
        dataset_root=root,
        dataset="apobind",
        release="fixture",
        authority_manifest=source_manifest,
        authority_trust_manifest=trust_path,
        workers=1,
        expected_discovered=1,
        expected_selected=1,
        expected_excluded=0,
        expected_raw_strict_valid=0,
        expected_authority_selected=1,
        move_evidence_sources=(("authority_evidence", authority_source_root),),
    )
    frozen = Path(result["frozen_authority_manifest"])
    assert frozen.is_file()
    loaded = load_authority_manifest(frozen)
    assert set(loaded) == {"1abc"}
    assert str(loaded["1abc"].identity_sdf).startswith(str(root))
    assert str(loaded["1abc"].entry_mmcif).startswith(str(root))
    recovered.unlink()
    entry.unlink()
    ccd.unlink()
    assert set(load_authority_manifest(frozen)) == {"1abc"}


def test_workspace_manifest_detects_tampering(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    sample = raw / "good"
    sample.mkdir(parents=True)
    _pdb(sample / "receptor_apo_prot.pdb")
    _pdb(sample / "receptor_holo_prot.pdb")
    _sdf(sample / "ligand.sdf")
    root = tmp_path / "workspace"
    prepare_production_workspace(
        raw_root=raw,
        dataset_root=root,
        dataset="apo2mol",
        release="fixture",
        workers=1,
    )
    manifest = json.loads(
        (root / "production_workspace_manifest.json").read_text(encoding="utf-8")
    )
    selection = root / manifest["selection_manifest"]
    selection.write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="PRODUCTION_WORKSPACE_HASH_MISMATCH"):
        load_production_workspace_manifest(root)


def test_explicit_legacy_evidence_is_moved_and_hash_bound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = tmp_path / "raw"
    sample = raw / "good"
    sample.mkdir(parents=True)
    _pdb(sample / "receptor_apo_prot.pdb")
    _pdb(sample / "receptor_holo_prot.pdb")
    _sdf(sample / "ligand.sdf")
    legacy_outputs = tmp_path / "outputs"
    legacy_tmp = tmp_path / "tmp"
    evidence = legacy_outputs / "old_audit"
    evidence.mkdir(parents=True)
    (evidence / "summary.json").write_text('{"status":"PASS"}\n', encoding="utf-8")
    legacy_tmp.mkdir()
    monkeypatch.setattr(
        production_workspace,
        "SERVER_LEGACY_EVIDENCE_ROOTS",
        (legacy_outputs, legacy_tmp),
    )
    root = tmp_path / "workspace"
    result = prepare_production_workspace(
        raw_root=raw,
        dataset_root=root,
        dataset="apo2mol",
        release="fixture",
        workers=1,
        move_evidence_sources=(("old_audit", evidence),),
    )
    assert not evidence.exists()
    frozen = root / "provenance" / "legacy_sources" / "old_audit"
    assert (frozen / "summary.json").is_file()
    report = result["moved_legacy_evidence"][0]
    assert report["file_n"] == 1
    assert len(report["tree_uid"]) == 64
    load_production_workspace_manifest(root)
    (frozen / "summary.json").write_text('{"status":"TAMPERED"}\n', encoding="utf-8")
    with pytest.raises(
        ValueError,
        match="PRODUCTION_WORKSPACE_EVIDENCE_HASH_MISMATCH:old_audit",
    ):
        load_production_workspace_manifest(root)
