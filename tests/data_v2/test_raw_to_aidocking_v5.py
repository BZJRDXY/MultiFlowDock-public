from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("rdkit")
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

from multiflowdock.data_v2.aidocking import (
    AuthorityRecord,
    LigandDecisionStatus,
    _artifact_to_raw_mapping_uid,
    _expected_authority_evidence_uid,
    _run_aidocking_tasks_bounded,
    build_aidocking_v2_root,
    read_admitted_ligand_pair,
    verify_aidocking_v2_root,
)
import multiflowdock.data_v2.aidocking as aidocking_module
from multiflowdock.data_v2_candidate.discovery import (
    DockingCapability,
    DiscoveryReason,
    ProteinInputState,
    build_candidate_record,
    register_dataset_adapter,
)
from multiflowdock.data_v2_candidate.chemistry import parse_ligand_identity


def _pdb(path: Path, *, with_hetero: bool = False) -> None:
    lines = [
        "ATOM      1  N   ALA A   1      11.000  12.000  13.000  1.00 20.00           N  ",
        "ATOM      2  CA  ALA A   1      12.000  12.000  13.000  1.00 20.00           C  ",
    ]
    if with_hetero:
        lines.extend(
            [
                "HETATM    3  O   HOH A 101      14.000  12.000  13.000  1.00 20.00           O  ",
                "HETATM    4 ZN   ZN  A 102      15.000  12.000  13.000  1.00 20.00          ZN  ",
                "HETATM    5  C1  LIG A 103      16.000  12.000  13.000  1.00 20.00           C  ",
            ]
        )
    path.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")


def _sdf(path: Path, smiles: str = "NCCO") -> None:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=19) == 0
    heavy = Chem.RemoveHs(mol)
    # Deliberately use a non-canonical physical order.
    reordered = Chem.RenumberAtoms(heavy, list(reversed(range(heavy.GetNumAtoms()))))
    path.write_text(Chem.MolToMolBlock(reordered) + "\n$$$$\n", encoding="utf-8")


def _mapped_explicit_h_sdf(path: Path) -> None:
    """Write a strict-valid SDF whose mapped H survive RDKit RemoveHs."""

    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(mol, randomSeed=23) == 0
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            atom.SetAtomMapNum(100 + int(atom.GetIdx()))
    heavy = [int(atom.GetIdx()) for atom in mol.GetAtoms() if atom.GetAtomicNum() != 1]
    hydrogen = [int(atom.GetIdx()) for atom in mol.GetAtoms() if atom.GetAtomicNum() == 1]
    order = []
    while heavy or hydrogen:
        if hydrogen:
            order.append(hydrogen.pop(0))
        if heavy:
            order.append(heavy.pop(0))
    reordered = Chem.RenumberAtoms(mol, order)
    path.write_text(Chem.MolToMolBlock(reordered) + "\n$$$$\n", encoding="utf-8")


def _one_mol(path: Path) -> Chem.Mol:
    raw = path.read_text(encoding="utf-8").split("$$$$", 1)[0]
    mol = Chem.MolFromMolBlock(raw, sanitize=True, removeHs=False, strictParsing=True)
    assert mol is not None
    return mol


def _write_tetravalent_nitrogen_sdf(path: Path, *, formal_charge: int) -> None:
    editable = Chem.RWMol()
    for atomic_number in (6, 7, 6, 6, 6):
        editable.AddAtom(Chem.Atom(atomic_number))
    editable.GetAtomWithIdx(1).SetFormalCharge(int(formal_charge))
    for neighbor in (0, 2, 3, 4):
        editable.AddBond(1, neighbor, Chem.BondType.SINGLE)
    mol = editable.GetMol()
    conformer = Chem.Conformer(mol.GetNumAtoms())
    for atom_index in range(mol.GetNumAtoms()):
        conformer.SetAtomPosition(
            atom_index,
            Point3D(float(atom_index), float(atom_index % 2), 0.25),
        )
    mol.AddConformer(conformer)
    path.write_text(Chem.MolToMolBlock(mol) + "\n$$$$\n", encoding="utf-8")


def test_same_source_ligand_pair_is_parsed_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ligand = tmp_path / "ligand.sdf"
    _sdf(ligand, smiles="CC(F)Cl")
    original_reader = aidocking_module._read_single_sdf_molecule
    calls: list[Path] = []

    def counted_reader(path: Path, *, sanitize: bool = True):
        calls.append(Path(path).resolve())
        return original_reader(path, sanitize=sanitize)

    monkeypatch.setattr(
        aidocking_module,
        "_read_single_sdf_molecule",
        counted_reader,
    )
    identity_mol, identity, target_mol, target = read_admitted_ligand_pair(
        ligand,
        ligand,
    )

    assert calls == [ligand.resolve()]
    assert identity.graph_identity.identity_uid == target.graph_identity.identity_uid
    assert identity.artifact_atom_order_uid == target.artifact_atom_order_uid
    assert identity_mol.GetNumConformers() == 0
    assert target_mol.GetNumConformers() == 1


def test_published_coordinate_binding_rejects_nonstereo_graph_change(
    tmp_path: Path,
) -> None:
    identity = tmp_path / "identity.sdf"
    target = tmp_path / "target.sdf"
    _sdf(identity, smiles="CCO")
    _sdf(target, smiles="CCN")

    with pytest.raises(
        ValueError,
        match="IDENTITY_TARGET_NONSTEREO_CHEMISTRY_MISMATCH",
    ):
        read_admitted_ligand_pair(
            identity,
            target,
            bind_target_coordinates_to_identity=True,
        )


def test_source_order_and_default_protein_only_scope(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    sample = raw / "human-readable-id"
    sample.mkdir(parents=True)
    _pdb(sample / "receptor_apo_prot.pdb", with_hetero=True)
    _pdb(sample / "receptor_holo_prot.pdb", with_hetero=True)
    _sdf(sample / "ligand.sdf")

    out = tmp_path / "aidocking"
    summary = build_aidocking_v2_root(
        raw_root=raw,
        output_root=out,
        dataset="apo2mol",
        release="fixture-v5",
    )
    assert summary["n_published"] == 1
    published = out / "samples" / "human-readable-id"
    assert published.is_dir()
    source = _one_mol(sample / "ligand.sdf")
    identity = _one_mol(published / "input" / "ligand_identity.sdf")
    target = _one_mol(published / "target" / "ligand_holo_target.sdf")
    source_z = [atom.GetAtomicNum() for atom in source.GetAtoms()]
    assert [atom.GetAtomicNum() for atom in identity.GetAtoms()] == source_z
    assert [atom.GetAtomicNum() for atom in target.GetAtoms()] == source_z
    assert "HETATM" not in (published / "input" / "apo.pdb").read_text(
        encoding="utf-8"
    )
    provenance = json.loads(
        (published / "provenance.json").read_text(encoding="utf-8")
    )
    assert provenance["ligand_decision_status"] == (
        LigandDecisionStatus.RAW_PRESERVED_STRICT_VALID.value
    )
    assert provenance["default_component_scope"] == (
        "PROTEIN_PLUS_TARGET_LIGAND_ONLY"
    )
    assert provenance["identity_artifact_to_raw_atom"] == list(
        range(source.GetNumAtoms())
    )
    verify_aidocking_v2_root(out)


def test_raw_preserved_mapped_explicit_h_is_published_as_heavy_only(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw"
    sample = raw / "mapped-h"
    sample.mkdir(parents=True)
    _pdb(sample / "receptor_apo_prot.pdb")
    _pdb(sample / "receptor_holo_prot.pdb")
    ligand = sample / "ligand.sdf"
    _mapped_explicit_h_sdf(ligand)

    source = _one_mol(ligand)
    raw_heavy_indices = [
        int(atom.GetIdx())
        for atom in source.GetAtoms()
        if atom.GetAtomicNum() != 1
    ]
    assert any(atom.GetAtomicNum() == 1 for atom in source.GetAtoms())

    out = tmp_path / "aidocking"
    summary = build_aidocking_v2_root(
        raw_root=raw,
        output_root=out,
        dataset="apo2mol",
        release="fixture-mapped-h",
    )
    assert summary["n_published"] == 1

    published = out / "samples" / "mapped-h"
    identity = _one_mol(published / "input" / "ligand_identity.sdf")
    target = _one_mol(published / "target" / "ligand_holo_target.sdf")
    assert all(atom.GetAtomicNum() != 1 for atom in identity.GetAtoms())
    assert all(atom.GetAtomicNum() != 1 for atom in target.GetAtoms())

    provenance = json.loads(
        (published / "provenance.json").read_text(encoding="utf-8")
    )
    assert provenance["identity_artifact_to_raw_atom"] == raw_heavy_indices
    assert provenance["artifact_raw_coordinate_max_error_angstrom"] == 0.0
    verify_aidocking_v2_root(out)


def test_recover_invalid_published_semantic_manifest_without_overwrite(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw"
    sample = raw / "semantic-recovery"
    sample.mkdir(parents=True)
    _pdb(sample / "receptor_apo_prot.pdb")
    _pdb(sample / "receptor_holo_prot.pdb")
    _sdf(sample / "ligand.sdf")

    out = tmp_path / "aidocking"
    build_aidocking_v2_root(
        raw_root=raw,
        output_root=out,
        dataset="apo2mol",
        release="fixture-semantic-recovery",
    )
    sample_manifest_path = (
        out / "samples" / "semantic-recovery" / "artifact_manifest.json"
    )
    broken_manifest = json.loads(sample_manifest_path.read_text(encoding="utf-8"))
    broken_manifest["ligand_atom_order_uid"] = "semantic-mismatch"
    sample_manifest_path.write_text(
        json.dumps(broken_manifest, sort_keys=True),
        encoding="utf-8",
    )

    repaired = build_aidocking_v2_root(
        raw_root=raw,
        output_root=out,
        dataset="apo2mol",
        release="fixture-semantic-recovery",
        recover_incomplete=True,
    )
    assert repaired["n_published"] == 1
    assert repaired["n_failed"] == 0
    assert list((out / "recovery_history").glob("invalid_root_manifest.*.json"))
    assert list((out / ".quarantine").glob("invalid_published_semantics.*"))
    verify_aidocking_v2_root(out)


def test_strict_invalid_raw_requires_explicit_authority(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    sample = raw / "invalid-ligand"
    sample.mkdir(parents=True)
    _pdb(sample / "receptor_apo_prot.pdb")
    _pdb(sample / "receptor_holo_prot.pdb")
    (sample / "ligand.sdf").write_text("not an sdf\n$$$$\n", encoding="utf-8")
    out = tmp_path / "aidocking"
    with pytest.raises(RuntimeError, match="AIDOCKING_V2_BUILD_FAILED"):
        build_aidocking_v2_root(
            raw_root=raw,
            output_root=out,
            dataset="apo2mol",
            release="fixture-v5",
        )
    report = json.loads((out / "build_report.json").read_text(encoding="utf-8"))
    first_report_bytes = (out / "build_report.json").read_bytes()
    assert "STRICT_INVALID_LIGAND_REQUIRES_VERIFIED_AUTHORITY" in report[
        "failures"
    ][0]["reason"]
    assert not (out / "root_manifest.json").exists()
    with pytest.raises(RuntimeError, match="AIDOCKING_V2_BUILD_FAILED"):
        build_aidocking_v2_root(
            raw_root=raw,
            output_root=out,
            dataset="apo2mol",
            release="fixture-v5",
            recover_incomplete=True,
        )
    history_reports = list((out / "recovery_history").glob("build_report.*.json"))
    assert len(history_reports) == 1
    assert history_reports[0].read_bytes() == first_report_bytes


def test_strict_invalid_raw_can_publish_only_with_verified_raw_coordinate_map(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw_apobind"
    sample = raw / "1abc"
    sample.mkdir(parents=True)
    _pdb(sample / "1abc_apo.pdb")
    _pdb(sample / "1abc_protein_nowat.pdb")
    raw_ligand = sample / "1abc_ligand.sdf"
    _write_tetravalent_nitrogen_sdf(raw_ligand, formal_charge=0)

    recovered = tmp_path / "recovered_ligand.sdf"
    _write_tetravalent_nitrogen_sdf(recovered, formal_charge=1)
    entry = tmp_path / "1abc.cif"
    ccd = tmp_path / "LIG.cif"
    entry.write_text("entry", encoding="utf-8")
    ccd.write_text("ccd", encoding="utf-8")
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
    authority = AuthorityRecord(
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
        authority_manifest_sha256="",
        **paths,
    )
    row = {
        field: getattr(authority, field)
        for field in AuthorityRecord.__dataclass_fields__
        if field != "authority_manifest_sha256"
    }
    row["authority_evidence_uid"] = _expected_authority_evidence_uid(
        authority,
        resolved_paths=paths,
    )
    authority_manifest = tmp_path / "authority.jsonl"
    authority_manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")

    out = tmp_path / "aidocking"
    summary = build_aidocking_v2_root(
        raw_root=raw,
        output_root=out,
        dataset="apobind",
        release="fixture-v5",
        authority_manifest=authority_manifest,
    )
    assert summary["n_published"] == 1
    provenance = json.loads(
        (out / "samples" / "1abc" / "provenance.json").read_text(
            encoding="utf-8"
        )
    )
    assert provenance["target_artifact_to_raw_atom"] == mapping
    assert provenance["artifact_raw_coordinate_max_error_angstrom"] == 0.0
    assert provenance["ligand_decision_status"] == (
        LigandDecisionStatus.CCD_RECOVERED_UNIQUE_OFFICIAL_REVALIDATED.value
    )
    verify_aidocking_v2_root(out)


def test_candidate_audit_reports_actual_multirecord_count(tmp_path: Path) -> None:
    first = tmp_path / "first.sdf"
    second = tmp_path / "second.sdf"
    _sdf(first, "CCO")
    _sdf(second, "CCN")
    combined = tmp_path / "combined.sdf"
    combined.write_bytes(first.read_bytes() + second.read_bytes())
    result, mol = parse_ligand_identity(combined)
    assert mol is None
    assert result.status == "RECORD_COUNT_INVALID"
    assert result.record_count == 2


@dataclass(frozen=True)
class _HoloOnlyAdapter:
    dataset_id: str = "fixture_holo_only"
    protocol: str = "fixture-holo-only-explicit-layout-v1"

    def discover_sample(self, sample_dir: str | Path, *, release: str):
        sample = Path(sample_dir)
        protein = sample / "receptor.pdb"
        ligand = sample / "ligand.sdf"
        reason = (
            DiscoveryReason.OK
            if protein.is_file() and ligand.is_file()
            else DiscoveryReason.MISSING_HOLO
        )
        return build_candidate_record(
            dataset=self.dataset_id,
            release=release,
            raw_sample_id=sample.name,
            component_identity="DATASET_SINGLE_LIGAND_SLOT",
            component_identity_kind="DATASET_SINGLE_LIGAND_SLOT",
            sample_uid_status="DATASET_ROLE_VALIDATED",
            reason=reason,
            apo=None,
            apo_added=None,
            holo=protein if protein.is_file() else None,
            ligand=ligand if ligand.is_file() else None,
            holo_candidates=(protein,),
            ligand_candidates=(ligand,),
            protein_input=protein if protein.is_file() else None,
            protein_target=None,
            protein_input_state=ProteinInputState.HOLO,
            docking_capability=DockingCapability.RIGID_HOLO_RECEPTOR,
            dataset_adapter_protocol=self.protocol,
        )


def test_future_holo_only_adapter_publishes_rigid_aidocking(tmp_path: Path) -> None:
    register_dataset_adapter(_HoloOnlyAdapter(), replace=True)
    raw = tmp_path / "raw"
    sample = raw / "rigid1"
    sample.mkdir(parents=True)
    _pdb(sample / "receptor.pdb", with_hetero=True)
    _sdf(sample / "ligand.sdf", "CCO")
    out = tmp_path / "aidocking"
    summary = build_aidocking_v2_root(
        raw_root=raw,
        output_root=out,
        dataset="fixture_holo_only",
        release="fixture-v1",
    )
    assert summary["n_published"] == 1
    published = out / "samples" / "rigid1"
    assert (published / "input" / "holo.pdb").is_file()
    assert not (published / "input" / "apo.pdb").exists()
    assert not (published / "target" / "holo.pdb").exists()
    manifest = json.loads(
        (published / "artifact_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["docking_capability"] == "RIGID_HOLO_RECEPTOR"
    assert manifest["protein_input_state"] == "HOLO"
    verify_aidocking_v2_root(out)


def _successful_supervisor_fixture_task(payload, *, stage_callback=None):
    raw_id = str(payload[0].raw_sample_id)
    if stage_callback is not None:
        stage_callback("fixture")
    return True, {"raw_sample_id": raw_id}


@pytest.mark.skipif(os.name == "nt", reason="test relies on Linux fork semantics")
def test_bounded_worker_recycle_waits_for_final_result(monkeypatch) -> None:
    monkeypatch.setattr(
        aidocking_module,
        "_publish_aidocking_task",
        _successful_supervisor_fixture_task,
    )
    tasks = [
        (SimpleNamespace(raw_sample_id=f"sample-{index}"),)
        for index in range(12)
    ]
    results, report = _run_aidocking_tasks_bounded(
        tasks,
        workers=3,
        sample_timeout_sec=30.0,
        supervisor_poll_sec=0.01,
        terminate_grace_sec=1.0,
        max_tasks_per_worker=2,
        progress_every=100,
    )
    assert len(results) == len(tasks)
    assert all(ok for ok, _payload in results.values())
    assert report["worker_crash_n"] == 0
    # Exact retirement count is scheduler-dependent: a faster replacement can
    # receive another task while another worker is still completing its first.
    # The contract is that retirement occurs without losing a final result or
    # being counted as a crash.
    assert report["worker_recycle_n"] > 0
