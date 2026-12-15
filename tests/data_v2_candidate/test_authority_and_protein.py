from multiflowdock.data_v2_candidate.mmcif_ccd import (
    audit_ccd_recovery_feasibility,
    enumerate_nonpolymer_instances,
)
from multiflowdock.data_v2_candidate.protein_audit import audit_raw_apo_vs_added


def test_authoritative_mmcif_nonpolymer_and_ccd(authoritative_fixture):
    instances = enumerate_nonpolymer_instances(authoritative_fixture["entry"])
    assert len(instances) == 1
    assert instances[0].comp_id == "LIG"
    result = audit_ccd_recovery_feasibility(
        raw_ligand_sdf=authoritative_fixture["sdf"],
        entry_mmcif=authoritative_fixture["entry"],
        ccd_root=authoritative_fixture["ccd_root"],
    )
    assert result["status"] == "RECOVERABLE_CANDIDATE_UNIQUE"
    assert result["candidate_count"] == 1
    success = [x for x in result["examples"] if x.get("status") == "CHEMISTRY_AND_COORDINATE_CANDIDATE"]
    assert success and success[0]["best_rmsd"] < 1e-6


def test_missing_authority_is_not_evaluated(authoritative_fixture):
    result = audit_ccd_recovery_feasibility(
        raw_ligand_sdf=authoritative_fixture["sdf"],
        entry_mmcif=None,
        ccd_root=None,
    )
    assert result["status"] == "NOT_EVALUATED_MISSING_SOURCE"
    assert result["missing_sources"] == [
        "AUTHORITATIVE_ENTRY_MMCIF",
        "AUTHORITATIVE_CCD_MMCIF",
    ]


def test_current_producer_mapping_evidence(synthetic_roots):
    d = synthetic_roots["apobind"] / "1abc"
    result = audit_raw_apo_vs_added(
        raw_apo=d / "1abc_apo.pdb",
        apo_added=d / "1abc_apo_added.pdb",
        holo=d / "1abc_protein_nowat.pdb",
    )
    raw = result["raw_apo_to_holo_mapping"]
    assert raw["status"] == "OK"
    assert raw["mapped_residue_fraction"] == 1.0
    assert raw["mapped_atom_name_fraction"] == 1.0
    assert result["scope_boundary"] == "DATA_EVIDENCE_ONLY_NO_PROTEIN_MOTION_DECISION"


def test_mapping_failure_is_explicit(tmp_path):
    from tests.data_v2_candidate.conftest import write_protein

    apo = write_protein(tmp_path / "apo.pdb", ["ALA", "GLY", "SER"])
    holo = write_protein(tmp_path / "holo.pdb", ["TRP", "TYR", "PHE"], chain="Z")
    result = audit_raw_apo_vs_added(raw_apo=apo, apo_added=None, holo=holo)
    raw = result["raw_apo_to_holo_mapping"]
    assert raw["status"] == "OK"
    assert raw["mapped_residue_fraction"] == 0.0
    assert result["apo_added_to_holo_mapping"]["status"] == "NOT_EVALUATED_MISSING_SOURCE"


def test_ccd_stereo_annotation_is_not_interpreted_as_rdkit_chiral_tag(tmp_path):
    from multiflowdock.data_v2_candidate.mmcif_ccd import ccd_heavy_mol_and_atom_ids

    ccd = tmp_path / "STR.cif"
    ccd.write_text(
        """data_STR
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_stereo_config
C1 C 0 R
F1 F 0 N
CL1 CL 0 N
BR1 BR 0 N
I1 I 0 N
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
_chem_comp_bond.pdbx_stereo_config
C1 F1 SING N N
C1 CL1 SING N N
C1 BR1 SING N N
C1 I1 SING N N
""",
        encoding="utf-8",
    )
    mol, _, meta = ccd_heavy_mol_and_atom_ids(ccd, "STR")
    assert meta["ccd_atom_stereo_annotations"] == {"C1": "R"}
    assert meta["stereo_interpretation_status"].startswith("UNRESOLVED")
    assert all(str(a.GetChiralTag()) == "CHI_UNSPECIFIED" for a in mol.GetAtoms())


def test_authoritative_instance_duplicate_atom_ids_are_ambiguous(tmp_path, authoritative_fixture):
    entry = tmp_path / "duplicate.cif"
    entry.write_text(
        """data_dup
loop_
_entity.id
_entity.type
2 non-polymer
loop_
_pdbx_entity_nonpoly.entity_id
_pdbx_entity_nonpoly.name
_pdbx_entity_nonpoly.comp_id
2 'TEST LIGAND' LIG
loop_
_struct_asym.id
_struct_asym.entity_id
X 2
loop_
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_comp_id
_atom_site.label_atom_id
_atom_site.type_symbol
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
X 2 LIG C1 C 0.0 0.0 0.0
X 2 LIG C1 C 0.1 0.0 0.0
X 2 LIG C2 C 1.5 0.0 0.0
X 2 LIG O1 O 2.8 0.0 0.0
""",
        encoding="utf-8",
    )
    instances = enumerate_nonpolymer_instances(entry)
    assert len(instances) == 1
    assert instances[0].status == "ATOM_ID_AMBIGUITY"
    result = audit_ccd_recovery_feasibility(
        raw_ligand_sdf=authoritative_fixture["sdf"],
        entry_mmcif=entry,
        ccd_root=authoritative_fixture["ccd_root"],
    )
    assert result["status"] == "NO_RECOVERY_CANDIDATE"
    assert result["examples"][0]["status"] == "AUTHORITATIVE_INSTANCE_ATOM_ID_AMBIGUITY"


def test_protein_parser_failure_is_recorded_not_raised(tmp_path, monkeypatch):
    import multiflowdock.data_v2_candidate.protein_audit as module

    apo = tmp_path / "apo.pdb"
    holo = tmp_path / "holo.pdb"
    apo.write_text("BROKEN\n", encoding="utf-8")
    holo.write_text("BROKEN\n", encoding="utf-8")

    def fail(_path):
        raise ValueError("synthetic parser failure")

    monkeypatch.setattr(module, "read_residue_atom_table", fail)
    result = module.audit_raw_apo_vs_added(raw_apo=apo, apo_added=None, holo=holo)
    assert result["raw_apo_source"]["status"] == "PARSER_FAIL"
    assert result["raw_apo_to_holo_mapping"]["status"] == "PARSER_OR_MAPPING_FAIL"
    assert "synthetic parser failure" in result["raw_apo_to_holo_mapping"]["error"]

