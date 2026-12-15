from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from multiflowdock.posebusters_targets import prepare_posebusters_targets
from multiflowdock.plinder_apo_discovery import inspect_pdbbind_targets


def fixture(tmp_path):
    members, official = tmp_path / "members", tmp_path / "official"
    members.mkdir()
    folder = official / "1ABC_XYZ"
    folder.mkdir(parents=True)
    (members / "1abc_XYZ.pdb").write_text("membership only", encoding="utf-8")
    (folder / "1ABC_XYZ_protein.pdb").write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n",
        encoding="utf-8")
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(mol, randomSeed=7) == 0
    for suffix in ("ligand", "ligands", "ligand_start_conf"):
        with Chem.SDWriter(str(folder / f"1ABC_XYZ_{suffix}.sdf")) as writer:
            writer.write(mol)
    return members, official, folder, mol


def test_explicit_official_files_use_shared_chemistry(tmp_path):
    members, official, folder, _ = fixture(tmp_path)
    rows, sources = prepare_posebusters_targets(members, official, expected_n=1)
    evidence, layout = inspect_pdbbind_targets(None, ["1abc"], target_files=sources)
    assert rows[0]["issues"] == []
    assert rows[0]["exact_target_instance_confirmed"] is False
    assert evidence["1abc"]["canonical_isomeric_smiles"] == ["CCO"]
    assert evidence["1abc"]["contact_author_chain_hints_within_6A"] == ["A"]
    assert layout["source"] == "explicit_target_files"
    assert str(folder.resolve()) in sources["1abc"]["sample_dir"]


def test_ambiguous_singular_never_replaced_by_plural(tmp_path):
    members, official, folder, mol = fixture(tmp_path)
    with Chem.SDWriter(str(folder / "1ABC_XYZ_ligand.sdf")) as writer:
        writer.write(mol)
        writer.write(mol)
    rows, sources = prepare_posebusters_targets(members, official, expected_n=1)
    assert sources["1abc"]["ligand"] == []
    assert "SINGULAR_LIGAND_UNUSABLE_OR_AMBIGUOUS" in rows[0]["issues"]
    assert rows[0]["sdf_inventory"]["ligands"]["record_n"] == 1


def test_missing_case_retained_for_discovery(tmp_path):
    members, official, _, _ = fixture(tmp_path)
    (members / "2def_ABC.pdb").write_text("", encoding="utf-8")
    rows, sources = prepare_posebusters_targets(members, official, expected_n=2)
    assert len(rows) == 2
    assert len(rows[1]["issues"]) == 2
    assert sources["2def"]["protein"] == []


def test_duplicate_pdb_does_not_merge_instances(tmp_path):
    members, official, _, _ = fixture(tmp_path)
    (members / "1abc_ABC.pdb").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="DUPLICATE_PDB"):
        prepare_posebusters_targets(members, official, expected_n=2)


def test_explicit_source_ids_must_match(tmp_path):
    with pytest.raises(ValueError, match="EXPLICIT_TARGET_IDS_MISMATCH"):
        inspect_pdbbind_targets(None, ["1abc"], target_files={})
