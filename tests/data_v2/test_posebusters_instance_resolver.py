from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem
import pytest

from multiflowdock.posebusters_targets import resolve_posebusters_ligand_instance


def _pdb_atom(record, serial, name, resname, chain, resid, xyz, element):
    return (f"{record:<6}{serial:5d} {name:^4s} {resname:>3s} {chain:1s}"
            f"{resid:4d}    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}"
            f"  1.00 20.00          {element:>2s}\n")


def test_official_singular_coordinates_choose_instance_not_nearest_chain(tmp_path: Path):
    mol = Chem.MolFromSmiles("CCO")
    assert mol is not None
    assert AllChem.EmbedMolecule(mol, randomSeed=11) == 0
    official = tmp_path / "1ABC_LIG_ligand.sdf"
    with Chem.SDWriter(str(official)) as writer:
        writer.write(mol)
    positions = [tuple(float(value) for value in mol.GetConformer().GetAtomPosition(i))
                 for i in range(mol.GetNumAtoms())]
    raw = tmp_path / "1abc_complex.pdb"
    lines = [_pdb_atom("ATOM", 1, "CA", "ALA", "B", 1, positions[0], "C")]
    serial = 2
    # A is a different copy, deliberately closer to an arbitrary protein-chain
    # heuristic but not the official singular ligand coordinates.
    for xyz, name, element in zip(positions, ("C1", "C2", "O1"), ("C", "C", "O")):
        lines.append(_pdb_atom("HETATM", serial, name, "LIG", "A", 201,
                               (xyz[0] + 20.0, xyz[1], xyz[2]), element))
        serial += 1
    for xyz, name, element in zip(positions, ("C1", "C2", "O1"), ("C", "C", "O")):
        lines.append(_pdb_atom("HETATM", serial, name, "LIG", "B", 201, xyz, element))
        serial += 1
    lines.append("END\n")
    raw.write_text("".join(lines), encoding="ascii")

    result = resolve_posebusters_ligand_instance(raw, official, "LIG")

    assert result["status"] == "EXACT"
    assert result["auth_chain_id"] == "B"
    assert result["auth_residue_id"].strip() == "201"
    # PDB text stores coordinates to 0.001 A in this synthetic fixture.
    assert result["coordinate_match_rmsd_a"] < 1e-3
    assert result["contact_polymer_chains"] == ["B"]

    from tools.audit_local_apo_pocket_occupancy import _load_posebusters_holo
    named_raw = tmp_path / "1abc_LIG.pdb"
    named_raw.write_text(raw.read_text())
    holo, meta = _load_posebusters_holo(named_raw, "B", official)
    assert set(holo["chains"]) == {"B"}
    assert meta["canonical_instance_resolution"]["auth_chain_id"] == "B"

    from tools.refine_experimental_apo_results import load_official_posebusters_holo
    batch_holo, batch_meta = load_official_posebusters_holo('1abc', tmp_path, tmp_path)
    assert set(batch_holo['chains']) == {'B'}
    assert batch_meta['canonical_instance_resolution']['auth_chain_id'] == 'B'

    from multiflowdock.posebusters_targets import _sdf_heavy_atoms
    duplicate = tmp_path / "two.sdf"
    duplicate.write_text(official.read_text() * 2)
    with pytest.raises(ValueError, match="RECORD_COUNT"):
        _sdf_heavy_atoms(duplicate)

    # Model 2 is the unique exact instance. Contacts must use that same model.
    model_one = [_pdb_atom("ATOM", 1, "CA", "ALA", "A", 1, positions[0], "C")]
    for i, (xyz, name, element) in enumerate(zip(positions, ("C1", "C2", "O1"), ("C", "C", "O")), 2):
        model_one.append(_pdb_atom("HETATM", i, name, "LIG", "A", 201,
                                  (xyz[0]+20, xyz[1], xyz[2]), element))
    named_raw.write_text("MODEL        1\n" + "".join(model_one) + "ENDMDL\nMODEL        2\n" + "".join(lines[:-1]) + "ENDMDL\nEND\n")
    result = resolve_posebusters_ligand_instance(named_raw, official, "LIG")
    assert result["model"] == 2
    assert result["contact_polymer_chains"] == ["B"]
    holo, meta = _load_posebusters_holo(named_raw, "B", official)
    assert set(holo["chains"]) == {"B"}


def test_cli_missing_official_directory_fails_before_output(tmp_path, monkeypatch):
    import json
    import sys
    from tools.audit_local_apo_pocket_occupancy import main
    priority = tmp_path / "priority.jsonl"
    priority.write_text(json.dumps({"dataset":"PoseBustersV2", "target_id":"1abc", "priority_rank":1})+'\n')
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(priority.read_text())
    output = tmp_path / "out.jsonl"
    monkeypatch.setattr(sys, "argv", ["audit", "--priority", str(priority), "--target-ledger", str(ledger),
                                     "--apo-dir", str(tmp_path), "--output", str(output)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert not output.exists()
