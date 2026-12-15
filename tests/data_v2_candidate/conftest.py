from __future__ import annotations

from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Geometry import Point3D
from rdkit.Chem import rdDepictor


def write_sdf(path: Path, smiles: str, coords: list[tuple[float, float, float]] | None = None) -> Path:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    n = mol.GetNumAtoms()
    if coords is None:
        coords = [(float(i), float((i * 7) % 3), float((i * 11) % 5)) for i in range(n)]
    assert len(coords) == n
    conf = Chem.Conformer(n)
    for i, xyz in enumerate(coords):
        conf.SetAtomPosition(i, Point3D(*map(float, xyz)))
    mol.AddConformer(conf, assignId=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(path))
    writer.write(mol)
    writer.close()
    return path



def write_stereo_sdf(path: Path, smiles: str) -> Path:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    rdDepictor.Compute2DCoords(mol)
    Chem.WedgeMolBonds(mol, mol.GetConformer())
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(path))
    writer.write(mol)
    writer.close()
    return path


def pdb_atom_line(serial: int, atom: str, res: str, chain: str, resseq: int, x: float, y: float, z: float, elem: str) -> str:
    return (
        f"ATOM  {serial:5d} {atom:^4s} {res:>3s} {chain:1s}{resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{20.00:6.2f}          {elem:>2s}\n"
    )


def write_protein(path: Path, residues: list[str], *, chain: str = "A", offset: float = 0.0) -> Path:
    lines = []
    serial = 1
    for i, res in enumerate(residues, start=1):
        base = offset + i * 3.8
        for atom, dx, elem in (("N", 0.0, "N"), ("CA", 1.2, "C"), ("C", 2.4, "C"), ("O", 3.0, "O"), ("CB", 1.2, "C")):
            lines.append(pdb_atom_line(serial, atom, res, chain, i, base + dx, 0.0, 0.0, elem))
            serial += 1
    lines.append("END\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")
    return path


@pytest.fixture
def synthetic_roots(tmp_path: Path):
    apo2 = tmp_path / "apo2mol"
    good = apo2 / "good_a2m"
    write_protein(good / "receptor_apo_prot.pdb", ["ALA", "GLY", "SER"])
    write_protein(good / "receptor_holo_prot.pdb", ["ALA", "GLY", "SER"], offset=0.2)
    write_sdf(good / "ligand.sdf", "CCO", [(0, 0, 0), (1.5, 0, 0), (2.8, 0, 0)])

    amb = apo2 / "ambiguous_ligand"
    write_protein(amb / "receptor_apo_prot.pdb", ["ALA"])
    write_protein(amb / "receptor_holo_prot.pdb", ["ALA"])
    write_sdf(amb / "one.sdf", "CC")
    write_sdf(amb / "two.sdf", "CO")

    missing = apo2 / "missing_holo"
    write_protein(missing / "receptor_apo_prot.pdb", ["ALA"])
    write_sdf(missing / "ligand.sdf", "CC")

    apob = tmp_path / "apobind"
    goodb = apob / "1abc"
    write_protein(goodb / "1abc_apo.pdb", ["ALA", "GLY", "SER"])
    write_protein(goodb / "1abc_apo_added.pdb", ["ALA", "GLY", "SER"])
    write_protein(goodb / "1abc_protein_nowat.pdb", ["ALA", "GLY", "SER"], offset=0.3)
    write_sdf(goodb / "1abc_ligand.sdf", "CCO", [(0, 0, 0), (1.5, 0, 0), (2.8, 0, 0)])

    ambh = apob / "2abc"
    write_protein(ambh / "2abc_apo.pdb", ["ALA"])
    write_protein(ambh / "2abc_protein_nowat.pdb", ["ALA"])
    write_protein(ambh / "2abc_protein.pdb", ["ALA"])
    write_sdf(ambh / "2abc_ligand.sdf", "CC")

    wrong = apob / "3abc"
    write_protein(wrong / "3abc_apo.pdb", ["ALA"])
    write_protein(wrong / "3abc_protein_nowat.pdb", ["ALA"])
    write_sdf(wrong / "not_the_target.sdf", "CC")

    return {"apo2mol": apo2, "apobind": apob, "tmp": tmp_path}


@pytest.fixture
def chemistry_pairs(tmp_path: Path):
    root = tmp_path / "chem"
    return {
        "charge_source": write_sdf(root / "charge_source.sdf", "C[NH3+]"),
        "charge_legacy": write_sdf(root / "charge_legacy.sdf", "CN"),
        "bond_source": write_sdf(root / "bond_source.sdf", "C=C"),
        "bond_legacy": write_sdf(root / "bond_legacy.sdf", "CC"),
        "stereo_source": write_stereo_sdf(root / "stereo_source.sdf", "F[C@](Cl)(Br)I"),
        "stereo_legacy": write_stereo_sdf(root / "stereo_legacy.sdf", "F[C@@](Cl)(Br)I"),
        "fragment_source": write_sdf(root / "fragment_source.sdf", "CC.O"),
        "fragment_legacy": write_sdf(root / "fragment_legacy.sdf", "CCO"),
    }


@pytest.fixture
def authoritative_fixture(tmp_path: Path):
    root = tmp_path / "authority"
    root.mkdir()
    coords = [(0.0, 0.0, 0.0), (1.5, 0.0, 0.0), (2.8, 0.0, 0.0)]
    sdf = write_sdf(root / "ligand.sdf", "CCO", coords)
    entry = root / "1abc.cif"
    entry.write_text(
        """data_1abc
loop_
_entity.id
_entity.type
1 polymer
2 non-polymer
loop_
_pdbx_entity_nonpoly.entity_id
_pdbx_entity_nonpoly.name
_pdbx_entity_nonpoly.comp_id
2 'TEST LIGAND' LIG
loop_
_struct_asym.id
_struct_asym.entity_id
A 1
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
X 2 LIG C2 C 1.5 0.0 0.0
X 2 LIG O1 O 2.8 0.0 0.0
""",
        encoding="utf-8",
    )
    ccd_root = root / "ccd"
    ccd_root.mkdir()
    (ccd_root / "LIG.cif").write_text(
        """data_LIG
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_stereo_config
C1 C 0 N
C2 C 0 N
O1 O 0 N
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
_chem_comp_bond.pdbx_stereo_config
C1 C2 SING N N
C2 O1 SING N N
""",
        encoding="utf-8",
    )
    index = root / "entry_index.tsv"
    index.write_text(f"raw_sample_id\tentry_mmcif_path\n1abc\t{entry}\n", encoding="utf-8")
    return {"sdf": sdf, "entry": entry, "ccd_root": ccd_root, "index": index}

