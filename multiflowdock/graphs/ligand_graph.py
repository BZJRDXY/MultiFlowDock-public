from __future__ import annotations
import numpy as np
from rdkit import Chem
from multiflowdock.chemistry.ligand import (
    ensure_3d,
    atom_features,
    bond_features,
    rotatable_bonds,
    build_torsion_groups,
    torsion_dihedral_quads,
    get_conformer_coords,
    ROTATABLE_BOND_SMARTS,
)

def build_ligand_graph(mol: Chem.Mol) -> dict:
    ensure_3d(mol)
    pos_crystal = get_conformer_coords(mol).astype(np.float32)
    x_atom = atom_features(mol)
    edge_index, edge_attr = bond_features(mol)
    rot_b = rotatable_bonds(mol)
    # Build deterministic oriented torsion groups; this is the canonical torsion DOF definition.
    tgroups = build_torsion_groups(mol, rot_b)
    quads = torsion_dihedral_quads(mol, tgroups)

    # Canonical torsion fields (stable schema):
    # - rotatable_bonds: oriented axis endpoints [T,2] aligned with torsion_groups order
    # - torsion_groups: list[list[int]] rotating-side atom indices (b-side component), aligned with rotatable_bonds
    # - torsion_dihedral_quads: [T,4] (may contain -1 rows if i/j unavailable)
    rot_b_oriented = np.asarray([g.bond for g in tgroups], dtype=np.int64).reshape(-1, 2)
    torsion_groups = [list(map(int, g.group)) for g in tgroups]

    # Optional metadata for debugging/auditing; safe to ignore in training/inference.
    torsion_groups_meta = [
        {
            "bond": [int(g.bond[0]), int(g.bond[1])],
            "group": [int(x) for x in g.group],
            "root_atom": int(getattr(g, "root_atom", 0)),
            "axis_sign": int(getattr(g, "axis_sign", 1)),
        }
        for g in tgroups
    ]

    return {
        "lig_atom_pos_crystal": pos_crystal,
        "lig_atom_feat": x_atom,
        "lig_bond_edge_index": edge_index,
        "lig_bond_edge_attr": edge_attr,
        "rotatable_bonds": rot_b_oriented,
        "torsion_groups": torsion_groups,
        "torsion_groups_meta": torsion_groups_meta,
        "torsion_dihedral_quads": quads,
        "rotatable_bond_smarts": ROTATABLE_BOND_SMARTS,
    }
