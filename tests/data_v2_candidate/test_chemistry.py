from pathlib import Path

from multiflowdock.data_v2_candidate.chemistry import (
    compare_ligand_chemistry,
    identity_graph_from_mol,
    parse_ligand_identity,
)


def test_charge_bond_stereo_fragment_changes(chemistry_pairs):
    charge = compare_ligand_chemistry(
        chemistry_pairs["charge_source"], chemistry_pairs["charge_legacy"]
    )
    assert charge["charge_changed"] is True

    bond = compare_ligand_chemistry(
        chemistry_pairs["bond_source"], chemistry_pairs["bond_legacy"]
    )
    assert bond["bond_order_changed"] is True
    assert bond["atom_map_status"] == "CONNECTIVITY_ISOMORPHISM_BOND_ORDER_IGNORED"

    stereo = compare_ligand_chemistry(
        chemistry_pairs["stereo_source"], chemistry_pairs["stereo_legacy"]
    )
    assert stereo["stereo_changed"] is True

    fragment = compare_ligand_chemistry(
        chemistry_pairs["fragment_source"], chemistry_pairs["fragment_legacy"]
    )
    assert fragment["fragment_changed"] is True


def test_identity_only_graph_does_not_require_conformer(chemistry_pairs):
    result, mol = parse_ligand_identity(chemistry_pairs["bond_source"])
    assert result.status == "STRICT_OK"
    assert mol.GetNumConformers() == 0
    graph = identity_graph_from_mol(mol)
    assert graph["identity_graph_status"] == "IDENTITY_ONLY_NO_CONFORMER_REQUIRED"
    assert len(graph["lig_atom_atomic_num"]) == 2

