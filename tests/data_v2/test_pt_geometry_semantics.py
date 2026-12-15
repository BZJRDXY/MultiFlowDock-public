"""Regression coverage for pre-production covalent/chi/torsion semantic repairs."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from multiflowdock.chemistry.protein_bonds import build_apo_protein_bonds, sequence_adjacent
from multiflowdock.data_v2.pt_schema_v2 import (
    build_ligand_torsion_targets, build_protein_geometry_input,
    validate_ligand_torsion_targets, validate_protein_geometry_input,
)
from scripts.check_pt_v2_schema_v5_contract import (
    _atom_payload, check_arg_chi4_period_contract, check_covalent_authority_contract,
    check_ligand_torsion_validity_contract,
)


FIXTURE = Path(__file__).parent / "fixtures/minimal_ser_ala.pdb"


@pytest.mark.parametrize("check", [check_arg_chi4_period_contract, check_covalent_authority_contract,
                                   check_ligand_torsion_validity_contract])
def test_executable_semantic_contracts(check):
    check()


@pytest.mark.parametrize("record", ["conect", "link"])
def test_explicit_crosslink_is_retained_and_disables_action(tmp_path, record):
    payload = _atom_payload()
    payload["prot_atom_serial"] = np.arange(1, 9)
    if record == "conect":
        line = "CONECT    4    6"
    else:
        line = list(" " * 80)
        for lo, text in ((0, "LINK  "), (12, " CB "), (17, "SER"), (21, "A"), (22, "   1"),
                         (42, " N  "), (47, "ALA"), (51, "A"), (52, "   2")):
            line[lo:lo + len(text)] = text
        line = "".join(line)
    path = tmp_path / "apo.pdb"
    path.write_text(FIXTURE.read_text(encoding="utf-8") + line + "\n", encoding="utf-8")
    atom, flex = build_protein_geometry_input(payload, apo_pdb=path)
    edges = atom["prot_atom_bond_index"].T.tolist()
    assert [3, 5] in edges
    assert atom["prot_atom_bond_source"][edges.index([3, 5])] == f"pdb_{record}"
    assert flex["prot_res_frame_action_valid"].tolist() == [0, 0]
    assert flex["prot_chi_action_valid"].tolist() == [0]


@pytest.mark.parametrize("boundary", ["number_gap", "ter", "chain"])
def test_close_cn_does_not_override_sequence_boundary(tmp_path, boundary):
    payload = _atom_payload()
    text = FIXTURE.read_text(encoding="utf-8")
    if boundary == "number_gap":
        payload["prot_res_ids"][1] = "A:5:_:ALA"
        payload["prot_atom_resseq"][5:] = 5
        text = text.replace("ALA A   2", "ALA A   5")
    elif boundary == "chain":
        payload["prot_res_ids"][1] = "B:2:_:ALA"
        payload["prot_atom_chain"][5:] = ["B"] * 3
        text = text.replace("ALA A   2", "ALA B   2")
    else:
        text = text.replace("ATOM      6", "TER\nATOM      6")
    path = tmp_path / "apo.pdb"
    path.write_text(text, encoding="utf-8")
    atom, flex = build_protein_geometry_input(payload, apo_pdb=path)
    assert atom["prot_peptide_res_pair_index"].shape == (2, 0)
    assert [2, 5] not in atom["prot_atom_bond_index"].T.tolist()
    assert atom["prot_chain_break_after"].tolist() == [1, 1]
    assert flex["prot_chi_action_valid"].tolist() == [1]


@pytest.mark.parametrize("a,b,expected", [
    (("A", 1, "_"), ("A", 1, "A"), True),
    (("A", 1, "A"), ("A", 1, "B"), True),
    (("A", 1, "B"), ("A", 2, "_"), True),
    (("A", 1, "_"), ("A", 1, "B"), False),
    (("A", 1, "_"), ("A", 3, "_"), False),
])
def test_insertion_code_adjacency(a, b, expected):
    assert sequence_adjacent(a, b) is expected


@pytest.mark.parametrize("explicit,distance,expected", [(False, 2.05, True), (False, 8., False), (True, 8., True)])
def test_cys_disulfide_specific_detection_and_explicit_source(tmp_path, explicit, distance, expected):
    payload = {
        "prot_res_ids": ["A:1:_:CYS", "B:1:_:CYS"],
        "prot_atom_pos": np.asarray([[0., 0., 0.], [distance, 0., 0.]]),
        "prot_atom_name": ["SG", "SG"], "prot_atom_chain": ["A", "B"],
        "prot_atom_resseq": [1, 1], "prot_atom_icode": ["_", "_"],
        "prot_atom_resname": ["CYS", "CYS"], "prot_atom_res_index": [0, 1],
        "prot_atom_bond_index": np.zeros((2, 0), dtype=np.int64),
    }
    path = tmp_path / "apo.pdb"
    text = ""
    if explicit:
        line = list(" " * 80)
        for lo, value in ((0, "SSBOND"), (15, "A"), (17, "   1"), (29, "B"), (31, "   1")):
            line[lo:lo + len(value)] = value
        text = "".join(line) + "\n"
    path.write_text(text, encoding="utf-8")
    bonds = build_apo_protein_bonds(payload, apo_pdb=path)
    assert (bonds["prot_atom_bond_index"].shape[1] == 1) is expected
    if expected:
        assert bonds["prot_atom_bond_source"] == ["pdb_ssbond" if explicit else "disulfide_geometry"]


@pytest.mark.parametrize("mutation", ["old_protocol", "unsupported_bond", "incorrect_action", "wrong_period"])
def test_validator_rejects_semantic_tampering(mutation):
    atom, flex = build_protein_geometry_input(_atom_payload(), apo_pdb=FIXTURE)
    if mutation == "old_protocol":
        flex["protein_geometry_input_protocol"] = "old-geometry-protocol"
    elif mutation == "unsupported_bond":
        atom["prot_atom_bond_source"][0] = "rdkit_proximity"
    elif mutation == "incorrect_action":
        flex["prot_res_frame_action_valid"][0] = 0
    else:
        flex["prot_chi_period_rad"][0] = np.pi
    with pytest.raises(ValueError):
        validate_protein_geometry_input(atom, flex)


def _empty_ligand_case():
    xyz = np.zeros((1, 3))
    topology = {"torsion_v2_dihedral_quads": np.zeros((0, 4), dtype=np.int64),
                "torsion_v2_action_valid_mask": np.zeros(0), "lig_atom_pos_seed": xyz}
    reach = {"seed_geometry_valid_mask": np.zeros(0), "target_geometry_valid_mask": np.zeros(0),
             "target_delta_rad": np.zeros(0)}
    return topology, xyz, reach


def test_zero_rotor_target_is_valid_empty_not_missing():
    topology, xyz, reach = _empty_ligand_case()
    target = {**build_ligand_torsion_targets(topology, xyz, xyz, reach),
              "target_lig_atom_pos_holo_apo": xyz, "torsion_v2_reachability": reach}
    validate_ligand_torsion_targets(topology, target)
    assert target["target_lig_torsion_valid"].shape == (0,)


@pytest.mark.parametrize("bad_mask", [None, [1], [[0]], [0.5]])
def test_ligand_recorded_mask_missing_or_malformed_not_coerced(bad_mask):
    topology, xyz, reach = _empty_ligand_case()
    reach["seed_geometry_valid_mask"] = bad_mask
    with pytest.raises(ValueError):
        build_ligand_torsion_targets(topology, xyz, xyz, reach)


def test_ligand_degenerate_target_all_ones_rejected_without_changing_input():
    topology, _, _ = _empty_ligand_case()
    xyz = np.asarray([[0., 1., 0.], [0., 0., 0.], [1., 0., 0.], [1., 1., 0.]])
    topology.update({"torsion_v2_dihedral_quads": np.asarray([[0, 1, 2, 3]]),
                     "torsion_v2_action_valid_mask": np.ones(1), "lig_atom_pos_seed": xyz})
    target_xyz = xyz.copy()
    target_xyz[0] = [-1., 0., 0.]
    reach = {"seed_geometry_valid_mask": [1], "target_geometry_valid_mask": [0], "target_delta_rad": [0.]}
    before = deepcopy(topology)
    target = {**build_ligand_torsion_targets(topology, xyz, target_xyz, reach),
              "target_lig_atom_pos_holo_apo": target_xyz, "torsion_v2_reachability": reach}
    for key in topology:
        assert np.array_equal(topology[key], before[key])
    validate_ligand_torsion_targets(topology, target)
    target["target_lig_torsion_valid"] = [0.0000001]
    with pytest.raises(ValueError, match="MASK_SHAPE_OR_VALUES"):
        validate_ligand_torsion_targets(topology, target)
    reach["target_geometry_valid_mask"] = [1]
    with pytest.raises(ValueError, match="GEOMETRY_MASK_MISMATCH"):
        build_ligand_torsion_targets(topology, xyz, target_xyz, reach)
