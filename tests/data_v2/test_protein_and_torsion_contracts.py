from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rdkit")
pytest.importorskip("torch")
from rdkit import Chem
from rdkit.Chem import AllChem

from multiflowdock.coflowdock.apo2mol import (
    _build_apo_holo_residue_mapping,
    _torsions_from_quads,
    read_residue_atom_table,
)
from multiflowdock.chemistry.ligand import atom_features
from multiflowdock.chemistry.protein import parse_pdb_residues
from multiflowdock.data_v2.pt_schema_v2 import build_protein_geometry_input
from multiflowdock.data_v2.pt_builder import (
    _align_protein_atom_target_order,
    _load_trusted_builder_output,
)


def _res(chain: str, index: int, aa: str = "ALA") -> dict:
    return {
        "chain": chain,
        "resseq": index,
        "icode": "_",
        "resname": aa,
        "has_ca": True,
        "ca": np.asarray([float(index), 0.0, 0.0], dtype=np.float32),
    }


def test_chain_assignment_is_injective() -> None:
    pytest.importorskip("scipy")
    apo = {}
    holo = {}
    graph_keys = []
    for chain in ("A", "B"):
        for index in range(1, 13):
            key = (chain, index, "_")
            apo[key] = _res(chain, index)
            graph_keys.append(key)
    for chain in ("X", "Y"):
        for index in range(1, 13):
            holo[(chain, index, "_")] = _res(chain, index)
    mapping, meta = _build_apo_holo_residue_mapping(apo, holo, graph_keys)
    assert len(mapping) == 24
    assert len(set(mapping.values())) == 24
    assert len(set(meta["chain_map"].values())) == 2
    assert meta["mapping_is_injective"] is True


def test_protein_target_atoms_are_reordered_to_input_physical_order() -> None:
    protein_input = {
        "prot_atom_name": ["N", "CA"],
        "prot_atom_chain": ["A", "A"],
        "prot_atom_resseq": np.asarray([1, 1]),
        "prot_atom_icode": ["", ""],
        "prot_atom_pos_apo": np.asarray([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        "prot_atom_res_index": np.asarray([0, 0]),
    }
    alignment_fields = {
        "protein_atom_keys": ["A:1::CA", "A:1::N"],
        "protein_atom_feat": np.asarray([[20.0], [10.0]]),
        "protein_atom_res_index": np.asarray([0, 0]),
        "protein_atom_is_backbone": np.asarray([1, 1]),
        "protein_atom_is_sidechain": np.asarray([0, 0]),
        "protein_atom_is_donor": np.asarray([0, 1]),
        "protein_atom_is_acceptor": np.asarray([0, 0]),
        "protein_atom_charge": np.asarray([0.0, 0.0]),
        "protein_atom_vdw_r": np.asarray([1.0, 1.0]),
        "protein_atom_vdw_eps": np.asarray([1.0, 1.0]),
        "protein_atom_pos_apo": np.asarray([[2.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        "protein_atom_pos_holo_aligned": np.asarray([[2.0, 1.0, 0.0], [1.0, 1.0, 0.0]]),
        "protein_atom_holo_valid": np.asarray([1, 1]),
    }
    bridge_fields = {
        "cold_protein_atom_keys": list(alignment_fields["protein_atom_keys"]),
        "cold_protein_atom_feat": alignment_fields["protein_atom_feat"].copy(),
        "cold_protein_atom_is_backbone": np.asarray([1, 1]),
        "cold_protein_atom_is_sidechain": np.asarray([0, 0]),
        "cold_protein_atom_is_donor": np.asarray([0, 1]),
        "cold_protein_atom_is_acceptor": np.asarray([0, 0]),
        "cold_protein_atom_charge": np.asarray([0.0, 0.0]),
        "cold_protein_atom_vdw_r": np.asarray([1.0, 1.0]),
        "cold_protein_atom_vdw_eps": np.asarray([1.0, 1.0]),
        "cold_protein_atom_pos_apo": alignment_fields["protein_atom_pos_apo"].copy(),
        "cold_protein_atom_pos_holo_aligned": alignment_fields["protein_atom_pos_holo_aligned"].copy(),
        "cold_protein_atom_valid": np.asarray([1, 1]),
        "cold_protein_atom_res_index": np.asarray([0, 0]),
        "cold_protein_atom_feat_valid": np.asarray([1, 1]),
    }
    aligned, bridge = _align_protein_atom_target_order(
        protein_atom_input=protein_input,
        alignment=alignment_fields,
        bridge=bridge_fields,
    )
    assert aligned["protein_atom_keys"] == ["A:1::N", "A:1::CA"]
    assert bridge["cold_protein_atom_keys"] == ["A:1::N", "A:1::CA"]
    assert np.allclose(aligned["protein_atom_pos_apo"], protein_input["prot_atom_pos_apo"])


def test_partial_same_chain_exact_matches_do_not_block_sequence_alignment() -> None:
    pytest.importorskip("scipy")
    # The holo sequence is identical but its residue numbers are shifted by one.
    # Repeated neighboring residue types create a few coincidental exact keys;
    # those keys must not reserve chain A or coexist with the sequence mapping.
    sequence = [
        "ALA", "ALA", "ALA", "CYS", "ASP", "GLU", "PHE", "GLY",
        "HIS", "ILE", "ILE", "LYS", "LEU", "MET", "ASN", "PRO",
        "GLN", "ARG", "SER", "THR",
    ]
    apo = {}
    holo = {}
    graph_keys = []
    for index, residue_name in enumerate(sequence, start=1):
        key = ("A", index, "_")
        apo[key] = _res("A", index, residue_name)
        graph_keys.append(key)
        holo[("A", index + 1, "_")] = _res("A", index + 1, residue_name)

    mapping, meta = _build_apo_holo_residue_mapping(apo, holo, graph_keys)

    assert len(mapping) == len(sequence)
    assert len(set(mapping.values())) == len(sequence)
    assert mapping[("A", 1, "_")] == ("A", 2, "_")
    assert mapping[("A", 20, "_")] == ("A", 21, "_")
    assert meta["common_res_ratio"] == pytest.approx(1.0)
    assert meta["chain_scores"]["A"]["method"] == (
        "sequence_alignment_injective_assignment"
    )


def _pdb_line(serial: int, atom: str, altloc: str, occupancy: float, x: float) -> str:
    return (
        f"ATOM  {serial:5d} {atom:>4s}{altloc:1s}ALA A   1    "
        f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}{occupancy:6.2f}{20.0:6.2f}          C \n"
    )


def test_altloc_selection_is_residue_level(tmp_path: Path) -> None:
    pdb = tmp_path / "altloc.pdb"
    pdb.write_text(
        _pdb_line(1, "N", "A", 0.40, 1.0)
        + _pdb_line(2, "N", "B", 0.60, 11.0)
        + _pdb_line(3, "CA", "A", 0.40, 2.0)
        + _pdb_line(4, "CA", "B", 0.60, 12.0)
        + _pdb_line(5, "C", "", 1.00, 3.0),
        encoding="utf-8",
    )
    residue = read_residue_atom_table(pdb)[("A", 1, "_")]
    assert residue["selected_altloc"] == "B"
    assert residue["atoms"]["N"][0] == pytest.approx(11.0)
    assert residue["atoms"]["CA"][0] == pytest.approx(12.0)
    assert residue["atoms"]["C"][0] == pytest.approx(3.0)


def test_collinear_quad_is_not_valid() -> None:
    coords = np.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    values, valid = _torsions_from_quads(coords, np.asarray([[0, 1, 2, 3]]))
    assert values.tolist() == [0.0]
    assert valid.tolist() == [0]


def test_ligand_hbond_features_use_valid_rdkit_patterns() -> None:
    # Acetamide: carbonyl oxygen is an acceptor; amide nitrogen is a donor but
    # not an acceptor under RDKit's Lipinski atom definitions.
    mol = Chem.MolFromSmiles("CC(=O)N")
    assert mol is not None
    features = atom_features(mol)
    carbonyl_o = 2
    amide_n = 3
    assert features[carbonyl_o, 25] == pytest.approx(1.0)
    assert features[amide_n, 24] == pytest.approx(1.0)
    assert features[amide_n, 25] == pytest.approx(0.0)


def test_private_builder_output_loader_accepts_numpy_payload(tmp_path: Path) -> None:
    import torch

    path = tmp_path / "builder_output.pt"
    torch.save({"array": np.asarray([[1.0, 2.0]], dtype=np.float32)}, path)
    loaded = _load_trusted_builder_output(path)
    assert np.array_equal(loaded["array"], np.asarray([[1.0, 2.0]], dtype=np.float32))


def _residue_pdb_lines(
    *, serial: int, chain: str, resseq: int, icode: str, x: float
) -> str:
    rows = []
    for offset, (atom, dx, element) in enumerate(
        (("N", 0.0, "N"), ("CA", 0.5, "C"), ("C", 1.0, "C"), ("O", 1.3, "O"))
    ):
        rows.append(
            f"ATOM  {serial + offset:5d} {atom:>4s} ALA {chain:1s}{resseq:4d}{icode:1s}   "
            f"{x + dx:8.3f}{0.0:8.3f}{0.0:8.3f}{1.0:6.2f}{20.0:6.2f}          {element:>2s}\n"
        )
    return "".join(rows)


def test_pt_v2_can_preserve_observed_reverse_insertion_order(tmp_path: Path) -> None:
    pdb = tmp_path / "reverse_insertions.pdb"
    pdb.write_text(
        _residue_pdb_lines(serial=1, chain="L", resseq=1, icode="T", x=0.0)
        + _residue_pdb_lines(serial=5, chain="L", resseq=1, icode="A", x=1.3)
        + _residue_pdb_lines(serial=9, chain="L", resseq=1, icode=" ", x=2.6)
        + _residue_pdb_lines(serial=13, chain="L", resseq=2, icode=" ", x=3.9),
        encoding="utf-8",
    )
    historical = parse_pdb_residues(str(pdb))
    observed = parse_pdb_residues(str(pdb), preserve_observed_order=True)
    assert [row.icode for row in historical] == ["A", "T", "_", "_"]
    assert [row.icode for row in observed] == ["T", "A", "_", "_"]


def test_numbering_adjacent_nonbonded_residues_are_a_chain_break(tmp_path: Path) -> None:
    pdb = tmp_path / "gap.pdb"
    pdb.write_text(
        _residue_pdb_lines(serial=1, chain="A", resseq=1, icode=" ", x=0.0)
        + _residue_pdb_lines(serial=5, chain="A", resseq=2, icode=" ", x=20.0),
        encoding="utf-8",
    )
    names = ["N", "CA", "C", "O", "N", "CA", "C", "O"]
    positions = np.asarray(
        [[0.0, 0, 0], [0.5, 0, 0], [1.0, 0, 0], [1.3, 0, 0],
         [20.0, 0, 0], [20.5, 0, 0], [21.0, 0, 0], [21.3, 0, 0]],
        dtype=np.float32,
    )
    intra = [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7)]
    payload = {
        "prot_res_ids": ["A:1:_:ALA", "A:2:_:ALA"],
        "prot_atom_pos": positions,
        "prot_atom_pos_apo": positions.copy(),
        "prot_atom_name": names,
        "prot_atom_res_index": np.asarray([0] * 4 + [1] * 4),
        "prot_atom_chain": ["A"] * 8,
        "prot_atom_resseq": np.asarray([1] * 4 + [2] * 4),
        "prot_atom_icode": ["_"] * 8,
        "prot_atom_resname": ["ALA"] * 8,
        "prot_atom_bond_index": np.asarray(intra, dtype=np.int64).T,
    }
    atom_out, _ = build_protein_geometry_input(payload, apo_pdb=pdb)
    assert atom_out["prot_peptide_res_pair_index"].shape == (2, 0)
    assert atom_out["prot_chain_break_after"].tolist() == [1, 1]


def test_reachability_publishes_coordinates_in_target_frame() -> None:
    pytest.importorskip("scipy")
    from multiflowdock.chemistry.torsion_v2.reachability import (
        measure_reachability,
    )
    from multiflowdock.chemistry.torsion_v2.topology import (
        build_torsion_v2_topology,
    )

    mol = Chem.AddHs(Chem.MolFromSmiles("CC"))
    assert AllChem.EmbedMolecule(mol, randomSeed=11) == 0
    mol = Chem.RemoveHs(mol)
    canonical, topology = build_torsion_v2_topology(mol)
    seed = np.asarray(
        canonical.GetConformer(0).GetPositions(), dtype=np.float64
    )
    target = seed + np.asarray([7.0, -3.0, 2.0], dtype=np.float64)
    result = measure_reachability(
        canonical, topology, seed, target
    )
    published = np.asarray(result.optimized_xyz, dtype=np.float64)
    assert np.sqrt(np.mean(np.sum((published - target) ** 2, axis=-1))) < 1e-6


def test_nonseparating_rotor_candidate_is_not_published_as_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from multiflowdock.chemistry.torsion_v2 import topology as topology_module
    from multiflowdock.chemistry.torsion_v2.enumeration import BondEnumeration
    from multiflowdock.chemistry.torsion_v2.validator import (
        validate_torsion_topology_strict,
    )
    from multiflowdock.chemistry.torsion_v2.schema import TorsionAction
    from dataclasses import replace

    mol = Chem.MolFromSmiles("C1CCCCC1")
    assert mol is not None

    def fake_candidate(canonical: Chem.Mol, candidate_name: str) -> BondEnumeration:
        ring_bond = next(bond for bond in canonical.GetBonds() if bond.IsInRing())
        pair = tuple(
            sorted(
                (
                    int(ring_bond.GetBeginAtomIdx()),
                    int(ring_bond.GetEndAtomIdx()),
                )
            )
        )
        return BondEnumeration(
            name=candidate_name,
            bonds=(pair,),
            count=1,
            ordered_action_list_available=True,
            basis="synthetic nonseparating candidate",
        )

    monkeypatch.setattr(
        topology_module,
        "enumerate_ordered_rotor_candidate",
        fake_candidate,
    )
    canonical, topology = topology_module.build_torsion_v2_topology(mol)
    validation = validate_torsion_topology_strict(canonical, topology)

    assert topology.candidate_bond_count == 1
    assert topology.actions == ()
    assert topology.validation_counters["raw_candidate_bond_count"] == 1
    assert topology.validation_counters["graph_separating_candidate_bond_count"] == 0
    assert topology.validation_counters["nonseparating_candidate_bond_count"] == 1
    assert validation.valid

    ring_bond = next(bond for bond in canonical.GetBonds() if bond.IsInRing())
    a = int(ring_bond.GetBeginAtomIdx())
    b = int(ring_bond.GetEndAtomIdx())
    invalid_action = TorsionAction(
        action_index=0,
        fragment_id=0,
        root_atom=0,
        oriented_bond=(a, b),
        rotating_group=tuple(range(canonical.GetNumAtoms())),
        quad=(-1, -1, -1, -1),
        axis_sign=1,
        parent_index=-1,
        depth=0,
        apply_order=0,
        chemistry_class="SYNTHETIC_NONSEPARATING",
        topology_valid=True,
        action_uid="synthetic-action",
    )
    invalid_topology = replace(
        topology,
        actions=(invalid_action,),
        action_valid_mask=(True,),
    )
    invalid_validation = validate_torsion_topology_strict(
        canonical,
        invalid_topology,
    )
    assert not invalid_validation.valid
    assert any(
        "NONSEPARATING_ROTATION_AXIS" in failure
        for failure in invalid_validation.failures
    )
