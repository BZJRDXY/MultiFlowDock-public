from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Geometry import Point3D

from multiflowdock.chemistry.torsion_v2.identity import (
    canonical_heavy_identity,
    heavy_identity_in_source_order,
)
from multiflowdock.chemistry.torsion_v2.topology import build_torsion_v2_topology
from multiflowdock.data_v2.pt_builder import (
    _load_canonical_target_from_aidocking_pair,
    _to_torch_safe,
)
from multiflowdock.data_v2.aidocking import _read_single_sdf_molecule
from multiflowdock.data_v2.loader import _merge_input_payload
from multiflowdock.chemistry.protein import map_resname
from multiflowdock.graphs.protein_graph import build_protein_residue_graph

from multiflowdock.data_v2.pt_schema_v2 import (
    build_protein_geometry_input,
    build_strict_protein_targets,
    validate_protein_geometry_input,
)


def _atom_payload() -> dict:
    positions = np.asarray(
        [
            [0, 1, 0], [0, 0, 0], [1, 0, 0], [0.7, -1, 0], [0.7, -1, 1],
            [2, 0, 0], [3, 0.5, 0], [4, 0.5, 0],
        ],
        dtype=np.float32,
    )
    undirected = [(0, 1), (1, 2), (1, 3), (3, 4), (2, 5), (5, 6), (6, 7)]
    bonds = [edge for a, b in undirected for edge in ((a, b), (b, a))]
    return {
        "prot_res_ids": ["A:1:_:SER", "A:2:_:ALA"],
        "prot_atom_pos": positions,
        "prot_atom_name": ["N", "CA", "C", "CB", "OG", "N", "CA", "C"],
        "prot_atom_chain": ["A"] * 8,
        "prot_atom_resseq": np.asarray([1] * 5 + [2] * 3),
        "prot_atom_icode": ["_"] * 8,
        "prot_atom_resname": ["SER"] * 5 + ["ALA"] * 3,
        "prot_atom_res_index": np.asarray([0] * 5 + [1] * 3),
        "prot_atom_bond_index": np.asarray(bonds, dtype=np.int64).T,
    }


def test_target_coordinates_use_identity_chemistry_and_published_mapping(
    tmp_path: Path,
) -> None:
    identity = Chem.MolFromSmiles("F[C@H](Cl)Br")
    target = Chem.MolFromSmiles("F[C@@H](Cl)Br")
    assert identity is not None and target is not None
    _, identity_uid = canonical_heavy_identity(identity)
    _, target_uid = canonical_heavy_identity(target)
    assert identity_uid.identity_uid != target_uid.identity_uid

    conformer = Chem.Conformer(target.GetNumAtoms())
    artifact_xyz = np.asarray(
        [[float(index), float(index + 1), float(index + 2)]
         for index in range(target.GetNumAtoms())],
        dtype=np.float64,
    )
    for index, xyz in enumerate(artifact_xyz):
        conformer.SetAtomPosition(index, Point3D(*xyz.tolist()))
    target.RemoveAllConformers()
    target.AddConformer(conformer, assignId=True)

    identity_path = tmp_path / "ligand_identity.sdf"
    target_path = tmp_path / "ligand_holo_target.sdf"
    identity_path.write_text(
        Chem.MolToMolBlock(identity) + "\n$$$$\n", encoding="utf-8"
    )
    target_path.write_text(
        Chem.MolToMolBlock(target) + "\n$$$$\n", encoding="utf-8"
    )

    # Artifact order is defined after SDF roundtrip, not on the pre-write SMILES
    # object (e.g. explicit/implicit H bookkeeping can differ after parsing).
    published_identity = _read_single_sdf_molecule(identity_path)
    assert published_identity is not None
    _, artifact_identity = heavy_identity_in_source_order(published_identity)
    canonical_reference, topology = build_torsion_v2_topology(published_identity)
    mapping = np.asarray(topology.identity.canonical_to_source, dtype=np.int64)
    rebound = _load_canonical_target_from_aidocking_pair(
        identity_sdf=identity_path,
        target_sdf=target_path,
        canonical_reference_mol=canonical_reference,
        canonical_to_artifact_atom=mapping,
        expected_identity_uid=topology.identity.identity_uid,
        expected_artifact_atom_order_uid=artifact_identity.artifact_atom_order_uid,
    )

    rebound_xyz = np.asarray(rebound.GetConformer(0).GetPositions())
    assert np.allclose(rebound_xyz, artifact_xyz[mapping])
    _, rebound_identity = canonical_heavy_identity(rebound)
    assert rebound_identity.identity_uid == topology.identity.identity_uid
    assert rebound_identity.atom_order_uid == topology.identity.atom_order_uid


def test_strict_geometry_and_endpoint_replay_contract() -> None:
    fixture = Path(__file__).parent / "fixtures" / "minimal_ser_ala.pdb"
    atom, flex = build_protein_geometry_input(_atom_payload(), apo_pdb=fixture)
    assert atom["prot_peptide_res_pair_index"].tolist() == [[0], [1]]
    assert atom["prot_peptide_atom_pair_index"].tolist() == [[2], [5]]
    assert atom["prot_chain_break_after"].tolist() == [0, 1]
    assert flex["prot_res_frame_input_valid"].tolist() == [1, 1]
    assert flex["prot_chi_res_index"].tolist() == [0]
    assert flex["prot_chi_action_valid"].tolist() == [1]

    shift = np.asarray([0.25, -0.5, 1.0], dtype=np.float32)
    target_atom = atom["prot_atom_pos_apo"] + shift
    alignment = {
        "graph_res_keys": ["A:1:_", "A:2:_"],
        "protein_atom_pos_holo_aligned": target_atom,
        "protein_atom_holo_valid": np.ones((8,), dtype=np.uint8),
        "stable_core_mask": np.ones((2,), dtype=np.uint8),
        "common_res_mask": np.ones((2,), dtype=np.uint8),
        "holo_to_apo_R": np.eye(3, dtype=np.float32),
        "holo_to_apo_t": np.zeros((3,), dtype=np.float32),
        "stable_core_valid": np.ones((1,), dtype=np.uint8),
        "mapped_holo_res_keys": ["A:1:_", "A:2:_"],
        "mapping_method": "fixture",
    }
    endpoint, _ = build_strict_protein_targets(
        atom_input=atom,
        flex_input=flex,
        alignment=alignment,
    )
    assert np.allclose(endpoint["target_res_frame_delta_trans"], shift)
    assert np.allclose(endpoint["target_res_frame_delta_rotvec"], 0.0)
    assert endpoint["target_chi_valid"].tolist() == [1]
    assert np.max(np.abs(endpoint["target_chi_delta_rad"])) < 1e-6


def test_degenerate_chi_is_still_rejected() -> None:
    fixture = Path(__file__).parent / "fixtures" / "minimal_ser_ala.pdb"
    payload = _atom_payload()
    payload["prot_atom_pos"][3:5, 0] = 0.0  # Collinear N, CA and CB.
    with pytest.raises(ValueError, match="CHI_DIHEDRAL_DEGENERATE"):
        build_protein_geometry_input(payload, apo_pdb=fixture)


@pytest.mark.parametrize("raw_name", ["SER", "SEP", "HID", "MSE", "UNK", "XXX"])
def test_raw_residue_identity_uses_apo_authority_and_matches_graph(tmp_path, raw_name):
    fixture = Path(__file__).parent / "fixtures" / "minimal_ser_ala.pdb"
    pdb = tmp_path / "apo.pdb"
    pdb.write_text(fixture.read_text(encoding="utf-8").replace("SER", raw_name), encoding="utf-8")
    canonical, modified = map_resname(raw_name)
    payload = _atom_payload()
    payload["prot_res_ids"][0] = f"A:1:_:{canonical}"
    payload["prot_atom_resname"][:5] = [canonical] * 5
    graph = build_protein_residue_graph(str(pdb), preserve_pdb_residue_order=True)
    atom, flex = build_protein_geometry_input(payload, apo_pdb=pdb)
    assert atom["prot_res_resname_raw"] == [raw_name, "ALA"]
    assert atom["prot_res_resname"] == [canonical, "ALA"]
    assert atom["prot_res_is_modified"].tolist() == [int(modified), 0]
    merged = _to_torch_safe(graph)
    _merge_input_payload(merged, _to_torch_safe(atom), owner="protein_atom_input")
    _merge_input_payload(merged, _to_torch_safe(flex), owner="protein_flex_topology_input")
    if modified:
        assert not bool(flex["prot_chi_action_valid"].any())


def test_modified_residue_endpoint_loss_respects_apo_action_safety():
    from scripts.check_pt_v2_schema_v5_contract import check_modified_residue_input_contract
    check_modified_residue_input_contract()


@pytest.mark.parametrize("raw_name", ["ser", "sep"])
def test_real_atom_sidecar_roundtrip_matches_residue_graph(tmp_path, raw_name):
    import json
    import torch
    from multiflowdock.data_v2.pt_builder import (
        _load_script_module, _load_trusted_builder_output, _save_pt_checked,
    )

    fixture = Path(__file__).parent / "fixtures" / f"minimal_{raw_name}_ala.pdb"
    # Use the ASCII pytest workspace so RDKit's PDB filename API on Windows
    # really exercises proximity perception rather than its path-error fallback.
    pdb = tmp_path / "apo.pdb"
    pdb.write_bytes(fixture.read_bytes())
    graph = build_protein_residue_graph(str(pdb), preserve_pdb_residue_order=True)
    _save_pt_checked(tmp_path / "graph.pt", graph)
    (tmp_path / "meta.json").write_text(
        json.dumps({"complex_id": "raw-name-test", "input_protein_pdb": str(pdb)}),
        encoding="utf-8",
    )
    builder = _load_script_module("mfd_raw_name_atom_test", "build_protein_atom_static.py")
    qc = builder.build_one(tmp_path, "protein_atom_input.pt", True, False)
    assert qc["ok"], qc
    legacy_atom = _load_trusted_builder_output(tmp_path / "protein_atom_input.pt")
    # This deliberately reproduces the legacy canonical-only atom name.
    assert legacy_atom["prot_atom_resname"][0] == "SER"
    atom, flex = build_protein_geometry_input(legacy_atom, apo_pdb=pdb)
    if raw_name == "ser":
        # Exercise real legacy proximity perception, not only a hand-built graph.
        old_edges = {tuple(sorted(edge)) for edge in np.asarray(legacy_atom["prot_atom_bond_index"]).T.tolist()}
        assert (3, 5) in old_edges
        new_edges = {tuple(edge) for edge in atom["prot_atom_bond_index"].T.tolist()}
        assert (3, 5) not in new_edges and len(new_edges) == 7
        assert flex["prot_res_frame_action_valid"].tolist() == [1, 1]
        assert np.array_equal(atom["prot_atom_pos_apo"], np.asarray(legacy_atom["prot_atom_pos"]))
    _save_pt_checked(tmp_path / "protein_atom_input_v2.pt", atom)
    _save_pt_checked(tmp_path / "protein_flex_input_v2.pt", flex)
    merged = torch.load(tmp_path / "graph.pt", weights_only=True)
    _merge_input_payload(
        merged, torch.load(tmp_path / "protein_atom_input_v2.pt", weights_only=True),
        owner="protein_atom_input",
    )
    _merge_input_payload(
        merged, torch.load(tmp_path / "protein_flex_input_v2.pt", weights_only=True),
        owner="protein_flex_topology_input",
    )
    assert merged["prot_res_resname_raw"] == [raw_name.upper(), "ALA"]
    assert merged["prot_chi_action_valid"].tolist() == [int(raw_name == "ser")]


def test_protein_atom_canonical_identity_must_match_apo():
    fixture = Path(__file__).parent / "fixtures" / "minimal_ser_ala.pdb"
    payload = _atom_payload()
    payload["prot_atom_resname"][:5] = ["ALA"] * 5
    with pytest.raises(ValueError, match="ATOM_RESIDUE_IDENTITY_APO_MISMATCH"):
        build_protein_geometry_input(payload, apo_pdb=fixture)


def test_protein_residue_order_must_match_apo():
    fixture = Path(__file__).parent / "fixtures" / "minimal_ser_ala.pdb"
    payload = _atom_payload()
    payload["prot_res_ids"] = list(reversed(payload["prot_res_ids"]))
    with pytest.raises(ValueError, match="RESIDUE_ORDER_APO_MISMATCH"):
        build_protein_geometry_input(payload, apo_pdb=fixture)


@pytest.mark.parametrize("period", [0., -1., float("nan"), float("inf")])
def test_input_geometry_rejects_invalid_chi_period(period):
    fixture = Path(__file__).parent / "fixtures" / "minimal_ser_ala.pdb"
    atom, flex = build_protein_geometry_input(_atom_payload(), apo_pdb=fixture)
    flex["prot_chi_period_rad"][0] = period
    with pytest.raises(ValueError, match="NONPOSITIVE|NONFINITE"):
        validate_protein_geometry_input(atom, flex)


def test_strict_endpoint_rejects_target_atom_shape_repair() -> None:
    fixture = Path(__file__).parent / "fixtures" / "minimal_ser_ala.pdb"
    atom, flex = build_protein_geometry_input(_atom_payload(), apo_pdb=fixture)
    alignment = {
        "graph_res_keys": ["A:1:_", "A:2:_"],
        "protein_atom_pos_holo_aligned": np.zeros((7, 3), dtype=np.float32),
        "protein_atom_holo_valid": np.ones((7,), dtype=np.uint8),
    }
    with pytest.raises(ValueError, match="SHAPE_MISMATCH"):
        build_strict_protein_targets(
            atom_input=atom,
            flex_input=flex,
            alignment=alignment,
        )
