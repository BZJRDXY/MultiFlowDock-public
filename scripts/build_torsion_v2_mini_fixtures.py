#!/usr/bin/env python3
"""Build deterministic local fixtures for the opt-in torsion V2 candidate audit."""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import json

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem

from multiflowdock.chemistry.ligand import build_torsion_groups, rotatable_bonds, torsion_dihedral_quads
from multiflowdock.chemistry.torsion_v2.conformer import CanonicalConformerProtocol, build_canonical_conformer_candidate
from multiflowdock.chemistry.torsion_v2.topology import build_torsion_v2_topology
from multiflowdock.geometry.torsion_v2 import apply_torsion_v2_numpy

FIXTURES = (
    ("zero_rotor", "CC", False, []),
    ("one_rotor", "CCCC", False, [0.65]),
    ("nested", "CCCCC", False, [0.40, -0.70]),
    ("disjoint", "CCc1ccccc1CC", False, [0.35, -0.55]),
    ("explicit_h", "CCCC", True, [0.45]),
    ("amide", "CCNC(=O)C", False, [0.30]),
    ("ester", "CCOC(=O)C", False, [-0.30]),
    ("symmetry", "c1ccccc1-c2ccccc2", False, [0.80]),
    ("chiral", "C[C@H](O)CC", False, [0.25]),
)


def _mol_with_xyz(mol: Chem.Mol, xyz: np.ndarray) -> Chem.Mol:
    out = Chem.Mol(mol)
    out.RemoveAllConformers()
    conf = Chem.Conformer(out.GetNumAtoms())
    for i, row in enumerate(np.asarray(xyz, dtype=np.float64)):
        conf.SetAtomPosition(i, tuple(float(x) for x in row))
    out.AddConformer(conf, assignId=True)
    return out


def _write_sdf(path: Path, mol: Chem.Mol) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(path))
    writer.write(mol)
    writer.close()


def build(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    negative_sources = {}
    for idx, (name, smiles, explicit_h, angle_list) in enumerate(FIXTURES):
        raw = Chem.MolFromSmiles(smiles)
        if raw is None:
            raise RuntimeError(f"invalid fixture SMILES {smiles}")
        heavy, topology = build_torsion_v2_topology(raw)
        result = build_canonical_conformer_candidate(
            heavy,
            protocol=CanonicalConformerProtocol(
                hydrogen_mode="temporary_add_hs",
                num_confs=8,
                random_seed=20260803 + idx,
                rdkit_internal_threads=1,
            ),
        )
        if not result.success:
            raise RuntimeError(f"canonical conformer failed for {name}: {result.failure_code}")
        seed_xyz = result.xyz
        angles = np.asarray(angle_list, dtype=np.float64)
        if len(angles) != len(topology.actions):
            raise RuntimeError(f"fixture {name}: angle count {len(angles)} != action count {len(topology.actions)}")
        target_xyz, _ = apply_torsion_v2_numpy(seed_xyz, topology, angles, strict=True)
        # Add a deterministic rigid transform so reachability includes SE(3) alignment.
        rigid_angle = 0.17 * (idx + 1)
        c, s = np.cos(rigid_angle), np.sin(rigid_angle)
        R = np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        target_xyz = target_xyz @ R.T + np.asarray([0.2 * idx, -0.1 * idx, 0.05 * idx])
        heavy_seed = _mol_with_xyz(heavy, seed_xyz)
        heavy_target = _mol_with_xyz(heavy, target_xyz)

        identity_mol = Chem.AddHs(heavy_seed, addCoords=True) if explicit_h else heavy_seed
        identity_path = output_dir / f"{name}_identity.sdf"
        holo_path = output_dir / f"{name}_holo.sdf"
        graph_path = output_dir / f"{name}_legacy_graph.pt"
        torsion_path = output_dir / f"{name}_legacy_torsion_sidecar.pt"
        canonical_path = output_dir / f"{name}_canonical_sidecar.pt"
        _write_sdf(identity_path, identity_mol)
        _write_sdf(holo_path, heavy_target)

        old_bonds = rotatable_bonds(identity_mol)
        old_groups = build_torsion_groups(identity_mol, old_bonds)
        old_quads = torsion_dihedral_quads(identity_mol, old_groups)
        graph = {
            "fixture_version": "torsion_v2_mini_fixture_0.1",
            "sample_id": name,
            "lig_atom_z": torch.as_tensor([a.GetAtomicNum() for a in identity_mol.GetAtoms()], dtype=torch.long),
            "rotatable_bonds": torch.as_tensor([g.bond for g in old_groups], dtype=torch.long).reshape(-1, 2),
            "torsion_groups": [list(g.group) for g in old_groups],
            "torsion_groups_meta": [
                {"bond": list(g.bond), "group": list(g.group), "root_atom": int(g.root_atom), "axis_sign": int(g.axis_sign)} for g in old_groups
            ],
            "torsion_dihedral_quads": torch.as_tensor(old_quads, dtype=torch.long).reshape(-1, 4),
            "rotatable_bond_smarts": str(__import__("multiflowdock.chemistry.ligand", fromlist=["ROTATABLE_BOND_SMARTS"]).ROTATABLE_BOND_SMARTS),
        }
        torch.save(graph, graph_path)
        torch.save(
            {
                "sample_id": name,
                "schema_version": "synthetic_legacy_bond_quad_only_0.1",
                "rotatable_bonds": graph["rotatable_bonds"],
                "torsion_dihedral_quads": graph["torsion_dihedral_quads"],
                "theta_rad": torch.as_tensor(angles, dtype=torch.float64),
                "intentional_contract_gap": "no_complete_group_root_fragment_action_uid",
            },
            torsion_path,
        )
        torch.save(
            {
                "sample_id": name,
                "schema_version": "synthetic_canonical_xyz_0.1",
                "canonical_seed_xyz": torch.as_tensor(seed_xyz, dtype=torch.float64),
                "canonical_conformer_uid": result.conformer_uid,
                "canonical_protocol_signature": result.protocol_signature,
            },
            canonical_path,
        )
        frames = []
        for scale in (0.0, 0.5, 1.0):
            frame, _ = apply_torsion_v2_numpy(seed_xyz, topology, angles * scale, strict=True)
            frames.append(frame)
        frames_path = output_dir / f"{name}_frames.npz"
        np.savez_compressed(frames_path, xyz=np.asarray(frames, dtype=np.float64))

        if name == "one_rotor":
            negative_sources["mol"] = Chem.Mol(heavy)
            negative_sources["topology"] = topology
            negative_sources["seed_xyz"] = np.asarray(seed_xyz, dtype=np.float64)

        rows.append(
            {
                "sample_id": name,
                "identity_sdf": identity_path.name,
                "holo_sdf": holo_path.name,
                "graph_pt": graph_path.name,
                "torsion_sidecar": torsion_path.name,
                "canonical_sidecar": canonical_path.name,
                "multiframe_npz": frames_path.name,
                "fixture_smiles": smiles,
                "fixture_explicit_h": bool(explicit_h),
                "expected_v2_rotor_count": len(topology.actions),
                "expected_target_delta_rad": angles.tolist(),
            }
        )
    manifest = output_dir / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")

    if not negative_sources:
        raise RuntimeError("one_rotor source missing for strict rejection fixtures")
    topology = negative_sources["topology"]
    seed_xyz = negative_sources["seed_xyz"].copy()
    a, b = topology.actions[0].oriented_bond
    degenerate = seed_xyz.copy()
    degenerate[b] = degenerate[a]
    degenerate_path = output_dir / "strict_rejection_degenerate_axis.npz"
    np.savez_compressed(degenerate_path, xyz=degenerate, angles=np.asarray([0.3], dtype=np.float64))

    empty_payload = topology.tensor_payload()
    empty_payload["torsion_v2_group_offsets"] = np.asarray([0, 0], dtype=np.int64)
    empty_payload["torsion_v2_group_indices"] = np.zeros((0,), dtype=np.int64)
    empty_payload_path = output_dir / "strict_rejection_empty_group_payload.pt"
    torch.save(empty_payload, empty_payload_path)
    negative_manifest = output_dir / "negative_manifest.jsonl"
    negative_rows = [
        {"sample_id": "strict_rejection_degenerate_axis", "artifact": degenerate_path.name, "expected_failure": "DEGENERATE_AXIS"},
        {"sample_id": "strict_rejection_empty_group", "artifact": empty_payload_path.name, "expected_failure": "EMPTY_GROUP"},
    ]
    negative_manifest.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in negative_rows), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", "--outdir", dest="output_dir", type=Path, default=Path("tests/torsion_v2/fixtures"))
    args = parser.parse_args()
    print(build(args.output_dir.resolve()))


if __name__ == "__main__":
    main()

