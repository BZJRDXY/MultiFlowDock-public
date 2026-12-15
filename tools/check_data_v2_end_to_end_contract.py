#!/usr/bin/env python3
"""Server smoke for the production RAW -> AIDocking V2 -> PT V2 chain.

The caller must provide a fresh task directory under the project server output
root.  The script creates synthetic RAW input there; it never reads or mutates
formal datasets, caches, or checkpoints.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem

from multiflowdock.data.cache_dataset import CacheGraph, CacheGraphDataset
from multiflowdock.data.collate import collate_packed
from multiflowdock.data_v2.aidocking import (
    build_aidocking_v2_root,
    verify_aidocking_v2_root,
)
from multiflowdock.data_v2.contracts import BuildProfile
from multiflowdock.data_v2.loader import StrictPTV2Loader
from multiflowdock.data_v2.pt_builder import build_pt_v2_root


def _atom_line(
    serial: int,
    atom: str,
    residue: str,
    residue_index: int,
    xyz: tuple[float, float, float],
    element: str,
) -> str:
    x, y, z = xyz
    return (
        f"ATOM  {serial:5d} {atom:^4s} {residue:>3s} A{residue_index:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{20.00:6.2f}          "
        f"{element:>2s}\n"
    )


def _protein(path: Path, *, holo: bool) -> None:
    residues = ("ALA", "SER", "LYS", "VAL", "GLU")
    lines: list[str] = []
    serial = 1
    angle = math.radians(11.0)
    rotation = np.asarray(
        [
            [math.cos(angle), -math.sin(angle), 0.0],
            [math.sin(angle), math.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    for index in range(1, 31):
        theta = index * 0.43
        ca = np.asarray(
            [index * 3.75, 1.4 * math.sin(theta), 1.1 * math.cos(theta)],
            dtype=np.float64,
        )
        atoms = (
            ("N", ca + np.asarray([-1.20, -0.35, 0.15]), "N"),
            ("CA", ca, "C"),
            ("C", ca + np.asarray([1.28, 0.48, -0.12]), "C"),
            ("O", ca + np.asarray([2.05, 0.72, -0.20]), "O"),
            ("CB", ca + np.asarray([-0.05, 1.42, 0.72]), "C"),
        )
        for atom, xyz, element in atoms:
            if holo:
                deformation = np.asarray(
                    [0.0, 0.08 * math.sin(index * 0.7), 0.05 * math.cos(index)]
                )
                xyz = rotation @ xyz + np.asarray([4.0, -2.5, 1.2]) + deformation
            lines.append(
                _atom_line(
                    serial,
                    atom,
                    residues[(index - 1) % len(residues)],
                    index,
                    tuple(float(x) for x in xyz),
                    element,
                )
            )
            serial += 1
    lines.append("END\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")


def _ligand(path: Path) -> None:
    mol = Chem.MolFromSmiles("CCCO")
    if mol is None:
        raise RuntimeError("synthetic ligand parse failed")
    work = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 20260803
    if AllChem.EmbedMolecule(work, params) != 0:
        raise RuntimeError("synthetic ligand embedding failed")
    AllChem.MMFFOptimizeMolecule(work, mmffVariant="MMFF94s", maxIters=200)
    heavy = Chem.RemoveHs(work)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(Chem.MolToMolBlock(heavy) + "\n$$$$\n", encoding="utf-8")


def _build_raw(root: Path) -> Path:
    raw = root / "raw" / "synthetic_complex"
    raw.mkdir(parents=True, exist_ok=False)
    _protein(raw / "receptor_apo_prot.pdb", holo=False)
    _protein(raw / "receptor_holo_prot.pdb", holo=True)
    _ligand(raw / "ligand.sdf")
    return raw.parent


def _assert_input_only_isolation(pt_root: Path) -> tuple[int, int]:
    loader = StrictPTV2Loader(pt_root, profile=BuildProfile.INPUT_ONLY)
    sample = loader.load_index(0)
    target_opens = sum(path.startswith("target/") for path in sample.opened_artifacts)
    if target_opens != 0:
        raise AssertionError(f"input-only opened target artifacts={target_opens}")
    forbidden = {
        "v2_target_placeholder_mask",
        "v2_target_placeholder_semantics",
        "lig_atom_pos_crystal",
        "lig_atom_pos_proj",
    }
    leaked = sorted(forbidden & set(sample.graph))
    if leaked:
        raise AssertionError(
            f"strict input-only graph contains target/adapter keys={leaked}"
        )
    return len(loader), target_opens


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--esm-model-path", required=True)
    parser.add_argument("--esm-device", default="cuda")
    args = parser.parse_args()
    workdir = Path(args.workdir).expanduser().resolve()
    if workdir.exists():
        raise FileExistsError(f"contract workdir must be fresh: {workdir}")
    workdir.mkdir(parents=True)

    raw_root = _build_raw(workdir)
    aidocking_root = workdir / "aidocking_v2"
    pt_root = workdir / "pt_v2"
    aidocking = build_aidocking_v2_root(
        raw_root=raw_root,
        output_root=aidocking_root,
        dataset="apo2mol",
        release="synthetic-contract-v1",
    )
    aidocking_verified = verify_aidocking_v2_root(aidocking_root)
    aidocking_immutable = False
    try:
        build_aidocking_v2_root(
            raw_root=raw_root,
            output_root=aidocking_root,
            dataset="apo2mol",
            release="synthetic-contract-v1",
        )
    except FileExistsError as exc:
        aidocking_immutable = "ROOT_ALREADY_PUBLISHED_IMMUTABLE" in str(exc)
    if not aidocking_immutable:
        raise AssertionError("published AIDocking V2 root was mutable")
    pt = build_pt_v2_root(
        aidocking_root=aidocking_root,
        output_root=pt_root,
        profile=BuildProfile.GENERATOR_TRAINING,
        esm_model_path=args.esm_model_path,
        esm_device=args.esm_device,
    )
    pt_immutable = False
    try:
        build_pt_v2_root(
            aidocking_root=aidocking_root,
            output_root=pt_root,
            profile=BuildProfile.GENERATOR_TRAINING,
            esm_model_path=args.esm_model_path,
            esm_device=args.esm_device,
        )
    except FileExistsError as exc:
        pt_immutable = "ROOT_ALREADY_PUBLISHED_IMMUTABLE" in str(exc)
    if not pt_immutable:
        raise AssertionError("published PT V2 root was mutable")
    input_n, input_target_opens = _assert_input_only_isolation(pt_root)

    training = StrictPTV2Loader(
        pt_root, profile=BuildProfile.GENERATOR_TRAINING
    )
    sample = training.load_index(0)
    training_target_opens = sum(
        path.startswith("target/") for path in sample.opened_artifacts
    )
    if training_target_opens != 3:
        raise AssertionError(
            f"training target artifact count={training_target_opens}, expected=3"
        )
    stored_sample_dir = next((pt_root / "samples").iterdir())
    stored_input_graph = torch.load(
        stored_sample_dir / "input" / "graph.pt",
        map_location="cpu",
        weights_only=True,
    )
    forbidden_input = [
        key
        for key in stored_input_graph
        if any(token in key.lower() for token in ("crystal", "holo", "target", "_proj"))
    ]
    if forbidden_input:
        raise AssertionError(f"target semantics in stored input graph={forbidden_input}")
    if any("lowrank" in key.lower() for key in sample.graph):
        raise AssertionError("retired lowrank/domain response field reached runtime graph")
    packed = collate_packed(
        [
            CacheGraph(
                complex_id=sample.complex_id,
                graph=sample.graph,
                meta=sample.meta,
                qc=sample.qc,
            )
        ]
    )
    if int(packed.lig_atom_pos_seed.shape[0]) <= 0:
        raise AssertionError("PackedBatch lost the canonical ligand seed")
    explicit_profile_required = False
    try:
        CacheGraphDataset(pt_root)
    except ValueError as exc:
        explicit_profile_required = "explicit v2_profile" in str(exc)
    if not explicit_profile_required:
        raise AssertionError("CacheGraphDataset allowed implicit PT V2 profile")
    dataset = CacheGraphDataset(
        pt_root,
        strict_sidecars=True,
        v2_profile=BuildProfile.GENERATOR_TRAINING.value,
    )
    dataset_packed = collate_packed([dataset[0]])
    if int(dataset_packed.lig_atom_pos_seed.shape[0]) != int(
        packed.lig_atom_pos_seed.shape[0]
    ):
        raise AssertionError("CacheGraphDataset PT V2 integration changed atom count")

    tamper_root = workdir / "pt_v2_tamper_probe"
    shutil.copytree(pt_root, tamper_root)
    tamper_sample = next((tamper_root / "samples").iterdir())
    tamper_target = tamper_sample / "target" / "target_graph.pt"
    with tamper_target.open("ab") as handle:
        handle.write(b"tamper")
    # A blind read neither opens nor hashes TARGET artifacts.
    _assert_input_only_isolation(tamper_root)
    rejected = False
    try:
        StrictPTV2Loader(
            tamper_root, profile=BuildProfile.GENERATOR_TRAINING
        ).load_index(0)
    except ValueError as exc:
        rejected = "PT_V2_ARTIFACT_HASH_MISMATCH" in str(exc)
    if not rejected:
        raise AssertionError("training loader did not reject tampered target")

    index_tamper_root = workdir / "pt_v2_root_index_tamper_probe"
    shutil.copytree(pt_root, index_tamper_root)
    index_manifest_path = index_tamper_root / "root_manifest.json"
    index_manifest = json.loads(index_manifest_path.read_text(encoding="utf-8"))
    index_manifest["sample_manifest_sha256"] = "0" * 64
    index_manifest_path.write_text(
        json.dumps(index_manifest, sort_keys=True), encoding="utf-8"
    )
    index_rejected = False
    try:
        StrictPTV2Loader(
            index_tamper_root, profile=BuildProfile.GENERATOR_TRAINING
        )
    except ValueError as exc:
        index_rejected = "PT_V2_ROOT_SAMPLE_INDEX_HASH_MISMATCH" in str(exc)
    if not index_rejected:
        raise AssertionError("loader did not reject tampered root sample index")

    result = {
        "status": "PASS",
        "aidocking_samples": aidocking["n_published"],
        "aidocking_artifacts_verified": aidocking_verified[
            "n_artifacts_verified"
        ],
        "aidocking_root_immutable": aidocking_immutable,
        "pt_samples": pt["n_published"],
        "pt_root_immutable": pt_immutable,
        "input_only_samples": input_n,
        "input_only_target_open_count": input_target_opens,
        "training_target_open_count": training_target_opens,
        "packed_ligand_atom_count": int(packed.lig_atom_pos_seed.shape[0]),
        "cache_dataset_profile_fail_closed": explicit_profile_required,
        "cache_dataset_collate_pass": True,
        "torsion_action_count": int(
            torch.as_tensor(sample.graph["torsion_v2_rotatable_bonds"]).shape[0]
        ),
        "tampered_target_training_rejected": True,
        "tampered_root_index_rejected": index_rejected,
        "workdir": str(workdir),
    }
    (workdir / "contract_result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
