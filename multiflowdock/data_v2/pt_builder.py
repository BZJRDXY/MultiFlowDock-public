from __future__ import annotations

import json
import importlib.util
import os
import shutil
import sys
import time
import uuid
from functools import lru_cache, wraps
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from rdkit import Chem
from rdkit.Geometry import Point3D

from multiflowdock.anchors import AnchorConfig, build_anchors_from_pdb
from multiflowdock.chemistry.torsion_v2.conformer import (
    CanonicalConformerProtocol,
    build_canonical_conformer_candidate,
)
from multiflowdock.chemistry.torsion_v2.identity import canonical_heavy_identity
from multiflowdock.chemistry.torsion_v2.reachability import (
    ReachabilityProtocol,
    measure_reachability,
)
from multiflowdock.chemistry.torsion_v2.schema import TORSION_V2_SCHEMA_VERSION
from multiflowdock.chemistry.torsion_v2.topology import (
    build_torsion_v2_topology,
    resolve_torsion_v2_protocol,
)
from multiflowdock.coflowdock.apo2mol import (
    Apo2MolFiles,
    _build_apo_holo_residue_mapping,
    _residue_order_from_graph_like_ids,
    build_apo_holo_sidecars,
    read_residue_atom_table,
)
from multiflowdock.coflowdock.assembly_mapping import (
    PROTOCOL as PROTEIN_CHAIN_MAPPING_PROTOCOL,
    require_resolved_mapping,
)
from multiflowdock.chemistry.protein import parse_pdb_residues
from multiflowdock.data.torsion_v2_adapter import validate_torsion_v2_payload
from multiflowdock.data_v2_candidate.identity import (
    artifact_uid,
    build_uid,
    canonical_json_bytes,
    runtime_versions,
    sha256_bytes,
    sha256_file,
)
from multiflowdock.graphs.hetero_graph import build_anchor_res_mapping, build_inter_topology
from multiflowdock.graphs.ligand_graph import build_ligand_graph
from multiflowdock.graphs.protein_graph import build_protein_residue_graph

from .contracts import (
    AIDOCKING_V2_CONTRACT,
    PT_V2_CONTRACT,
    BuildProfile,
    require_manifest_keys,
    required_pt_artifacts,
    resolved_within,
    safe_raw_sample_component,
)
from .aidocking import (
    _read_single_sdf_molecule,
    read_admitted_ligand_pair,
    validate_aidocking_atom_mapping_provenance,
    verify_aidocking_v2_root,
)
from .pt_schema_v2 import (
    LIGAND_STATIC_CHEMISTRY_PROTOCOL,
    LIGAND_TORSION_TARGET_PROTOCOL,
    PROTEIN_ENDPOINT_TARGET_PROTOCOL,
    PROTEIN_GEOMETRY_INPUT_PROTOCOL,
    TARGET_ALIGNMENT_PROTOCOL,
    build_ligand_static_chemistry,
    build_ligand_torsion_targets,
    build_protein_geometry_input,
    build_strict_protein_targets,
)


_FORBIDDEN_INPUT_KEY_TOKENS = (
    "crystal",
    "holo",
    "target",
    "projection",
    "_proj",
)


def _read_json(path: Path) -> dict[str, Any]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise TypeError(f"JSON object expected: {path}")
    return obj


def _to_torch_safe(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, np.ndarray):
        return torch.as_tensor(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _to_torch_safe(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_to_torch_safe(v) for v in value)
    if isinstance(value, list):
        return [_to_torch_safe(v) for v in value]
    return value


def _payload_equal_for_builder(left: Any, right: Any) -> bool:
    if torch.is_tensor(left) or torch.is_tensor(right):
        try:
            return bool(torch.equal(torch.as_tensor(left), torch.as_tensor(right)))
        except Exception:
            return False
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        try:
            return bool(np.array_equal(np.asarray(left), np.asarray(right)))
        except Exception:
            return False
    try:
        return bool(left == right)
    except Exception:
        return False


_ALIGNMENT_PROTEIN_ATOM_FIELDS = (
    "protein_atom_keys",
    "protein_atom_feat",
    "protein_atom_res_index",
    "protein_atom_is_backbone",
    "protein_atom_is_sidechain",
    "protein_atom_is_donor",
    "protein_atom_is_acceptor",
    "protein_atom_charge",
    "protein_atom_vdw_r",
    "protein_atom_vdw_eps",
    "protein_atom_pos_apo",
    "protein_atom_pos_holo_aligned",
    "protein_atom_holo_valid",
)

_BRIDGE_PROTEIN_ATOM_FIELDS = (
    "cold_protein_atom_keys",
    "cold_protein_atom_feat",
    "cold_protein_atom_is_backbone",
    "cold_protein_atom_is_sidechain",
    "cold_protein_atom_is_donor",
    "cold_protein_atom_is_acceptor",
    "cold_protein_atom_charge",
    "cold_protein_atom_vdw_r",
    "cold_protein_atom_vdw_eps",
    "cold_protein_atom_pos_apo",
    "cold_protein_atom_pos_holo_aligned",
    "cold_protein_atom_valid",
    "cold_protein_atom_res_index",
    "cold_protein_atom_feat_valid",
)


def _protein_atom_keys_from_input(
    protein_atom_input: Mapping[str, Any],
) -> list[str]:
    required = (
        "prot_atom_name",
        "prot_atom_chain",
        "prot_atom_resseq",
        "prot_atom_icode",
    )
    missing = [key for key in required if key not in protein_atom_input]
    if missing:
        raise KeyError(f"PROTEIN_INPUT_ATOM_IDENTITY_FIELDS_MISSING:{missing}")
    names = list(protein_atom_input["prot_atom_name"])
    chains = list(protein_atom_input["prot_atom_chain"])
    resseq = np.asarray(protein_atom_input["prot_atom_resseq"]).reshape(-1)
    icodes = list(protein_atom_input["prot_atom_icode"])
    n_atom = len(names)
    if not (len(chains) == len(icodes) == int(resseq.size) == n_atom):
        raise ValueError("PROTEIN_INPUT_ATOM_IDENTITY_SHAPE_MISMATCH")
    keys = [
        f"{str(chains[i])}:{int(resseq[i])}:{str(icodes[i])}:"
        f"{str(names[i]).strip()}"
        for i in range(n_atom)
    ]
    if len(set(keys)) != len(keys):
        raise ValueError("PROTEIN_INPUT_ATOM_KEYS_NOT_UNIQUE")
    return keys


def _reindex_first_axis(value: Any, order: Sequence[int], *, field: str) -> Any:
    n_atom = len(order)
    if torch.is_tensor(value):
        if value.ndim < 1 or int(value.shape[0]) != n_atom:
            raise ValueError(
                f"PROTEIN_TARGET_ATOM_FIELD_SHAPE_MISMATCH:{field}:"
                f"actual={tuple(value.shape)}:expected_first={n_atom}"
            )
        return value[torch.as_tensor(order, dtype=torch.long)].clone()
    if isinstance(value, np.ndarray):
        if value.ndim < 1 or int(value.shape[0]) != n_atom:
            raise ValueError(
                f"PROTEIN_TARGET_ATOM_FIELD_SHAPE_MISMATCH:{field}:"
                f"actual={tuple(value.shape)}:expected_first={n_atom}"
            )
        return value[np.asarray(order, dtype=np.int64)].copy()
    if isinstance(value, (list, tuple)):
        if len(value) != n_atom:
            raise ValueError(
                f"PROTEIN_TARGET_ATOM_FIELD_SHAPE_MISMATCH:{field}:"
                f"actual={len(value)}:expected={n_atom}"
            )
        reordered = [value[index] for index in order]
        return tuple(reordered) if isinstance(value, tuple) else reordered
    raise TypeError(
        f"PROTEIN_TARGET_ATOM_FIELD_UNSUPPORTED:{field}:{type(value).__name__}"
    )


def _align_protein_atom_target_order(
    *,
    protein_atom_input: Mapping[str, Any],
    alignment: Mapping[str, Any],
    bridge: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Rewrite every atom-level TARGET field into INPUT physical atom order."""

    input_keys = _protein_atom_keys_from_input(protein_atom_input)
    target_keys = [str(value) for value in alignment.get("protein_atom_keys", [])]
    if len(target_keys) != len(input_keys) or len(set(target_keys)) != len(target_keys):
        raise ValueError("PROTEIN_TARGET_ATOM_KEYS_NOT_UNIQUE_OR_COUNT_MISMATCH")
    target_by_key = {key: index for index, key in enumerate(target_keys)}
    if set(target_by_key) != set(input_keys):
        missing = sorted(set(input_keys) - set(target_by_key))[:10]
        extra = sorted(set(target_by_key) - set(input_keys))[:10]
        raise ValueError(
            "PROTEIN_INPUT_TARGET_ATOM_KEY_SET_MISMATCH:"
            f"missing={missing}:extra={extra}"
        )
    order = [target_by_key[key] for key in input_keys]
    aligned = dict(alignment)
    for field in _ALIGNMENT_PROTEIN_ATOM_FIELDS:
        if field not in aligned:
            raise KeyError(f"PROTEIN_ALIGNMENT_ATOM_FIELD_MISSING:{field}")
        aligned[field] = _reindex_first_axis(
            aligned[field], order, field=field
        )
    cold = dict(bridge)
    bridge_keys = [str(value) for value in cold.get("cold_protein_atom_keys", [])]
    if bridge_keys != target_keys:
        raise ValueError("PROTEIN_ALIGNMENT_BRIDGE_ATOM_ORDER_MISMATCH")
    for field in _BRIDGE_PROTEIN_ATOM_FIELDS:
        if field not in cold:
            raise KeyError(f"PROTEIN_BRIDGE_ATOM_FIELD_MISSING:{field}")
        cold[field] = _reindex_first_axis(cold[field], order, field=field)

    input_pos = np.asarray(
        protein_atom_input["prot_atom_pos_apo"], dtype=np.float64
    )
    target_apo_pos = np.asarray(aligned["protein_atom_pos_apo"], dtype=np.float64)
    if input_pos.shape != target_apo_pos.shape or not np.allclose(
        input_pos, target_apo_pos, atol=1e-5, rtol=0.0
    ):
        raise ValueError("PROTEIN_INPUT_TARGET_APO_ATOM_XYZ_MISMATCH")
    input_res_index = np.asarray(
        protein_atom_input["prot_atom_res_index"], dtype=np.int64
    ).reshape(-1)
    target_res_index = np.asarray(
        aligned["protein_atom_res_index"], dtype=np.int64
    ).reshape(-1)
    if not np.array_equal(input_res_index, target_res_index):
        raise ValueError("PROTEIN_INPUT_TARGET_ATOM_RES_INDEX_MISMATCH")
    return aligned, cold


def _write_fsync(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _save_pt_checked(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        torch.save(_to_torch_safe(dict(payload)), handle)
        handle.flush()
        os.fsync(handle.fileno())
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, dict) or set(loaded) != set(payload):
        raise RuntimeError(f"PT_ROUNDTRIP_KEY_MISMATCH:{path}")


def _load_trusted_builder_output(path: Path) -> dict[str, Any]:
    """Load a sidecar created in this sample's private staging directory.

    The legacy protein builders intentionally serialize numpy arrays.  Those
    payloads are not accepted by ``weights_only=True``.  This narrowly scoped
    loader is safe for the current path because the files were just produced
    by this process inside a fresh, private staging directory.  Before any
    artifact is published, ``_save_pt_checked`` converts the payload to the
    weights-only-safe tensor/scalar subset and verifies that representation.
    """
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(loaded, dict):
        raise TypeError(f"protein input builder output must be a mapping: {path}")
    return loaded


@lru_cache(maxsize=None)
def _load_script_module(name: str, filename: str):
    """Load one repository helper once per process.

    PT construction calls the same protein builders for every sample.  The
    historical path re-executed both Python modules tens of thousands of
    times.  Process-local caching changes no payload or protocol and keeps
    each spawned GPU worker independent.
    """

    path = Path(__file__).resolve().parents[2] / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load builder module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _build_apo_only_protein_inputs(
    *,
    stage: Path,
    input_graph: Mapping[str, Any],
    apo_pdb: Path,
    complex_id: str,
    esm_embedder: Any,
    esm_model_sha256: str,
    esm_output_dtype: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build protein atom/chi topology without opening any TARGET artifact."""
    work = stage / ".protein_input_builder"
    work.mkdir(parents=True, exist_ok=False)
    try:
        _save_pt_checked(work / "graph.pt", input_graph)
        _write_fsync(
            work / "meta.json",
            canonical_json_bytes(
                {
                    "complex_id": str(complex_id),
                    "input_protein_pdb": str(apo_pdb),
                    "data_contract_version": PT_V2_CONTRACT,
                }
            ),
        )
        atom_builder = _load_script_module(
            "mfd_data_v2_protein_atom_builder",
            "build_protein_atom_static.py",
        )
        atom_qc = atom_builder.build_one(
            work,
            "protein_atom_input.pt",
            True,
            False,
        )
        if not bool(atom_qc.get("ok", False)):
            raise ValueError(f"PROTEIN_ATOM_INPUT_BUILD_FAILED:{atom_qc}")
        esm_builder = _load_script_module(
            "mfd_data_v2_protein_esm_builder",
            "build_protein_esmembedding_sidecar_v2.py",
        )
        esm_qc = esm_builder._build_sidecar_for_complex(
            work,
            esm_embedder,
            "protein_esm_input.pt",
            True,
            str(esm_output_dtype),
            True,
        )
        if not bool(getattr(esm_qc, "ok", False)):
            raise ValueError(f"PROTEIN_ESM_INPUT_BUILD_FAILED:{esm_qc}")
        atom_payload = _load_trusted_builder_output(
            work / "protein_atom_input.pt"
        )
        esm_payload = _load_trusted_builder_output(
            work / "protein_esm_input.pt"
        )
        # Builder-local absolute paths are locators, not model inputs or
        # artifact identity. Replace them with content-addressed provenance so
        # moving an immutable V2 root does not alter payload semantics.
        atom_payload = dict(atom_payload)
        atom_payload.pop("input_protein_pdb", None)
        atom_payload["apo_input_content_sha256"] = sha256_file(apo_pdb)
        atom_payload["protein_coordinate_semantics"] = "APO_INPUT_ONLY"
        atom_payload, flex_payload = build_protein_geometry_input(
            atom_payload,
            apo_pdb=apo_pdb,
        )
        # Do not make an absolute checkpoint locator part of artifact content.
        # Its content hash and frozen protocol are the identity-bearing fields.
        esm_payload = dict(esm_payload)
        esm_payload.pop("esm_model_path", None)
        esm_payload["esm_model_sha256"] = str(esm_model_sha256)
        esm_payload["esm_input_semantics"] = "APO_SEQUENCE_ONLY_INPUT"
        return atom_payload, flex_payload, esm_payload
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _load_first_sdf_record(path: Path) -> Chem.Mol | None:
    return _read_single_sdf_molecule(path)


def _load_identity_sdf(path: Path) -> Chem.Mol:
    mol = _load_first_sdf_record(path)
    if mol is None:
        raise ValueError(f"IDENTITY_SDF_PARSE_FAILED:{path}")
    mol.RemoveAllConformers()
    return mol


def _load_canonical_target_from_aidocking_pair(
    *,
    identity_sdf: Path,
    target_sdf: Path,
    canonical_reference_mol: Chem.Mol,
    canonical_to_artifact_atom: Sequence[int],
    expected_identity_uid: str,
    expected_artifact_atom_order_uid: str,
) -> Chem.Mol:
    """Bind published target XYZ to the PT canonical identity graph.

    AIDocking manifest-6 makes ``ligand_identity.sdf`` the chemistry authority
    and ``ligand_holo_target.sdf`` a coordinate carrier in the same physical
    artifact order.  Reading the target independently can re-perceive
    unspecified stereochemistry and manufacture a false identity mismatch.
    Reuse the AIDocking pair gate, then apply the already-published
    artifact-to-PT-canonical permutation to coordinates only.
    """

    _, identity_meta, target_artifact, _ = read_admitted_ligand_pair(
        identity_sdf,
        target_sdf,
        bind_target_coordinates_to_identity=True,
    )
    if identity_meta.graph_identity.identity_uid != str(expected_identity_uid):
        raise ValueError("PT_AIDOCKING_IDENTITY_UID_MISMATCH")
    if identity_meta.artifact_atom_order_uid != str(
        expected_artifact_atom_order_uid
    ):
        raise ValueError("PT_AIDOCKING_ARTIFACT_ATOM_ORDER_UID_MISMATCH")
    if target_artifact.GetNumConformers() != 1:
        raise ValueError("PT_AIDOCKING_TARGET_CONFORMER_MISSING")

    mapping = np.asarray(canonical_to_artifact_atom, dtype=np.int64).reshape(-1)
    n_atom = int(target_artifact.GetNumAtoms())
    if (
        int(canonical_reference_mol.GetNumAtoms()) != n_atom
        or mapping.shape != (n_atom,)
        or sorted(mapping.tolist()) != list(range(n_atom))
    ):
        raise ValueError("PT_AIDOCKING_TO_CANONICAL_MAPPING_INVALID")
    artifact_xyz = np.asarray(
        target_artifact.GetConformer(0).GetPositions(), dtype=np.float64
    )
    if artifact_xyz.shape != (n_atom, 3) or not np.isfinite(artifact_xyz).all():
        raise ValueError("PT_AIDOCKING_TARGET_COORDINATES_INVALID")
    return _mol_with_xyz(canonical_reference_mol, artifact_xyz[mapping])


def _mol_with_xyz(mol: Chem.Mol, xyz: np.ndarray) -> Chem.Mol:
    work = Chem.Mol(mol)
    work.RemoveAllConformers()
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    if xyz.shape[0] != work.GetNumAtoms():
        raise ValueError("canonical seed atom count mismatch")
    conf = Chem.Conformer(work.GetNumAtoms())
    for index, (x, y, z) in enumerate(xyz.tolist()):
        conf.SetAtomPosition(index, Point3D(float(x), float(y), float(z)))
    work.AddConformer(conf, assignId=True)
    return work


def _verify_aidocking_sample(sample_dir: Path) -> dict[str, Any]:
    manifest_path = sample_dir / "artifact_manifest.json"
    manifest = _read_json(manifest_path)
    require_manifest_keys(
        manifest,
        contract=AIDOCKING_V2_CONTRACT,
        required={
            "sample_uid",
            "source_snapshot_uid",
            "build_uid",
            "raw_sample_id",
            "sample_directory",
            "ligand_identity_uid",
            "ligand_atom_order_uid",
            "artifacts",
        },
    )
    expected_directory = safe_raw_sample_component(
        str(manifest["raw_sample_id"])
    )
    if (
        str(manifest["sample_directory"]) != expected_directory
        or sample_dir.name != expected_directory
    ):
        raise ValueError("AIDOCKING_SAMPLE_DIRECTORY_BINDING_MISMATCH")
    required_paths = {
        "input/apo.pdb",
        "input/ligand_identity.sdf",
        "target/holo.pdb",
        "target/ligand_holo_target.sdf",
        "provenance.json",
    }
    entries = manifest["artifacts"]
    if not isinstance(entries, list):
        raise TypeError("AIDocking artifacts must be a list")
    actual_paths = {str(entry.get("relative_path", "")) for entry in entries}
    if required_paths - actual_paths:
        raise ValueError(f"AIDocking sample missing artifacts={sorted(required_paths-actual_paths)}")
    for entry in entries:
        rel = str(entry["relative_path"])
        path = sample_dir / rel
        if not resolved_within(sample_dir, path) or not path.is_file():
            raise ValueError(f"AIDocking artifact path invalid={rel}")
        if sha256_file(path) != str(entry["content_sha256"]):
            raise ValueError(f"AIDocking artifact hash mismatch={rel}")
    return manifest


def _input_graph(
    *,
    apo_pdb: Path,
    identity_sdf: Path,
    conformer_protocol: CanonicalConformerProtocol,
    anchor_config: AnchorConfig,
    prepared_seed=None,
) -> tuple[dict[str, Any], dict[str, Any], Chem.Mol, Any]:
    identity_source = _load_identity_sdf(identity_sdf)
    canonical_heavy, topology = build_torsion_v2_topology(identity_source)
    if int(topology.identity.fragment_count) != 1:
        raise ValueError(
            "MULTI_FRAGMENT_LIGAND_REQUIRES_EXPLICIT_V2_COMPONENT_POLICY:"
            f"fragment_count={topology.identity.fragment_count}"
        )
    topology_validation = topology.validation_counters
    if int(topology_validation.get("action_invalid_count", 0)) != 0:
        raise ValueError(
            f"TORSION_V2_INVALID_ACTIONS:{topology_validation.get('action_invalid_count')}"
        )
    torsion_payload = topology.tensor_payload()
    validate_torsion_v2_payload(
        torsion_payload,
        expected_identity_uid=topology.identity.identity_uid,
        expected_mapping_uid=topology.identity.mapping_uid,
        expected_protocol_signature=topology.protocol.signature(),
    )
    seed = prepared_seed if prepared_seed is not None else build_canonical_conformer_candidate(
        canonical_heavy, protocol=conformer_protocol,
    )
    if not seed.success:
        raise ValueError(f"CANONICAL_SEED_FAILED:{seed.failure_code}")
    if prepared_seed is not None and (
        seed.identity_uid != topology.identity.identity_uid
        or seed.atom_order_uid != topology.identity.atom_order_uid
        or np.asarray(seed.xyz).shape != (canonical_heavy.GetNumAtoms(), 3)
        or not np.isfinite(seed.xyz).all()
    ):
        raise ValueError("PREPARED_SEED_IDENTITY_ORDER_OR_COORDINATES_MISMATCH")
    seed_mol = _mol_with_xyz(canonical_heavy, seed.xyz)
    lig = build_ligand_graph(seed_mol)
    # build_ligand_graph historically names the input conformer "crystal" and
    # creates legacy torsion topology.  Neither is allowed in PT V2 INPUT.
    lig.pop("lig_atom_pos_crystal", None)
    for key in (
        "rotatable_bonds",
        "torsion_groups",
        "torsion_groups_meta",
        "torsion_dihedral_quads",
        "rotatable_bond_smarts",
    ):
        lig.pop(key, None)
    offsets = np.asarray(torsion_payload["torsion_v2_group_offsets"], dtype=np.int64)
    indices = np.asarray(torsion_payload["torsion_v2_group_indices"], dtype=np.int64)
    groups = [
        indices[int(offsets[i]) : int(offsets[i + 1])].astype(np.int64).tolist()
        for i in range(len(offsets) - 1)
    ]
    # Compatibility aliases are derived only from the validated V2 action set.
    lig.update(
        {
            "lig_atom_pos_seed": np.asarray(seed.xyz, dtype=np.float32),
            "rotatable_bonds": np.asarray(
                torsion_payload["torsion_v2_rotatable_bonds"], dtype=np.int64
            ),
            "torsion_groups": groups,
            "torsion_dihedral_quads": np.asarray(
                torsion_payload["torsion_v2_dihedral_quads"], dtype=np.int64
            ),
            "torsion_contract_source": "TORSION_V2_VALIDATED_COMPATIBILITY_ALIAS",
            **torsion_payload,
        }
    )
    # The bond-edge rotatable feature is consumed by the model and must name
    # exactly the same action bonds as the serialized V2 topology.  Keeping the
    # legacy SMARTS bit here would create two contradictory rotor definitions
    # inside one PT sample.
    edge_index = np.asarray(lig["lig_bond_edge_index"], dtype=np.int64)
    edge_attr = np.asarray(lig["lig_bond_edge_attr"], dtype=np.float32).copy()
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("LIGAND_BOND_EDGE_INDEX_SHAPE_INVALID")
    if edge_attr.ndim != 2 or edge_attr.shape != (edge_index.shape[1], 7):
        raise ValueError("LIGAND_BOND_EDGE_ATTR_SHAPE_INVALID")
    v2_bonds = {
        tuple(sorted((int(a), int(b))))
        for a, b in np.asarray(
            torsion_payload["torsion_v2_rotatable_bonds"], dtype=np.int64
        ).reshape(-1, 2)
    }
    edge_attr[:, 6] = np.asarray(
        [
            1.0
            if tuple(sorted((int(a), int(b)))) in v2_bonds
            else 0.0
            for a, b in edge_index.T.tolist()
        ],
        dtype=np.float32,
    )
    lig["lig_bond_edge_attr"] = edge_attr
    observed_v2_bonds = {
        tuple(sorted((int(edge_index[0, i]), int(edge_index[1, i]))))
        for i in np.nonzero(edge_attr[:, 6] > 0.5)[0].tolist()
    }
    if observed_v2_bonds != v2_bonds:
        raise ValueError("TORSION_V2_BOND_EDGE_FEATURE_CONTRACT_MISMATCH")
    # PT V2 uses the residue order observed in the immutable apo artifact.
    # Numeric/insertion-code sorting is not a polymer-order authority (some PDB
    # chains contain reverse or non-lexical insertion-code runs).
    prot = build_protein_residue_graph(
        str(apo_pdb), preserve_pdb_residue_order=True
    )
    anchors, anchor_feat, _ = build_anchors_from_pdb(apo_pdb, cfg=anchor_config)
    graph: dict[str, Any] = {}
    graph.update(prot)
    graph.update(lig)
    graph["anchor_pos"] = anchors
    graph["anchor_feat"] = anchor_feat
    graph.update(
        build_inter_topology(
            n_atom=int(seed.xyz.shape[0]),
            n_res=len(prot["prot_res_ids"]),
            n_anchor=int(anchors.shape[0]),
            mode="implicit",
        )
    )
    graph.update(build_anchor_res_mapping(anchors, prot["prot_res_pos"]))
    graph.update(
        {
            "data_contract_version": PT_V2_CONTRACT,
            "ligand_identity_uid": topology.identity.identity_uid,
            "ligand_mapping_uid": topology.identity.mapping_uid,
            "ligand_atom_order_uid": topology.identity.atom_order_uid,
            "ligand_canonical_heavy_to_artifact_atom": np.asarray(
                topology.identity.canonical_to_source, dtype=np.int64
            ),
            "ligand_artifact_to_canonical_heavy_atom": np.asarray(
                topology.identity.source_to_canonical_heavy, dtype=np.int64
            ),
            "ligand_artifact_atom_count": int(topology.identity.source_atom_count),
            "canonical_seed_uid": seed.conformer_uid,
            "canonical_seed_protocol_signature": seed.protocol_signature,
            "canonical_seed_energy": float(seed.energy),
            "canonical_seed_force_field": str(seed.force_field),
            "canonical_seed_selected_conf_id": int(seed.selected_conf_id),
            "canonical_seed_embedded_conf_count": int(seed.embedded_conf_count),
            "canonical_seed_embedding_strategy": str(seed.embedding_strategy),
            "canonical_seed_valid_energy_count": int(seed.valid_energy_count),
            "canonical_seed_optimizer_status": int(seed.selected_optimizer_status),
            "canonical_seed_optimizer_converged": bool(seed.optimizer_converged),
            "canonical_seed_xyz_sha256": str(seed.payload()["xyz_sha256"]),
            "canonical_seed_semantics": (
                "LOWEST_FINITE_ENERGY_PREFER_CONVERGED_AFTER_BOUNDED_REFINEMENT_UNDER_PINNED_PROTOCOL"
            ),
        }
    )
    forbidden = [
        key
        for key in graph
        if any(token in key.lower() for token in _FORBIDDEN_INPUT_KEY_TOKENS)
    ]
    if forbidden:
        raise ValueError(f"PT_V2_INPUT_CONTAINS_TARGET_SEMANTIC_KEYS:{sorted(forbidden)}")
    return graph, torsion_payload, seed_mol, topology


def _artifact_entry(
    *,
    stage: Path,
    relative_path: str,
    artifact_type: str,
    visibility: str,
    payload_keys: list[str],
    sample_uid: str,
    source_snapshot_uid: str,
    build_uid_value: str,
) -> dict[str, Any]:
    path = stage / relative_path
    digest = sha256_file(path)
    schema = f"{artifact_type}-v2"
    protocol = f"coflowdock-pt-v2-{artifact_type}-v2"
    return {
        "artifact_type": artifact_type,
        "schema_version": schema,
        "producer_protocol": protocol,
        "visibility": visibility,
        "relative_path": relative_path,
        "payload_keys": sorted(payload_keys),
        "content_sha256": digest,
        "artifact_uid": artifact_uid(
            artifact_type=artifact_type,
            schema_version=schema,
            producer_protocol=protocol,
            dependency_uids=(sample_uid, source_snapshot_uid, build_uid_value),
            content_sha256=digest,
        ),
        "dependency_uids": [sample_uid, source_snapshot_uid, build_uid_value],
    }


def _require_protein_mapping_contract(qc: Mapping[str, Any]) -> None:
    """One mapping gate for early admission and completed target QC."""
    failures: list[str] = []
    if int(qc.get("n_common_res", 0)) < 20:
        failures.append("TOO_FEW_COMMON_APO_HOLO_RESIDUES")
    if float(qc.get("mapping_common_res_ratio", 0.0)) < 0.80:
        failures.append("APO_HOLO_MAPPING_RATIO_BELOW_0P80")
    if int(qc.get("mapping_duplicate_target_res", -1)) != 0:
        failures.append("APO_HOLO_MAPPING_NOT_PROVEN_INJECTIVE")
    if failures:
        raise ValueError("PROTEIN_TARGET_CONTRACT_FAILED:" + ",".join(failures))


def _check_protein_mapping_before_seed(apo_pdb: Path, holo_pdb: Path) -> None:
    """Reject unusable supervision before seed/ESM; never change INPUT features.

    Use the exact observed graph residue keys, mapper and common-CA semantics
    of build_apo_holo_sidecars. In particular, do not change the denominator by
    dropping apo residues without CA. This is target/profile admission only.
    """
    residues = parse_pdb_residues(str(apo_pdb), preserve_observed_order=True)
    graph_keys = _residue_order_from_graph_like_ids(
        [f"{r.chain}:{r.resseq}:{r.icode}:{r.resname}" for r in residues]
    )
    apo = read_residue_atom_table(apo_pdb)
    holo = read_residue_atom_table(holo_pdb)
    mapping, meta = _build_apo_holo_residue_mapping(apo, holo, graph_keys)
    require_resolved_mapping(meta)
    common = [k for k in graph_keys if k in apo and k in mapping
              and mapping[k] in holo and apo[k].get("has_ca")
              and holo[mapping[k]].get("has_ca")]
    _require_protein_mapping_contract({
        "n_common_res": len(common),
        "mapping_common_res_ratio": meta["common_res_ratio"],
        "mapping_duplicate_target_res": meta["mapping_duplicate_target_res"],
    })


def build_pt_v2_sample(
    *,
    aidocking_sample_dir: str | Path,
    output_root: str | Path,
    profile: BuildProfile | str = BuildProfile.GENERATOR_TRAINING,
    conformer_protocol: CanonicalConformerProtocol | None = None,
    anchor_config: AnchorConfig | None = None,
    esm_embedder: Any,
    esm_model_sha256: str,
    esm_protocol: Mapping[str, Any],
    recover_incomplete: bool = False,
    stage_callback: Any = None,
) -> dict[str, Any]:
    phase_started = time.monotonic()
    phase = 'source_and_mapping'
    def mark(next_phase):
        nonlocal phase_started, phase
        now = time.monotonic()
        if stage_callback is not None:
            print(f'[PT_V2_STAGE] sample={Path(aidocking_sample_dir).name} phase={phase} elapsed_sec={now-phase_started:.3f}', flush=True)
            stage_callback(f'{next_phase}:{Path(aidocking_sample_dir).name}')
        phase, phase_started = next_phase, now
    if stage_callback is not None:
        stage_callback(f'{phase}:{Path(aidocking_sample_dir).name}')
    profile = profile if isinstance(profile, BuildProfile) else BuildProfile(str(profile))
    source_dir = Path(aidocking_sample_dir).expanduser().resolve()
    source_manifest = _verify_aidocking_sample(source_dir)
    if profile is BuildProfile.GENERATOR_TRAINING:
        docking_capability = str(source_manifest.get("docking_capability", ""))
        if docking_capability == "RIGID_HOLO_RECEPTOR":
            raise ValueError(
                "RIGID_HOLO_RECEPTOR_UNSUPPORTED_BY_CURRENT_PT_PROFILE"
            )
        if docking_capability != "FLEXIBLE_APO_TO_HOLO":
            raise ValueError("UNKNOWN_DOCKING_CAPABILITY")
        protein_target_relative_path = str(
            source_manifest.get("protein_target_relative_path", "")
        )
        if (
            not protein_target_relative_path
            or not (source_dir / protein_target_relative_path).is_file()
        ):
            raise ValueError("MISSING_REQUIRED_HOLO_PROTEIN_TARGET")
        _check_protein_mapping_before_seed(
            source_dir / "input" / "apo.pdb",
            source_dir / protein_target_relative_path,
        )
    suid = str(source_manifest["sample_uid"])
    ssuid = str(source_manifest["source_snapshot_uid"])
    source_build_uid = str(source_manifest["build_uid"])
    conformer_protocol = conformer_protocol or CanonicalConformerProtocol()
    anchor_config = anchor_config or AnchorConfig()
    torsion_protocol = resolve_torsion_v2_protocol()
    reachability_protocol = ReachabilityProtocol(
        optimizer_seed=int(conformer_protocol.random_seed)
    )
    protocol_bundle = {
        "pt": PT_V2_CONTRACT,
        "aidocking_source_build_uid": source_build_uid,
        "canonical_conformer": conformer_protocol.payload(),
        "torsion": {
            "schema_version": TORSION_V2_SCHEMA_VERSION,
            "protocol": torsion_protocol.payload(),
            "protocol_signature": torsion_protocol.signature(),
        },
        "reachability": reachability_protocol.payload(),
        "ligand_static_chemistry": LIGAND_STATIC_CHEMISTRY_PROTOCOL,
        "ligand_torsion_target": LIGAND_TORSION_TARGET_PROTOCOL,
        "protein_geometry_input": PROTEIN_GEOMETRY_INPUT_PROTOCOL,
        "protein_endpoint_target": PROTEIN_ENDPOINT_TARGET_PROTOCOL,
        "target_alignment_gauge": TARGET_ALIGNMENT_PROTOCOL,
        "protein_chain_mapping": PROTEIN_CHAIN_MAPPING_PROTOCOL,
        "protein_esm_input": {
            "model_sha256": str(esm_model_sha256),
            **dict(esm_protocol),
        },
        "lowrank_domain_motion": "RETIRED_NOT_BUILT",
    }
    buid = build_uid(
        manifest_sha256=sha256_file(source_dir / "artifact_manifest.json"),
        protocol_bundle=protocol_bundle,
        software_versions=runtime_versions(),
        build_parameters={"profile": profile.value, "inter_topology": "implicit"},
    )
    output_root = Path(output_root).expanduser().resolve()
    samples_root = output_root / "samples"
    staging_root = output_root / ".staging"
    samples_root.mkdir(parents=True, exist_ok=True)
    staging_root.mkdir(parents=True, exist_ok=True)
    sample_name = safe_raw_sample_component(
        str(source_manifest["raw_sample_id"])
    )
    final = samples_root / sample_name
    if final.exists():
        if (final / "artifact_manifest.json").is_file():
            existing = _read_json(final / "artifact_manifest.json")
            if (
                str(existing.get("sample_uid", "")) == suid
                and str(existing.get("source_snapshot_uid", "")) == ssuid
                and str(existing.get("build_uid", "")) == buid
            ):
                for entry in existing.get("artifacts", []):
                    path = final / str(entry["relative_path"])
                    if not path.is_file() or sha256_file(path) != str(
                        entry["content_sha256"]
                    ):
                        raise RuntimeError(f"PUBLISHED_PT_V2_ARTIFACT_CORRUPT:{path}")
                return dict(existing) | {
                    "sample_dir": str(final),
                    "sample_manifest_sha256": sha256_file(
                        final / "artifact_manifest.json"
                    ),
                    "reused": True,
                }
            raise FileExistsError(
                f"published sample exists with different source/build identity: {final}"
            )
        if not recover_incomplete:
            raise RuntimeError(f"INCOMPLETE_PT_V2_SAMPLE_EXISTS:{final}")
        quarantine = output_root / ".quarantine"
        quarantine.mkdir(parents=True, exist_ok=True)
        os.replace(final, quarantine / f"{sample_name}.{uuid.uuid4().hex}")
    stage = staging_root / f"{sample_name[:16]}.{os.getpid()}.{uuid.uuid4().hex[:10]}"
    stage.mkdir(parents=False, exist_ok=False)
    try:
        mark('seed_and_input_graph')
        input_graph, torsion_payload, seed_mol, topology = _input_graph(
            apo_pdb=source_dir / "input" / "apo.pdb",
            identity_sdf=source_dir / "input" / "ligand_identity.sdf",
            conformer_protocol=conformer_protocol,
            anchor_config=anchor_config,
        )
        if (
            topology.protocol.payload() != torsion_protocol.payload()
            or topology.protocol.signature() != torsion_protocol.signature()
        ):
            raise RuntimeError("PT_V2_TORSION_PROTOCOL_BUILD_IDENTITY_MISMATCH")
        if topology.identity.identity_uid != str(source_manifest["ligand_identity_uid"]):
            raise ValueError("AIDOCKING_PT_IDENTITY_UID_MISMATCH")
        source_provenance = _read_json(source_dir / "provenance.json")
        validate_aidocking_atom_mapping_provenance(
            source_provenance,
            identity_atom_count=int(topology.identity.source_atom_count),
            target_atom_count=int(topology.identity.source_atom_count),
        )
        if int(topology.identity.source_atom_count) != int(topology.identity.heavy_atom_count):
            raise ValueError("AIDOCKING_ARTIFACT_IS_NOT_HEAVY_ONLY")
        input_graph["aidocking_ligand_artifact_atom_order_uid"] = str(
            source_manifest["ligand_atom_order_uid"]
        )
        input_graph["sample_uid"] = suid
        input_graph["source_snapshot_uid"] = ssuid
        input_graph["build_uid"] = buid
        mark('protein_inputs_and_esm')
        protein_atom_input, protein_flex_input, protein_esm_input = (
            _build_apo_only_protein_inputs(
            stage=stage,
            input_graph=input_graph,
            apo_pdb=source_dir / "input" / "apo.pdb",
            complex_id=str(source_manifest["raw_sample_id"]),
            esm_embedder=esm_embedder,
            esm_model_sha256=str(esm_model_sha256),
            esm_output_dtype=str(esm_protocol["output_dtype"]),
            )
        )
        mark('input_serialization')
        if (
            profile is BuildProfile.GENERATOR_TRAINING
            and int(
                np.asarray(
                    protein_flex_input["prot_res_frame_input_valid"],
                    dtype=np.uint8,
                ).sum()
            )
            <= 0
        ):
            raise ValueError("NO_RESIDUE_FRAME_FEASIBILITY")
        input_graph["protein_residue_order_uid"] = str(
            protein_atom_input["protein_residue_order_uid"]
        )
        input_graph["protein_atom_order_uid"] = str(
            protein_atom_input["protein_atom_order_uid"]
        )
        ligand_chemistry_input = build_ligand_static_chemistry(
            seed_mol,
            ligand_identity_uid=topology.identity.identity_uid,
            ligand_atom_order_uid=topology.identity.atom_order_uid,
        )
        # Validate the same serialized INPUT ownership contract as the loader
        # before publishing a sample/root, not only after the whole build.
        from .loader import _merge_input_payload

        merged_input_check = _to_torch_safe(dict(input_graph))
        for owner, payload in (
            ("ligand_static_chemistry_input", ligand_chemistry_input),
            ("protein_atom_input", protein_atom_input),
            ("protein_flex_topology_input", protein_flex_input),
            ("protein_esm_input", protein_esm_input),
        ):
            _merge_input_payload(merged_input_check, _to_torch_safe(payload), owner=owner)
        del merged_input_check
        source_metadata = {
            "sample_uid": suid,
            "source_snapshot_uid": ssuid,
            "build_uid": buid,
            "aidocking_source_build_uid": source_build_uid,
            "profile": profile.value,
            "input_target_visibility_enforced": True,
            "lowrank_domain_motion": "RETIRED_NOT_BUILT",
            "esm_model_sha256": str(esm_model_sha256),
            "esm_protocol": dict(esm_protocol),
        }
        _save_pt_checked(stage / "input" / "graph.pt", input_graph)
        _save_pt_checked(stage / "input" / "torsion_v2_topology.pt", torsion_payload)
        _save_pt_checked(
            stage / "input" / "ligand_static_chemistry_input.pt",
            ligand_chemistry_input,
        )
        _save_pt_checked(stage / "input" / "protein_atom_input.pt", protein_atom_input)
        _save_pt_checked(
            stage / "input" / "protein_flex_topology_input.pt",
            protein_flex_input,
        )
        _save_pt_checked(
            stage / "input" / "protein_esm_input.pt",
            protein_esm_input,
        )
        _write_fsync(
            stage / "input" / "source_metadata.json",
            canonical_json_bytes(source_metadata),
        )
        artifacts = [
            _artifact_entry(
                stage=stage,
                relative_path="input/ligand_static_chemistry_input.pt",
                artifact_type="ligand_static_chemistry_input",
                visibility="INPUT",
                payload_keys=list(ligand_chemistry_input),
                sample_uid=suid,
                source_snapshot_uid=ssuid,
                build_uid_value=buid,
            ),
            _artifact_entry(
                stage=stage,
                relative_path="input/graph.pt",
                artifact_type="input_graph",
                visibility="INPUT",
                payload_keys=list(input_graph),
                sample_uid=suid,
                source_snapshot_uid=ssuid,
                build_uid_value=buid,
            ),
            _artifact_entry(
                stage=stage,
                relative_path="input/protein_esm_input.pt",
                artifact_type="protein_esm_input",
                visibility="INPUT",
                payload_keys=list(protein_esm_input),
                sample_uid=suid,
                source_snapshot_uid=ssuid,
                build_uid_value=buid,
            ),
            _artifact_entry(
                stage=stage,
                relative_path="input/protein_atom_input.pt",
                artifact_type="protein_atom_input",
                visibility="INPUT",
                payload_keys=list(protein_atom_input),
                sample_uid=suid,
                source_snapshot_uid=ssuid,
                build_uid_value=buid,
            ),
            _artifact_entry(
                stage=stage,
                relative_path="input/protein_flex_topology_input.pt",
                artifact_type="protein_flex_topology_input",
                visibility="INPUT",
                payload_keys=list(protein_flex_input),
                sample_uid=suid,
                source_snapshot_uid=ssuid,
                build_uid_value=buid,
            ),
            _artifact_entry(
                stage=stage,
                relative_path="input/torsion_v2_topology.pt",
                artifact_type="torsion_v2_topology",
                visibility="INPUT",
                payload_keys=list(torsion_payload),
                sample_uid=suid,
                source_snapshot_uid=ssuid,
                build_uid_value=buid,
            ),
            _artifact_entry(
                stage=stage,
                relative_path="input/source_metadata.json",
                artifact_type="source_metadata",
                visibility="INPUT",
                payload_keys=list(source_metadata),
                sample_uid=suid,
                source_snapshot_uid=ssuid,
                build_uid_value=buid,
            ),
        ]
        qc: dict[str, Any] = {
            "ok": True,
            "profile": profile.value,
            "input_artifact_count": 7,
            "target_artifact_count": 0,
        }
        if profile is not BuildProfile.INPUT_ONLY:
            mark('target_alignment')
            target_heavy = _load_canonical_target_from_aidocking_pair(
                identity_sdf=source_dir / "input" / "ligand_identity.sdf",
                target_sdf=source_dir / "target" / "ligand_holo_target.sdf",
                canonical_reference_mol=seed_mol,
                canonical_to_artifact_atom=input_graph[
                    "ligand_canonical_heavy_to_artifact_atom"
                ],
                expected_identity_uid=topology.identity.identity_uid,
                expected_artifact_atom_order_uid=str(
                    source_manifest["ligand_atom_order_uid"]
                ),
            )
            normalized_files = Apo2MolFiles(
                sample_dir=source_dir,
                complex_id=str(source_manifest["raw_sample_id"]),
                apo_prot=source_dir / "input" / "apo.pdb",
                holo_prot=source_dir / "target" / "holo.pdb",
                ligand_sdf=source_dir / "target" / "ligand_holo_target.sdf",
            )
            alignment, bridge, coflow_qc, target_apo_mol = build_apo_holo_sidecars(
                files=normalized_files,
                apo_graph_res_ids=input_graph["prot_res_ids"],
                ligand_mol_holo=target_heavy,
                protein_atom_scope="heavy",
            )
            alignment, bridge = _align_protein_atom_target_order(
                protein_atom_input=protein_atom_input,
                alignment=alignment,
                bridge=bridge,
            )
            _require_protein_mapping_contract(coflow_qc)
            if int(coflow_qc.get("n_protein_atom_targets", 0)) <= 0:
                raise ValueError(
                    "PROTEIN_TARGET_CONTRACT_FAILED:NO_PROTEIN_ATOM_TARGETS"
                )
            target_apo_heavy, aligned_identity = canonical_heavy_identity(target_apo_mol)
            if aligned_identity.identity_uid != topology.identity.identity_uid:
                raise ValueError("ALIGNED_TARGET_IDENTITY_UID_MISMATCH")
            target_xyz = np.asarray(
                target_apo_heavy.GetConformer(0).GetPositions(), dtype=np.float32
            )
            mark('ligand_reachability')
            projection = measure_reachability(
                seed_mol,
                topology,
                np.asarray(input_graph["lig_atom_pos_seed"], dtype=np.float32),
                target_xyz,
                protocol=reachability_protocol,
            )
            mark('target_serialization')
            projection_payload = projection.payload()
            torsion_targets = build_ligand_torsion_targets(
                torsion_payload, input_graph["lig_atom_pos_seed"], target_xyz,
                projection_payload,
            )
            target_graph = {
                "target_lig_atom_pos_holo_apo": target_xyz,
                "target_lig_atom_valid": np.ones(
                    (target_xyz.shape[0],), dtype=np.uint8
                ),
                "target_lig_atom_pos_reachable_projection": np.asarray(
                    projection.optimized_xyz, dtype=np.float32
                ),
                **torsion_targets,
                "target_ligand_identity_uid": topology.identity.identity_uid,
                "target_ligand_atom_order_uid": topology.identity.atom_order_uid,
                "target_frame": "APO_ALIGNED_TARGET_ONLY",
                "projection_semantics": "TARGET_ONLY_STRICT_TORSION_V2_REACHABILITY",
                "torsion_v2_reachability": projection_payload,
            }
            protein_endpoint_target, alignment_target_provenance = (
                build_strict_protein_targets(
                    atom_input=protein_atom_input,
                    flex_input=protein_flex_input,
                    alignment=alignment,
                )
            )
            if (
                profile is BuildProfile.GENERATOR_TRAINING
                and int(
                    np.asarray(
                        protein_endpoint_target["target_res_frame_loss_weight"]
                    ).sum()
                )
                <= 0
            ):
                raise ValueError(
                    "PROTEIN_TARGET_CONTRACT_FAILED:NO_ACTIONABLE_RESIDUE_FRAME_TARGETS"
                )
            _save_pt_checked(stage / "target" / "target_graph.pt", target_graph)
            _save_pt_checked(
                stage / "target" / "protein_endpoint_target.pt",
                protein_endpoint_target,
            )
            _save_pt_checked(
                stage / "target" / "alignment_target_provenance.pt",
                alignment_target_provenance,
            )
            for rel, atype, payload in (
                ("target/target_graph.pt", "target_graph", target_graph),
                (
                    "target/protein_endpoint_target.pt",
                    "protein_endpoint_target",
                    protein_endpoint_target,
                ),
                (
                    "target/alignment_target_provenance.pt",
                    "alignment_target_provenance",
                    alignment_target_provenance,
                ),
            ):
                artifacts.append(
                    _artifact_entry(
                        stage=stage,
                        relative_path=rel,
                        artifact_type=atype,
                        visibility="TARGET",
                        payload_keys=list(payload),
                        sample_uid=suid,
                        source_snapshot_uid=ssuid,
                        build_uid_value=buid,
                    )
                )
            qc.update(
                {
                    "target_artifact_count": 3,
                    "coflow_qc_ok": bool(coflow_qc.get("ok", False)),
                    "coflow_qc_code": str(coflow_qc.get("code", "")),
                    "n_common_res": int(coflow_qc.get("n_common_res", 0)),
                    "ligand_v2_reachable_projection_rmsd": float(
                        projection.optimized_reachable_rmsd
                    ),
                    "ligand_v2_rigid_only_rmsd": float(
                        projection.rigid_only_rmsd
                    ),
                    "ligand_v2_reachability_failure_codes": list(
                        projection.failure_codes
                    ),
                }
            )
        required = required_pt_artifacts(profile)
        actual = {str(entry["artifact_type"]) for entry in artifacts}
        if missing := sorted(required - actual):
            raise ValueError(f"PT_V2_REQUIRED_ARTIFACTS_MISSING:{missing}")
        manifest = {
            "contract_version": PT_V2_CONTRACT,
            "sample_uid": suid,
            "source_snapshot_uid": ssuid,
            "build_uid": buid,
            "aidocking_source_build_uid": source_build_uid,
            "raw_sample_id": source_manifest["raw_sample_id"],
            "sample_directory": sample_name,
            "profile": profile.value,
            "ligand_identity_uid": topology.identity.identity_uid,
            "ligand_mapping_uid": topology.identity.mapping_uid,
            "ligand_atom_order_uid": topology.identity.atom_order_uid,
            "protein_residue_order_uid": protein_atom_input[
                "protein_residue_order_uid"
            ],
            "protein_atom_order_uid": protein_atom_input[
                "protein_atom_order_uid"
            ],
            "canonical_seed_uid": input_graph["canonical_seed_uid"],
            "runtime_feature_contract_id": "coflowdock_no_lowrank_domain_response_v1",
            "artifacts": artifacts,
            "qc": qc,
        }
        _write_fsync(stage / ".artifact_manifest.pending.json", canonical_json_bytes(manifest))
        os.replace(stage, final)
        os.replace(
            final / ".artifact_manifest.pending.json",
            final / "artifact_manifest.json",
        )
        return manifest | {
            "sample_dir": str(final),
            "sample_manifest_sha256": sha256_file(
                final / "artifact_manifest.json"
            ),
        }
    except Exception:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
        raise


def _initialize_pt_v2_worker(resource: Any) -> dict[str, Any]:
    """Create one persistent ESM owner for a bounded PT worker slot."""

    if not isinstance(resource, Mapping):
        raise TypeError("PT_V2_WORKER_RESOURCE_MAPPING_REQUIRED")
    required = {
        "worker_slot",
        "device",
        "esm_model_path",
        "esm_model_sha256",
        "esm_protocol",
    }
    missing = sorted(required - set(resource))
    if missing:
        raise ValueError(f"PT_V2_WORKER_RESOURCE_FIELDS_MISSING:{missing}")
    device = str(resource["device"]).strip()
    if not device:
        raise ValueError("PT_V2_WORKER_DEVICE_EMPTY")
    protocol = dict(resource["esm_protocol"])
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # A freshly spawned worker normally accepts both calls.  Some PyTorch
        # builds initialize the interop pool while importing; the inherited
        # OMP/BLAS limits still enforce the one-native-thread contract.
        pass
    if device.startswith("cuda"):
        torch.cuda.set_device(torch.device(device))
    esm_builder = _load_script_module(
        "mfd_data_v2_shared_esm_builder",
        "build_protein_esmembedding_sidecar_v2.py",
    )
    embedder = esm_builder.ESM2Embedder(
        model_path=str(resource["esm_model_path"]),
        device=device,
        layer=int(protocol["layer"]),
        model_dtype=str(protocol["model_dtype"]),
        chunk_len=int(protocol["chunk_len"]),
        overlap=int(protocol["overlap"]),
    )
    print(
        "[PT_V2_WORKER_READY] "
        f"slot={int(resource['worker_slot'])} pid={os.getpid()} device={device}",
        flush=True,
    )
    return {
        "worker_slot": int(resource["worker_slot"]),
        "device": device,
        "esm_embedder": embedder,
        "esm_model_sha256": str(resource["esm_model_sha256"]),
        "esm_protocol": protocol,
    }


def _build_pt_v2_worker_task(
    payload: Any,
    *,
    worker_state: Any,
    stage_callback: Any = None,
) -> dict[str, Any]:
    """Build one sample using the ESM model resident in this worker."""

    if not isinstance(payload, Mapping) or not isinstance(worker_state, Mapping):
        raise TypeError("PT_V2_WORKER_TASK_MAPPING_REQUIRED")
    sample_dir = Path(str(payload["sample_dir"]))
    if stage_callback is not None:
        stage_callback(f"PT_SAMPLE:{sample_dir.name}")
    started = time.monotonic()
    row = build_pt_v2_sample(
        aidocking_sample_dir=sample_dir,
        output_root=str(payload["output_root"]),
        profile=str(payload["profile"]),
        esm_embedder=worker_state["esm_embedder"],
        esm_model_sha256=str(worker_state["esm_model_sha256"]),
        esm_protocol=dict(worker_state["esm_protocol"]),
        recover_incomplete=bool(payload["recover_incomplete"]),
        stage_callback=stage_callback,
    )
    expected_uid = str(payload["expected_sample_uid"])
    if str(row.get("sample_uid", "")) != expected_uid:
        raise RuntimeError(
            "PT_V2_WORKER_SAMPLE_UID_MISMATCH:"
            f"expected={expected_uid}:actual={row.get('sample_uid')}"
        )
    return {
        "row": row,
        "elapsed_sec": float(time.monotonic() - started),
        "worker_slot": int(worker_state["worker_slot"]),
        "device": str(worker_state["device"]),
    }


def _cleanup_pt_v2_abnormal_worker(
    payload: Any,
    worker_pid: int,
    reason: str,
) -> None:
    """Quarantine only staging owned by the abnormal PT worker PID."""

    if worker_pid <= 0 or not isinstance(payload, Mapping):
        return
    output_root = Path(str(payload["output_root"]))
    staging_root = output_root / ".staging"
    if not staging_root.is_dir():
        return
    quarantine = output_root / ".quarantine"
    for partial in staging_root.glob(f"*.{worker_pid}.*"):
        quarantine.mkdir(parents=True, exist_ok=True)
        os.replace(
            partial,
            quarantine / f"{reason}.{partial.name}.{uuid.uuid4().hex[:8]}",
        )


def _pt_v2_worker_resources(
    *,
    devices: Sequence[str],
    workers_per_device: int,
    sample_count: int,
    esm_model_path: Path,
    esm_model_sha256: str,
    esm_protocol: Mapping[str, Any],
) -> list[dict[str, Any]]:
    base_devices = [str(device).strip() for device in devices]
    if any(not device for device in base_devices):
        raise ValueError("PT_V2_WORKER_DEVICE_EMPTY")
    if len(base_devices) != len(set(base_devices)):
        raise ValueError("PT_V2_WORKER_BASE_DEVICES_MUST_BE_UNIQUE")
    replicas = int(workers_per_device)
    if replicas <= 0:
        raise ValueError("PT_V2_WORKERS_PER_DEVICE_MUST_BE_POSITIVE")
    resources: list[dict[str, Any]] = []
    for device in base_devices:
        for replica in range(replicas):
            resources.append(
                {
                    "worker_slot": len(resources),
                    "device": device,
                    "device_replica": replica,
                    "esm_model_path": str(esm_model_path),
                    "esm_model_sha256": str(esm_model_sha256),
                    "esm_protocol": dict(esm_protocol),
                }
            )
    return resources[: max(0, int(sample_count))]


def _collect_parallel_pt_v2_results(
    *,
    sample_dirs: Sequence[Path],
    selected_source_uids: Sequence[str],
    envelopes: Mapping[str, Mapping[str, Any]],
    sample_timeout_sec: float,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[float]]:
    """Restore frozen-manifest order regardless of worker completion order."""

    if len(sample_dirs) != len(selected_source_uids):
        raise ValueError("PT_V2_PARALLEL_SELECTION_LENGTH_MISMATCH")
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    elapsed: list[float] = []
    for index, (sample_dir, expected_uid) in enumerate(
        zip(sample_dirs, selected_source_uids), start=1
    ):
        task_id = f"{index}:{expected_uid}"
        envelope = envelopes.get(task_id)
        if not isinstance(envelope, Mapping):
            failures.append(
                {
                    "sample_dir": str(sample_dir),
                    "reason": "RuntimeError:PT_V2_WORKER_RESULT_MISSING",
                }
            )
            continue
        status = str(envelope.get("status", ""))
        if status == "OK":
            value = envelope.get("value")
            if not isinstance(value, Mapping) or not isinstance(
                value.get("row"), Mapping
            ):
                failures.append(
                    {
                        "sample_dir": str(sample_dir),
                        "reason": "RuntimeError:PT_V2_WORKER_RESULT_CONTRACT",
                    }
                )
                continue
            row = dict(value["row"])
            if str(row.get("sample_uid", "")) != str(expected_uid):
                failures.append(
                    {
                        "sample_dir": str(sample_dir),
                        "reason": "RuntimeError:PT_V2_WORKER_RESULT_UID_MISMATCH",
                    }
                )
                continue
            rows.append(row)
            elapsed.append(float(value.get("elapsed_sec", 0.0)))
            continue
        stage = str(envelope.get("stage", "UNKNOWN"))
        if status == "TIMEOUT":
            reason = (
                "TimeoutError:PT_V2_SAMPLE_TIMEOUT:"
                f"stage={stage}:timeout_sec={float(sample_timeout_sec):g}"
            )
        elif status == "WORKER_CRASH":
            reason = (
                "RuntimeError:PT_V2_WORKER_EXITED:"
                f"stage={stage}:exitcode={envelope.get('exitcode')}"
            )
        else:
            reason = (
                f"{str(envelope.get('error_type', 'RuntimeError'))}:"
                f"{str(envelope.get('error', 'PT_V2_WORKER_FAILURE'))}"
            )
        failures.append({"sample_dir": str(sample_dir), "reason": reason})
    return rows, failures, elapsed


def _archive_previous_pt_v2_build_report(
    root: Path,
    *,
    recover_incomplete: bool,
) -> dict[str, str]:
    """Preserve first-failure evidence before a recovery attempt."""

    report = root / "build_report.json"
    pending = root / ".root_manifest.pending.json"
    existing = [path for path in (report, pending) if path.exists()]
    if existing and not recover_incomplete:
        raise RuntimeError(
            "PT_V2_UNPUBLISHED_BUILD_STATE_EXISTS_USE_RECOVER_INCOMPLETE:"
            + ",".join(str(path) for path in existing)
        )
    if not existing:
        return {}
    history = root / "recovery_history"
    history.mkdir(parents=True, exist_ok=True)
    archived: dict[str, str] = {}
    for path in existing:
        digest = sha256_file(path)
        target = history / f"{path.name}.{digest[:16]}"
        if target.exists():
            if sha256_file(target) != digest:
                raise RuntimeError(f"PT_V2_RECOVERY_HISTORY_HASH_COLLISION:{target}")
            path.unlink()
        else:
            os.replace(path, target)
        archived[path.name] = target.relative_to(root).as_posix()
        archived[f"{path.name}_sha256"] = digest
    return archived


def _exclusive_pt_root(builder):
    @wraps(builder)
    def locked(*args, **kwargs):
        root = Path(kwargs["output_root"]).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        # Never unlink the lock inode: another coordinator may already have it
        # open. OS locks release on process exit, including a crash.
        with (root / ".pt_build.lock").open("a+b") as handle:
            if os.name == "nt":
                import msvcrt
                if handle.tell() == 0:
                    handle.write(b"0")
                    handle.flush()
                handle.seek(0)
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as exc:
                    raise RuntimeError(f"PT_V2_ROOT_BUILD_ALREADY_RUNNING:{root}") from exc
                try:
                    return builder(*args, **kwargs)
                finally:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    raise RuntimeError(f"PT_V2_ROOT_BUILD_ALREADY_RUNNING:{root}") from exc
                try:
                    return builder(*args, **kwargs)
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return locked


@_exclusive_pt_root
def build_pt_v2_root(
    *,
    aidocking_root: str | Path,
    output_root: str | Path,
    profile: BuildProfile | str = BuildProfile.GENERATOR_TRAINING,
    esm_model_path: str | Path,
    esm_device: str = "cuda",
    esm_layer: int = -1,
    esm_model_dtype: str = "fp16",
    esm_output_dtype: str = "fp16",
    esm_chunk_len: int = 1022,
    esm_overlap: int = 128,
    limit: int = 0,
    fixed_sample_manifest: str | Path | None = None,
    progress_every: int = 10,
    recover_incomplete: bool = False,
    pt_worker_devices: Sequence[str] = (),
    pt_workers_per_device: int = 1,
    pt_sample_timeout_sec: float = 3600.0,
    pt_supervisor_poll_sec: float = 2.0,
    pt_terminate_grace_sec: float = 10.0,
    pt_max_tasks_per_worker: int = 1000,
) -> dict[str, Any]:
    profile = profile if isinstance(profile, BuildProfile) else BuildProfile(str(profile))
    root = Path(output_root).expanduser().resolve()
    published_manifest = root / "root_manifest.json"
    if published_manifest.exists():
        raise FileExistsError(
            "PT_V2_ROOT_ALREADY_PUBLISHED_IMMUTABLE:"
            f"{published_manifest}. Use the verify command for an existing root "
            "or choose a fresh output root."
        )
    root.mkdir(parents=True, exist_ok=True)
    recovery_history = _archive_previous_pt_v2_build_report(
        root,
        recover_incomplete=bool(recover_incomplete),
    )
    source_root = Path(aidocking_root).expanduser().resolve()
    verify_aidocking_v2_root(source_root)
    esm_model = Path(esm_model_path).expanduser().resolve()
    if not esm_model.is_file():
        raise FileNotFoundError(f"ESM checkpoint not found: {esm_model}")
    esm_model_sha256 = sha256_file(esm_model)
    esm_protocol = {
        "backend": "esm2",
        "layer": int(esm_layer),
        "model_dtype": str(esm_model_dtype),
        "output_dtype": str(esm_output_dtype),
        "chunk_len": int(esm_chunk_len),
        "overlap": int(esm_overlap),
    }
    source_manifest = _read_json(source_root / "root_manifest.json")
    if str(source_manifest.get("contract_version", "")) != AIDOCKING_V2_CONTRACT:
        raise ValueError("AIDOCKING_ROOT_MANIFEST_CONTRACT_MISMATCH")
    expected_source_rows = source_manifest.get("samples")
    if not isinstance(expected_source_rows, list):
        raise TypeError("AIDOCKING_ROOT_SAMPLE_INDEX_MISSING")
    discovered_dirs = sorted(
        p for p in (source_root / "samples").iterdir() if p.is_dir()
    )
    dirs_by_uid: dict[str, Path] = {}
    actual_source_rows: dict[str, dict[str, str]] = {}
    for path in discovered_dirs:
        manifest = _read_json(path / "artifact_manifest.json")
        uid = str(manifest.get("sample_uid", ""))
        if not uid or uid in dirs_by_uid:
            raise ValueError(f"AIDOCKING_ROOT_DUPLICATE_OR_EMPTY_SAMPLE_UID:{uid}")
        dirs_by_uid[uid] = path
        actual_source_rows[uid] = {
            "sample_uid": uid,
            "source_snapshot_uid": str(manifest.get("source_snapshot_uid", "")),
            "build_uid": str(manifest.get("build_uid", "")),
            "raw_sample_id": str(manifest.get("raw_sample_id", "")),
            "sample_directory": str(manifest.get("sample_directory", "")),
            "sample_manifest_sha256": sha256_file(
                path / "artifact_manifest.json"
            ),
        }
    expected_normalized = [
        {
            "sample_uid": str(row.get("sample_uid", "")),
            "source_snapshot_uid": str(row.get("source_snapshot_uid", "")),
            "build_uid": str(row.get("build_uid", "")),
            "raw_sample_id": str(row.get("raw_sample_id", "")),
            "sample_directory": str(row.get("sample_directory", "")),
            "sample_manifest_sha256": str(
                row.get("sample_manifest_sha256", "")
            ),
        }
        for row in expected_source_rows
    ]
    expected_source_uids = [row["sample_uid"] for row in expected_normalized]
    if (
        len(set(expected_source_uids)) != len(expected_source_uids)
        or set(dirs_by_uid) != set(expected_source_uids)
        or any(actual_source_rows[row["sample_uid"]] != row for row in expected_normalized)
    ):
        raise ValueError(
            "AIDOCKING_ROOT_SAMPLE_INDEX_MISMATCH "
            f"expected_n={len(expected_source_uids)} actual_n={len(dirs_by_uid)}"
        )
    fixed_manifest_sha256 = ""
    selected_source_uids = list(expected_source_uids)
    if fixed_sample_manifest:
        if limit > 0:
            raise ValueError("PT_V2_FIXED_SAMPLE_MANIFEST_AND_LIMIT_MUTUALLY_EXCLUSIVE")
        fixed_path = Path(fixed_sample_manifest).expanduser().resolve()
        if not fixed_path.is_file():
            raise FileNotFoundError(fixed_path)
        fixed_manifest_sha256 = sha256_file(fixed_path)
        selected_source_uids = []
        seen_selected: set[str] = set()
        source_root_uid = str(source_manifest.get("root_build_uid", ""))
        rows = []
        for line_number, line in enumerate(
            fixed_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"PT_V2_FIXED_MANIFEST_JSONL_REQUIRED:line={line_number}"
                ) from exc
            if not isinstance(row, Mapping):
                raise TypeError(
                    f"PT_V2_FIXED_MANIFEST_ROW_MAPPING_REQUIRED:line={line_number}"
                )
            rows.append(dict(row))
        if not rows:
            raise ValueError("PT_V2_FIXED_MANIFEST_EMPTY")
        has_root_binding = [bool(str(row.get("root_build_uid", ""))) for row in rows]
        if any(has_root_binding) and not all(has_root_binding):
            raise ValueError("PT_V2_FIXED_MANIFEST_MIXED_ROOT_BINDING")
        rows_for_root = (
            [row for row in rows if str(row["root_build_uid"]) == source_root_uid]
            if all(has_root_binding)
            else rows
        )
        raw_to_uid = {
            row["raw_sample_id"]: row["sample_uid"] for row in expected_normalized
        }
        for row in rows_for_root:
            raw_id = str(row.get("raw_sample_id", ""))
            if not raw_id or raw_id not in raw_to_uid:
                raise ValueError(
                    f"PT_V2_FIXED_MANIFEST_SAMPLE_NOT_IN_BOUND_ROOT:{raw_id}"
                )
            uid = str(row.get("sample_uid", raw_to_uid[raw_id]))
            if uid != raw_to_uid[raw_id]:
                raise ValueError(
                    f"PT_V2_FIXED_MANIFEST_SAMPLE_UID_MISMATCH:{raw_id}"
                )
            if uid in seen_selected:
                raise ValueError(f"PT_V2_FIXED_MANIFEST_DUPLICATE_SAMPLE:{raw_id}")
            seen_selected.add(uid)
            selected_source_uids.append(uid)
        if not selected_source_uids:
            raise ValueError(
                f"PT_V2_FIXED_MANIFEST_HAS_NO_ROWS_FOR_ROOT:{source_root_uid}"
            )
    sample_dirs = [dirs_by_uid[uid] for uid in selected_source_uids]
    if limit > 0:
        selected_source_uids = selected_source_uids[: int(limit)]
        sample_dirs = sample_dirs[: int(limit)]
    if not sample_dirs:
        raise RuntimeError(f"PT_V2_NO_SOURCE_SAMPLES:{source_root}")
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    progress_every = max(1, int(progress_every))
    started = time.monotonic()
    base_worker_devices = tuple(str(device).strip() for device in pt_worker_devices)
    if not base_worker_devices and int(pt_workers_per_device) != 1:
        raise ValueError(
            "PT_V2_WORKERS_PER_DEVICE_REQUIRES_PT_WORKER_DEVICES"
        )
    worker_resources = _pt_v2_worker_resources(
        devices=base_worker_devices,
        workers_per_device=int(pt_workers_per_device),
        sample_count=len(sample_dirs),
        esm_model_path=esm_model,
        esm_model_sha256=esm_model_sha256,
        esm_protocol=esm_protocol,
    )
    sample_elapsed_sec: list[float] = []
    execution_supervisor: dict[str, Any]
    print(
        "[PT_V2_BUILD_START] "
        f"root={source_root} selected={len(sample_dirs)} profile={profile.value} "
        f"mode={'parallel_spawn' if worker_resources else 'serial'} "
        f"workers={len(worker_resources) if worker_resources else 1}",
        flush=True,
    )
    if worker_resources:
        if float(pt_sample_timeout_sec) <= 0:
            raise ValueError("PT_V2_SAMPLE_TIMEOUT_MUST_BE_POSITIVE")
        for variable in (
            "OMP_NUM_THREADS",
            "OMP_THREAD_LIMIT",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            os.environ[variable] = "1"
        from .bounded_executor import run_bounded_tasks

        tasks = []
        for source_index, (sample_dir, expected_uid) in enumerate(
            zip(sample_dirs, selected_source_uids), start=1
        ):
            task_id = f"{source_index}:{expected_uid}"
            tasks.append(
                (
                    task_id,
                    {
                        "sample_dir": str(sample_dir),
                        "output_root": str(root),
                        "profile": profile.value,
                        "recover_incomplete": bool(recover_incomplete),
                        "expected_sample_uid": str(expected_uid),
                    },
                )
            )
        envelopes, supervisor = run_bounded_tasks(
            tasks,
            worker_callable=_build_pt_v2_worker_task,
            workers=len(worker_resources),
            sample_timeout_sec=float(pt_sample_timeout_sec),
            supervisor_poll_sec=float(pt_supervisor_poll_sec),
            terminate_grace_sec=float(pt_terminate_grace_sec),
            max_tasks_per_worker=int(pt_max_tasks_per_worker),
            progress_every=progress_every,
            progress_label="PT_V2",
            abnormal_cleanup=_cleanup_pt_v2_abnormal_worker,
            worker_initializer=_initialize_pt_v2_worker,
            worker_resources=worker_resources,
            start_method="spawn",
        )
        rows, failures, sample_elapsed_sec = _collect_parallel_pt_v2_results(
            sample_dirs=sample_dirs,
            selected_source_uids=selected_source_uids,
            envelopes=envelopes,
            sample_timeout_sec=float(pt_sample_timeout_sec),
        )
        execution_supervisor = {
            "contract": "coflowdock-pt-v2-parallel-sample-builder-v1",
            "mode": "parallel_spawn",
            "base_worker_devices": list(base_worker_devices),
            "workers_per_device": int(pt_workers_per_device),
            **dict(supervisor),
        }
        failure_by_dir = {row["sample_dir"]: row["reason"] for row in failures}
        for source_index, sample_dir in enumerate(sample_dirs, start=1):
            reason = failure_by_dir.get(str(sample_dir))
            if reason is not None:
                print(
                    "[PT_V2_SAMPLE_FAIL] "
                    f"index={source_index}/{len(sample_dirs)} "
                    f"sample={sample_dir.name} reason={reason}",
                    flush=True,
                )
    else:
        esm_builder = _load_script_module(
            "mfd_data_v2_shared_esm_builder",
            "build_protein_esmembedding_sidecar_v2.py",
        )
        esm_embedder = esm_builder.ESM2Embedder(
            model_path=str(esm_model),
            device=str(esm_device),
            layer=int(esm_layer),
            model_dtype=str(esm_model_dtype),
            chunk_len=int(esm_chunk_len),
            overlap=int(esm_overlap),
        )
        for source_index, sample_dir in enumerate(sample_dirs, start=1):
            sample_started = time.monotonic()
            try:
                rows.append(
                    build_pt_v2_sample(
                        aidocking_sample_dir=sample_dir,
                        output_root=output_root,
                        profile=profile,
                        esm_embedder=esm_embedder,
                        esm_model_sha256=esm_model_sha256,
                        esm_protocol=esm_protocol,
                        recover_incomplete=recover_incomplete,
                    )
                )
                sample_elapsed_sec.append(time.monotonic() - sample_started)
            except Exception as exc:
                failures.append(
                    {
                        "sample_dir": str(sample_dir),
                        "reason": f"{type(exc).__name__}:{exc}",
                    }
                )
                print(
                    "[PT_V2_SAMPLE_FAIL] "
                    f"index={source_index}/{len(sample_dirs)} "
                    f"sample={sample_dir.name} reason={type(exc).__name__}:{exc}",
                    flush=True,
                )
            if (
                source_index == 1
                or source_index % progress_every == 0
                or source_index == len(sample_dirs)
            ):
                print(
                    "[PT_V2_PROGRESS] "
                    f"done={source_index}/{len(sample_dirs)} published={len(rows)} "
                    f"failed={len(failures)} "
                    f"elapsed_sec={time.monotonic() - started:.1f}",
                    flush=True,
                )
        execution_supervisor = {
            "contract": "coflowdock-pt-v2-parallel-sample-builder-v1",
            "mode": "serial",
            "worker_n": 1,
            "esm_device": str(esm_device),
            "timeout_n": 0,
            "worker_crash_n": 0,
            "worker_recycle_n": 0,
        }
    summary = {
        "contract_version": PT_V2_CONTRACT,
        "aidocking_root": str(source_root),
        "profile": profile.value,
        "esm_model_sha256": esm_model_sha256,
        "esm_protocol": esm_protocol,
        "n_selected": len(sample_dirs),
        "selection_limit": int(limit),
        "fixed_sample_manifest_sha256": fixed_manifest_sha256,
        "n_published": len(rows),
        "n_failed": len(failures),
        "samples": [
            {
                "sample_uid": row["sample_uid"],
                "build_uid": row["build_uid"],
                "raw_sample_id": row["raw_sample_id"],
                "sample_directory": row["sample_directory"],
                "sample_manifest_sha256": row["sample_manifest_sha256"],
            }
            for row in rows
        ],
        "failures": failures,
    }
    sample_index = summary["samples"]
    summary["sample_manifest_sha256"] = sha256_bytes(
        canonical_json_bytes(sample_index)
    )
    root_conformer_protocol = CanonicalConformerProtocol()
    root_torsion_protocol = resolve_torsion_v2_protocol()
    root_reachability_protocol = ReachabilityProtocol(
        optimizer_seed=int(root_conformer_protocol.random_seed)
    )
    root_protocol_bundle = {
        "pt": PT_V2_CONTRACT,
        "protein_chain_mapping": PROTEIN_CHAIN_MAPPING_PROTOCOL,
        "aidocking_root_build_uid": str(
            source_manifest.get("root_build_uid", "")
        ),
        "canonical_conformer": root_conformer_protocol.payload(),
        "torsion": {
            "schema_version": TORSION_V2_SCHEMA_VERSION,
            "protocol": root_torsion_protocol.payload(),
            "protocol_signature": root_torsion_protocol.signature(),
        },
        "reachability": root_reachability_protocol.payload(),
        "ligand_static_chemistry": LIGAND_STATIC_CHEMISTRY_PROTOCOL,
        "ligand_torsion_target": LIGAND_TORSION_TARGET_PROTOCOL,
        "protein_geometry_input": PROTEIN_GEOMETRY_INPUT_PROTOCOL,
        "protein_endpoint_target": PROTEIN_ENDPOINT_TARGET_PROTOCOL,
        "target_alignment_gauge": TARGET_ALIGNMENT_PROTOCOL,
        "protein_esm_input": {
            "model_sha256": str(esm_model_sha256),
            **dict(esm_protocol),
        },
    }
    root_software_versions = runtime_versions()
    root_build_parameters = {
        "profile": profile.value,
        "selection_limit": int(limit),
        "fixed_sample_manifest_sha256": fixed_manifest_sha256,
        "n_selected": len(sample_dirs),
        "esm_model_sha256": esm_model_sha256,
        "esm_protocol": esm_protocol,
    }
    summary["aidocking_root_build_uid"] = str(
        source_manifest.get("root_build_uid", "")
    )
    summary["root_protocol_bundle"] = root_protocol_bundle
    summary["root_software_versions"] = root_software_versions
    summary["root_build_parameters"] = root_build_parameters
    summary["root_build_uid"] = build_uid(
        manifest_sha256=str(summary["sample_manifest_sha256"]),
        protocol_bundle=root_protocol_bundle,
        software_versions=root_software_versions,
        build_parameters=root_build_parameters,
    )
    build_report = dict(summary)
    build_report["execution"] = {
        "wall_elapsed_sec": float(time.monotonic() - started),
        "completed_sample_elapsed_sec_sum": float(sum(sample_elapsed_sec)),
        "completed_sample_elapsed_sec_mean": (
            float(np.mean(sample_elapsed_sec)) if sample_elapsed_sec else 0.0
        ),
        "completed_sample_elapsed_sec_p50": (
            float(np.quantile(sample_elapsed_sec, 0.50))
            if sample_elapsed_sec
            else 0.0
        ),
        "completed_sample_elapsed_sec_p95": (
            float(np.quantile(sample_elapsed_sec, 0.95))
            if sample_elapsed_sec
            else 0.0
        ),
        "supervisor": execution_supervisor,
        "recovery_history": recovery_history,
    }
    _write_fsync(root / "build_report.json", canonical_json_bytes(build_report))
    if failures:
        raise RuntimeError(
            f"PT_V2_BUILD_FAILED n_failed={len(failures)} report={root / 'build_report.json'}"
        )
    pending = root / ".root_manifest.pending.json"
    _write_fsync(pending, canonical_json_bytes(summary))
    os.replace(pending, root / "root_manifest.json")
    return build_report
