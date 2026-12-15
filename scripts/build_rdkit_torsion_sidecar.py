#!/usr/bin/env python3
"""Build RDKit torsion sidecar plus the unique Static min-energy ligand seed.

For each ``<cache_root>/<complex_id>/`` this stage writes two sibling PT files
from ONE in-memory RDKit conformer generation:

- ``rdkit_torsion_sidecar.pt``: historical v0.2 Dynamic torsion pool contract.
- ``ligand_rdkit_min_energy_sidecar.pt``: Static-only canonical XYZ contract.

The canonical sidecar is ligand-only.  Input SDF coordinates are removed before
ETKDG embedding, crystal/holo geometry is never used for conformer selection,
and only finite energies on one force-field scale are eligible for the minimum.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from multiflowdock.io import read_ligand_sdf
from multiflowdock.geometry.torsion_geometry import (
    RDKIT_SIGNED_DIHEDRAL_CONVENTION,
    RDKIT_TORSION_SIDECAR_V02,
    signed_dihedral_from_points_numpy,
)
from multiflowdock.chemistry.rdkit_conformer import (
    CANONICAL_PROTOCOL_VERSION,
    CANONICAL_SEED_SCHEMA_VERSION,
    RDKitConformerProtocol,
    atom_order_fingerprint,
    coords_from_conf,
    generate_rdkit_pool,
    rdkit_version,
    select_finite_energy_minimum,
)
from multiflowdock.chemistry.rdkit_seed_contract import (
    CANONICAL_THETA_CONSISTENCY_TOL_RAD,
    canonical_conf_uid as _contract_canonical_conf_uid,
    graph_ligand_atomic_numbers,
    graph_ligand_bond_topology,
    validate_rdkit_seed_pair,
)
from multiflowdock.chemistry.ligand import (
    build_torsion_groups,
    rotatable_bonds as derive_rotatable_bonds,
    torsion_dihedral_quads as derive_torsion_dihedral_quads,
)

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolTransforms
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
except Exception:  # pragma: no cover
    Chem = None
    AllChem = None
    rdMolTransforms = None


RDKIT_TORSION_VERSION = RDKIT_TORSION_SIDECAR_V02
DEFAULT_CANONICAL_OUT_NAME = "ligand_rdkit_min_energy_sidecar.pt"


@dataclass
class BuildQC:
    ok: bool = False
    code: str = "UNKNOWN"
    message: str = ""
    rdkit_torsion_version: str = RDKIT_TORSION_VERSION
    sidecar_version: str = RDKIT_TORSION_VERSION
    crystal_theta_convention: str = RDKIT_SIGNED_DIHEDRAL_CONVENTION
    pool_theta_convention: str = RDKIT_SIGNED_DIHEDRAL_CONVENTION
    complex_id: str = ""
    n_atom_graph: int = 0
    n_atom_ligand: int = 0
    n_torsion: int = 0
    n_confs_request: int = 0
    n_confs_generated: int = 0
    n_confs_kept: int = 0
    n_valid_torsion_entries: int = 0
    valid_ratio: float = 0.0
    atom_order_rmsd: float = math.inf
    atom_order_identity_ok: bool = False
    ligand_source_key: str = ""
    rotatable_bonds_sha1: str = ""
    torsion_quads_sha1: str = ""
    used_fallback: bool = False
    fallback_reason: str = ""
    fallback_source: str = ""
    canonical_seed_valid: bool = False
    canonical_invalid_reason: str = ""
    canonical_conf_energy: float = math.nan
    canonical_conf_source: str = ""
    canonical_pool_index: int = -1
    canonical_rdkit_conf_id: int = -1
    canonical_conf_uid: str = ""
    generation_uid: str = ""
    pool_signature: str = ""


def _read_json(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_pt(path: Path) -> dict:
    if torch is None:
        raise RuntimeError("torch is required to load graph.pt")
    return torch.load(path, map_location="cpu", weights_only=False)


def _save_pt(obj: dict, path: Path) -> None:
    if torch is None:
        raise RuntimeError("torch is required to save .pt sidecar")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, path)


def _save_pt_tmp(obj: dict, path: Path) -> Path:
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}.{uuid.uuid4().hex}")
    _save_pt(obj, tmp)
    return tmp


def _publish_pt_pair(torsion_obj: dict, torsion_path: Path, canonical_obj: dict, canonical_path: Path) -> None:
    """Publish both siblings with validation and in-process rollback on failure."""
    _validate_cross_contract(torsion_obj, canonical_obj)
    t_tmp = _save_pt_tmp(torsion_obj, torsion_path)
    c_tmp = _save_pt_tmp(canonical_obj, canonical_path)
    t_backup = torsion_path.with_name(torsion_path.name + f".bak.{os.getpid()}.{uuid.uuid4().hex}")
    c_backup = canonical_path.with_name(canonical_path.name + f".bak.{os.getpid()}.{uuid.uuid4().hex}")
    t_had_old = torsion_path.exists()
    c_had_old = canonical_path.exists()
    try:
        # Validate serialized payloads, not only in-memory objects.
        _validate_cross_contract(_load_pt(t_tmp), _load_pt(c_tmp))
        if t_had_old:
            os.replace(torsion_path, t_backup)
        if c_had_old:
            os.replace(canonical_path, c_backup)
        os.replace(t_tmp, torsion_path)
        os.replace(c_tmp, canonical_path)
        _validate_cross_contract(_load_pt(torsion_path), _load_pt(canonical_path))
    except Exception:
        # Two independent files cannot be filesystem-atomic as one unit, so
        # restore the previous pair when publication fails in this process.
        if t_had_old and t_backup.exists():
            os.replace(t_backup, torsion_path)
        elif not t_had_old and torsion_path.exists():
            torsion_path.unlink()
        if c_had_old and c_backup.exists():
            os.replace(c_backup, canonical_path)
        elif not c_had_old and canonical_path.exists():
            canonical_path.unlink()
        raise
    finally:
        for p in (t_tmp, c_tmp, t_backup, c_backup):
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass


def _list_complex_dirs(cache_root: Path) -> List[Path]:
    dirs = [p for p in cache_root.iterdir() if p.is_dir() and (p / "graph.pt").exists() and (p / "meta.json").exists()]
    return sorted(dirs, key=lambda x: x.name)


def _as_numpy(x: Any, dtype=None) -> np.ndarray:
    if torch is not None and torch.is_tensor(x):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    return arr.astype(dtype, copy=False) if dtype is not None else arr


def _hash_array(arr: np.ndarray, algo: str = "sha256") -> str:
    a = np.ascontiguousarray(arr)
    h = hashlib.new(algo)
    h.update(str(a.shape).encode())
    h.update(str(a.dtype).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def _sha1_array(arr: np.ndarray) -> str:
    return _hash_array(arr, "sha1")


def _rmsd_same_order(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"RMSD shape mismatch: {a.shape} vs {b.shape}")
    if a.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=-1))))


def _graph_ligand_atomic_numbers(graph: dict) -> np.ndarray:
    return graph_ligand_atomic_numbers(graph)


def _validate_atom_order_identity(graph: dict, mol: "Chem.Mol") -> str:
    z_graph = _graph_ligand_atomic_numbers(graph)
    z_mol = np.asarray([int(a.GetAtomicNum()) for a in mol.GetAtoms()], dtype=np.int32)
    if z_graph.shape != z_mol.shape:
        raise ValueError(f"Ligand atom count mismatch graph={len(z_graph)} sdf={len(z_mol)}")
    bad = np.nonzero(z_graph != z_mol)[0]
    if len(bad):
        i = int(bad[0])
        raise ValueError(f"Ligand atom order mismatch at atom {i}: graph_Z={z_graph[i]} sdf_Z={z_mol[i]}")
    return atom_order_fingerprint(mol)


def _validate_ligand_topology_identity(
    graph: dict,
    mol: "Chem.Mol",
    graph_rotatable_bonds: np.ndarray,
    graph_torsion_quads: np.ndarray,
) -> np.ndarray:
    graph_bonds = graph_ligand_bond_topology(graph)
    rdkit_bonds: list[tuple[int, int, int]] = []
    type_to_index = {
        Chem.rdchem.BondType.SINGLE: 0,
        Chem.rdchem.BondType.DOUBLE: 1,
        Chem.rdchem.BondType.TRIPLE: 2,
        Chem.rdchem.BondType.AROMATIC: 3,
    }
    for bond in mol.GetBonds():
        bond_type = bond.GetBondType()
        if bond_type not in type_to_index:
            raise ValueError(f"Unsupported ligand bond type in identity SDF: {bond_type}")
        i = int(bond.GetBeginAtomIdx())
        j = int(bond.GetEndAtomIdx())
        rdkit_bonds.append((min(i, j), max(i, j), type_to_index[bond_type]))
    rdkit_bond_array = (
        np.asarray(sorted(rdkit_bonds), dtype=np.int64)
        if rdkit_bonds
        else np.zeros((0, 3), dtype=np.int64)
    )
    if not np.array_equal(graph_bonds, rdkit_bond_array):
        raise ValueError("Ligand bond connectivity/type mismatch between graph.pt and identity SDF")

    derived_groups = build_torsion_groups(mol, derive_rotatable_bonds(mol))
    derived_rotatable = np.asarray(
        [group.bond for group in derived_groups], dtype=np.int64
    ).reshape(-1, 2)
    derived_quads = derive_torsion_dihedral_quads(mol, derived_groups).reshape(-1, 4)
    if not np.array_equal(derived_rotatable, graph_rotatable_bonds):
        raise ValueError("Ligand rotatable-bond orientation/order mismatch between graph.pt and identity SDF")
    if not np.array_equal(derived_quads, graph_torsion_quads):
        raise ValueError("Ligand torsion-quad mismatch between graph.pt and identity SDF")
    return graph_bonds


def _resolve_ligand_sdf(meta: dict[str, Any]) -> tuple[str, str]:
    """Choose an existing ligand-identity SDF without using its coordinates.

    Migrated v0.2 cache roots may point ``input_ligand_sdf`` at a deleted
    intermediate cache while retaining the original dataset SDF.  Both paths
    preserve the graph atom order; all input conformers are removed before
    ETKDG, so the source frame cannot condition the clean seed.
    """
    candidates = (
        "input_ligand_sdf",
        "input_ligand_sdf_original_holo_frame",
    )
    attempted: list[str] = []
    for key in candidates:
        value = str(meta.get(key, "") or "").strip()
        if not value:
            continue
        attempted.append(f"{key}={value}")
        if Path(value).is_file():
            return value, key
    raise FileNotFoundError(
        "No existing ligand-identity SDF is available; attempted "
        + (", ".join(attempted) if attempted else "<no paths in meta.json>")
    )


def _dihedral_from_coords(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> Tuple[float, bool]:
    try:
        points = np.stack([p0, p1, p2, p3], axis=0)[None, ...]
        angle, valid = signed_dihedral_from_points_numpy(points)
        return (float(angle[0]), bool(valid[0])) if bool(valid[0]) else (0.0, False)
    except Exception:
        return 0.0, False


def _compute_theta_from_coords(coords: np.ndarray, quads: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    quads = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    coords = np.asarray(coords, dtype=np.float32).reshape(-1, 3)
    theta = np.zeros((len(quads),), dtype=np.float32)
    valid = np.zeros((len(quads),), dtype=np.uint8)
    n = len(coords)
    for t, q in enumerate(quads):
        i, a, b, j = [int(x) for x in q]
        if min(i, a, b, j) < 0 or max(i, a, b, j) >= n:
            continue
        ang, ok = _dihedral_from_coords(coords[i], coords[a], coords[b], coords[j])
        if ok:
            theta[t] = ang
            valid[t] = 1
    return theta, valid


def _get_dihedral_rad(mol: "Chem.Mol", quad: Sequence[int], conf_id: int) -> Tuple[float, bool]:
    i, a, b, j = [int(x) for x in quad]
    if min(i, a, b, j) < 0:
        return 0.0, False
    try:
        deg = float(rdMolTransforms.GetDihedralDeg(mol.GetConformer(int(conf_id)), i, a, b, j))
        return (float(np.deg2rad(deg)), True) if np.isfinite(deg) else (0.0, False)
    except Exception:
        return 0.0, False


def _compute_theta_matrix(mol: "Chem.Mol", conf_ids: Sequence[int], quads: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    quads = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    theta = np.zeros((len(conf_ids), len(quads)), dtype=np.float32)
    valid = np.zeros((len(conf_ids), len(quads)), dtype=np.uint8)
    for k, cid in enumerate(conf_ids):
        for t, q in enumerate(quads):
            theta[k, t], ok = _get_dihedral_rad(mol, q, int(cid))
            valid[k, t] = 1 if ok else 0
    return theta, valid


def _make_weights(energies: Sequence[Optional[float]], temperature: float) -> np.ndarray:
    vals = np.asarray([np.nan if e is None else float(e) for e in energies], dtype=np.float64)
    finite = np.isfinite(vals)
    if not np.any(finite):
        out = np.ones((len(vals),), dtype=np.float32)
        return out / max(1, out.size)
    e0 = float(np.min(vals[finite]))
    w = np.zeros_like(vals, dtype=np.float64)
    w[finite] = np.exp(np.clip(-(vals[finite] - e0) / max(float(temperature), 1e-6), -60.0, 60.0))
    s = float(np.sum(w))
    if s <= 0:
        out = np.ones((len(vals),), dtype=np.float32)
        return out / max(1, out.size)
    return (w / s).astype(np.float32)


def _convention_metadata() -> Dict[str, str]:
    return {
        "sidecar_version": RDKIT_TORSION_VERSION,
        "crystal_theta_convention": RDKIT_SIGNED_DIHEDRAL_CONVENTION,
        "pool_theta_convention": RDKIT_SIGNED_DIHEDRAL_CONVENTION,
    }


def _protocol_dict(*, n_confs: int, keep_top_k: int, prune_rms_thresh: float, ff_mode: str, max_ff_iters: int, seed: int) -> dict[str, Any]:
    p = RDKitConformerProtocol(
        n_confs=n_confs,
        keep_top_k=keep_top_k,
        prune_rms_thresh=prune_rms_thresh,
        ff_mode=ff_mode,
        max_ff_iters=max_ff_iters,
        random_seed=seed,
    ).normalized()
    out = p.as_dict()
    out["protocol_signature"] = p.signature()
    out["rdkit_version"] = rdkit_version()
    return out


def _pool_signature(
    *, protocol: dict[str, Any], atom_fp: str, keep_ids: Sequence[int], energies: Sequence[Optional[float]], methods: Sequence[str], theta_pool: np.ndarray, theta_valid: np.ndarray, rot_bonds: np.ndarray, quads: np.ndarray
) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode())
    h.update(str(atom_fp).encode())
    h.update(np.asarray(keep_ids, dtype=np.int64).tobytes())
    h.update(np.asarray([np.nan if e is None else float(e) for e in energies], dtype=np.float64).tobytes())
    h.update(json.dumps(list(methods), separators=(",", ":")).encode())
    for arr in (theta_pool, theta_valid, rot_bonds, quads):
        a = np.ascontiguousarray(arr)
        h.update(str(a.shape).encode()); h.update(str(a.dtype).encode()); h.update(a.tobytes())
    return h.hexdigest()


def _canonical_uid(*, protocol_signature: str, atom_fp: str, xyz: np.ndarray, theta: np.ndarray, theta_valid: np.ndarray, energy: float, method: str) -> str:
    return _contract_canonical_conf_uid(
        protocol_signature=protocol_signature,
        atom_fingerprint=atom_fp,
        xyz=xyz,
        theta=theta,
        theta_valid=theta_valid,
        energy=energy,
        method=method,
    )


def _wrapped_max_error(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> float:
    if a.size == 0:
        return 0.0
    m = np.asarray(valid, dtype=bool)
    if not np.any(m):
        return 0.0
    d = (np.asarray(a)[m] - np.asarray(b)[m] + np.pi) % (2.0 * np.pi) - np.pi
    return float(np.max(np.abs(d)))


def _validate_cross_contract(torsion: dict, canonical: dict) -> None:
    validate_rdkit_seed_pair(torsion, canonical, require_valid=False)


def _invalid_canonical_sidecar(*, complex_id: str, generation_uid: str, pool_signature: str, protocol: dict[str, Any], atom_count: int, atom_fp: str, reason: str, canonical_name: str) -> dict:
    return {
        "schema_version": CANONICAL_SEED_SCHEMA_VERSION,
        "complex_id": str(complex_id),
        "canonical_seed_valid": False,
        "canonical_invalid_reason": str(reason),
        "lig_atom_pos_seed": np.zeros((0, 3), dtype=np.float32),
        "canonical_theta_rad": np.zeros((0,), dtype=np.float32),
        "canonical_theta_valid": np.zeros((0,), dtype=np.uint8),
        "canonical_conf_energy": float("nan"),
        "canonical_conf_source": "",
        "canonical_pool_index": -1,
        "canonical_rdkit_conf_id": -1,
        "canonical_conf_uid": "INVALID",
        "generation_uid": str(generation_uid),
        "source_pool_signature": str(pool_signature),
        "atom_count": int(atom_count),
        "atom_order_sha256": str(atom_fp),
        "position_sha256": "",
        "torsion_sha256": "",
        "protocol": dict(protocol),
        "used_crystal_for_selection": False,
        "used_crystal_fallback": False,
        "sidecar_name": str(canonical_name),
    }


def _make_fallback_torsion_sidecar(
    *, complex_id: str, rot_bonds: np.ndarray, quads: np.ndarray, theta_crystal: np.ndarray, theta_crystal_valid: np.ndarray, qc: BuildQC, source: str, reason: str, generation_uid: str, pool_signature: str, canonical_name: str
) -> dict:
    theta_pool = theta_crystal.astype(np.float32, copy=False)[None, :]
    theta_valid = theta_crystal_valid.astype(np.uint8, copy=False)[None, :]
    qc.n_confs_generated = max(int(qc.n_confs_generated), 1)
    qc.n_confs_kept = 1
    qc.n_valid_torsion_entries = int(theta_valid.sum())
    qc.valid_ratio = float(theta_valid.mean()) if theta_valid.size else 1.0
    qc.used_fallback = True
    qc.fallback_source = str(source)
    qc.fallback_reason = str(reason)
    return {
        "rdkit_torsion_version": RDKIT_TORSION_VERSION,
        **_convention_metadata(),
        "complex_id": str(complex_id),
        "rotatable_bonds": rot_bonds.astype(np.int64),
        "torsion_dihedral_quads": quads.astype(np.int64),
        "theta_crystal_rad": theta_crystal.astype(np.float32),
        "theta_crystal_valid": theta_crystal_valid.astype(np.uint8),
        "theta_rdkit_pool_rad": theta_pool,
        "theta_valid_mask": theta_valid,
        "conf_energy": np.asarray([0.0], dtype=np.float32),
        "conf_weight": np.asarray([1.0], dtype=np.float32),
        "conf_source": [str(source)],
        "n_confs_generated": int(qc.n_confs_generated),
        "n_confs_kept": 1,
        "torsion_count": int(qc.n_torsion),
        "rotatable_bonds_sha1": qc.rotatable_bonds_sha1,
        "torsion_quads_sha1": qc.torsion_quads_sha1,
        "used_fallback": True,
        "fallback_reason": str(reason),
        "fallback_source": str(source),
        "generation_uid": str(generation_uid),
        "pool_signature": str(pool_signature),
        "canonical_conf_uid": "INVALID",
        "canonical_pool_index": -1,
        "canonical_seed_sidecar_name": str(canonical_name),
    }


# Backward-compatible function name imported by upper-bound/trace audit tools.
def _generate_rdkit_pool(mol: "Chem.Mol", *, n_confs: int, keep_top_k: int, prune_rms_thresh: float, ff_mode: str, max_ff_iters: int, seed: int):
    return generate_rdkit_pool(
        mol,
        n_confs=n_confs,
        keep_top_k=keep_top_k,
        prune_rms_thresh=prune_rms_thresh,
        ff_mode=ff_mode,
        max_ff_iters=max_ff_iters,
        seed=seed,
    )


def build_one(
    complex_dir: Path,
    *,
    out_name: str,
    canonical_out_name: str,
    overwrite: bool,
    n_confs: int,
    keep_top_k: int,
    prune_rms_thresh: float,
    ff_mode: str,
    max_ff_iters: int,
    seed: int,
    atom_order_rmsd_tol: float,
    energy_temperature: float,
) -> dict:
    out_pt = complex_dir / out_name
    out_meta = complex_dir / f"{Path(out_name).stem}_meta.json"
    out_qc = complex_dir / f"{Path(out_name).stem}_qc.json"
    canonical_pt = complex_dir / canonical_out_name
    canonical_meta = complex_dir / f"{Path(canonical_out_name).stem}_meta.json"
    canonical_qc = complex_dir / f"{Path(canonical_out_name).stem}_qc.json"

    qc = BuildQC(complex_id=complex_dir.name, n_confs_request=int(n_confs))
    protocol = _protocol_dict(
        n_confs=n_confs,
        keep_top_k=keep_top_k,
        prune_rms_thresh=prune_rms_thresh,
        ff_mode=ff_mode,
        max_ff_iters=max_ff_iters,
        seed=seed,
    )
    if out_pt.exists() and out_qc.exists() and canonical_pt.exists() and canonical_qc.exists() and not overwrite:
        try:
            old_torsion = _load_pt(out_pt)
            old_canonical = _load_pt(canonical_pt)
            old_graph = _load_pt(complex_dir / "graph.pt")
            old_atomic_numbers = graph_ligand_atomic_numbers(old_graph)
            old_bond_topology = graph_ligand_bond_topology(old_graph)
            validate_rdkit_seed_pair(
                old_torsion,
                old_canonical,
                require_valid=False,
                expected_atom_count=len(old_atomic_numbers),
                expected_complex_id=complex_dir.name,
                expected_atomic_numbers=old_atomic_numbers,
                expected_bond_topology=old_bond_topology,
                expected_rotatable_bonds=old_graph.get("rotatable_bonds"),
                expected_torsion_quads=old_graph.get("torsion_dihedral_quads"),
            )
            old_protocol = old_canonical.get("protocol", {})
            if not isinstance(old_protocol, dict):
                raise ValueError("existing canonical seed has no protocol metadata")
            if str(old_protocol.get("protocol_signature", "")) != str(protocol["protocol_signature"]):
                raise ValueError("existing canonical seed uses a different generation protocol")
            if str(old_protocol.get("rdkit_version", "")) != str(protocol["rdkit_version"]):
                raise ValueError("existing canonical seed was generated by a different RDKit version")
            if str(old_canonical.get("source_torsion_sidecar_name", "")) != str(out_name):
                raise ValueError("existing canonical seed points to a different companion pool")
            old_qc = _read_json(out_qc)
            old_cqc = _read_json(canonical_qc)
            if not bool(old_qc.get("ok", False)) or not bool(old_cqc.get("ok", False)):
                raise ValueError("existing target pair has non-OK QC")
            qc.code = "SKIP"
            qc.message = f"exists and contract-valid: {out_pt.name} + {canonical_pt.name}"
            qc.ok = bool(old_qc.get("ok", True))
            qc.canonical_seed_valid = bool(old_cqc.get("canonical_seed_valid", False))
            return asdict(qc)
        except Exception as existing_error:
            raise FileExistsError(
                "Existing RDKit/canonical target files are incomplete, incompatible, "
                "or were generated with a different protocol. Refusing to replace "
                f"{out_pt.name!r}/{canonical_pt.name!r} without explicit --overwrite."
            ) from existing_error
    if (out_pt.exists() or canonical_pt.exists()) and not overwrite:
        raise FileExistsError(
            "Only part of the requested RDKit/canonical PT pair exists. Refusing "
            f"to replace {out_pt.name!r}/{canonical_pt.name!r} without explicit --overwrite."
        )

    graph: dict = {}
    meta: dict = {}
    ligand_path = ""
    ligand_source_key = ""
    rot_bonds = np.zeros((0, 2), dtype=np.int64)
    quads = np.zeros((0, 4), dtype=np.int64)
    crystal_pos = np.zeros((0, 3), dtype=np.float32)
    theta_crystal = np.zeros((0,), dtype=np.float32)
    theta_crystal_valid = np.zeros((0,), dtype=np.uint8)
    generation_uid = uuid.uuid4().hex
    atom_fp = ""
    pool_sig = hashlib.sha256((generation_uid + protocol["protocol_signature"]).encode()).hexdigest()

    try:
        if Chem is None or AllChem is None or rdMolTransforms is None:
            raise RuntimeError("RDKit is required for RDKit sidecar generation")
        graph = _load_pt(complex_dir / "graph.pt")
        meta = _read_json(complex_dir / "meta.json")
        complex_id = str(meta.get("complex_id", complex_dir.name))
        if complex_id != complex_dir.name:
            raise ValueError(
                f"meta complex_id={complex_id!r} does not match cache directory={complex_dir.name!r}"
            )
        rot_bonds = _as_numpy(graph.get("rotatable_bonds", np.zeros((0, 2))), dtype=np.int64).reshape(-1, 2)
        quads = _as_numpy(graph.get("torsion_dihedral_quads", np.zeros((0, 4))), dtype=np.int64).reshape(-1, 4)
        crystal_pos = _as_numpy(graph.get("lig_atom_pos_crystal"), dtype=np.float32)
        if crystal_pos.ndim != 2 or crystal_pos.shape[1] != 3:
            raise ValueError("graph.lig_atom_pos_crystal missing or malformed")
        qc.n_atom_graph = int(crystal_pos.shape[0])
        qc.n_torsion = int(quads.shape[0])
        qc.rotatable_bonds_sha1 = _sha1_array(rot_bonds)
        qc.torsion_quads_sha1 = _sha1_array(quads)
        theta_crystal, theta_crystal_valid = _compute_theta_from_coords(crystal_pos, quads)

        ligand_path, ligand_source_key = _resolve_ligand_sdf(meta)
        qc.ligand_source_key = ligand_source_key
        ligand_mol = read_ligand_sdf(ligand_path)
        qc.n_atom_ligand = int(ligand_mol.GetNumAtoms())
        atom_fp = _validate_atom_order_identity(graph, ligand_mol)
        graph_bond_topology = _validate_ligand_topology_identity(
            graph,
            ligand_mol,
            rot_bonds,
            quads,
        )
        qc.atom_order_identity_ok = True
        # Crystal RMSD remains audit-only; it does NOT gate or select the canonical seed.
        try:
            input_xyz = coords_from_conf(ligand_mol, int(ligand_mol.GetConformer().GetId()))
            qc.atom_order_rmsd = _rmsd_same_order(input_xyz, crystal_pos)
        except Exception:
            qc.atom_order_rmsd = math.inf

        pool_mol, keep_ids, energies, methods = _generate_rdkit_pool(
            ligand_mol,
            n_confs=n_confs,
            keep_top_k=keep_top_k,
            prune_rms_thresh=prune_rms_thresh,
            ff_mode=ff_mode,
            max_ff_iters=max_ff_iters,
            seed=seed,
        )
        qc.n_confs_generated = int(pool_mol.GetNumConformers())
        qc.n_confs_kept = int(len(keep_ids))
        if not keep_ids:
            raise RuntimeError("RDKit pool generation produced zero kept conformers")

        theta_pool_all, theta_valid_all = _compute_theta_matrix(pool_mol, keep_ids, quads)
        pool_sig = _pool_signature(
            protocol=protocol, atom_fp=atom_fp, keep_ids=keep_ids, energies=energies, methods=methods,
            theta_pool=theta_pool_all, theta_valid=theta_valid_all, rot_bonds=rot_bonds, quads=quads,
        )

        canonical_error = ""
        canonical_obj: dict
        try:
            k_min, conf_id_min, energy_min, method_min = select_finite_energy_minimum(keep_ids, energies, methods)
            xyz_min = coords_from_conf(pool_mol, conf_id_min)
            theta_min, theta_min_valid = _compute_theta_from_coords(xyz_min, quads)
            if int(qc.n_torsion) > 0:
                if not np.array_equal(theta_min_valid, theta_valid_all[k_min]):
                    raise RuntimeError("canonical XYZ torsion-valid mask differs from selected pool row")
                if (
                    _wrapped_max_error(theta_min, theta_pool_all[k_min], theta_min_valid)
                    > CANONICAL_THETA_CONSISTENCY_TOL_RAD
                ):
                    raise RuntimeError("canonical XYZ torsions differ from selected pool row")
            uid = _canonical_uid(
                protocol_signature=protocol["protocol_signature"], atom_fp=atom_fp, xyz=xyz_min,
                theta=theta_min, theta_valid=theta_min_valid, energy=energy_min, method=method_min,
            )
            qc.canonical_seed_valid = True
            qc.canonical_conf_energy = float(energy_min)
            qc.canonical_conf_source = str(method_min)
            qc.canonical_pool_index = int(k_min) if int(qc.n_torsion) > 0 else -1
            qc.canonical_rdkit_conf_id = int(conf_id_min)
            qc.canonical_conf_uid = uid
            qc.generation_uid = generation_uid
            qc.pool_signature = pool_sig
            canonical_obj = {
                "schema_version": CANONICAL_SEED_SCHEMA_VERSION,
                "complex_id": complex_id,
                "canonical_seed_valid": True,
                "canonical_invalid_reason": "",
                "lig_atom_pos_seed": xyz_min.astype(np.float32),
                "canonical_theta_rad": theta_min.astype(np.float32),
                "canonical_theta_valid": theta_min_valid.astype(np.uint8),
                "canonical_conf_energy": float(energy_min),
                "canonical_conf_source": str(method_min),
                "canonical_pool_index": int(k_min) if int(qc.n_torsion) > 0 else -1,
                "canonical_rdkit_conf_id": int(conf_id_min),
                "canonical_conf_uid": uid,
                "generation_uid": generation_uid,
                "source_pool_signature": pool_sig,
                "atom_count": int(xyz_min.shape[0]),
                "atom_order_sha256": atom_fp,
                "atom_atomic_numbers_sha256": _hash_array(
                    _graph_ligand_atomic_numbers(graph).astype(np.int32)
                ),
                "graph_ligand_bond_topology_sha256": _hash_array(
                    graph_bond_topology.astype(np.int64)
                ),
                "position_sha256": _hash_array(xyz_min.astype(np.float32)),
                "torsion_sha256": _hash_array(theta_min.astype(np.float32)),
                "protocol": protocol,
                "source_torsion_sidecar_name": str(out_name),
                "ligand_identity_source_key": str(ligand_source_key),
                "input_coordinates_removed_before_embedding": True,
                "used_crystal_for_selection": False,
                "used_crystal_fallback": False,
            }
        except Exception as ce:
            canonical_error = f"{type(ce).__name__}:{ce}"
            qc.canonical_seed_valid = False
            qc.canonical_invalid_reason = canonical_error
            qc.generation_uid = generation_uid
            qc.pool_signature = pool_sig
            canonical_obj = _invalid_canonical_sidecar(
                complex_id=complex_id, generation_uid=generation_uid, pool_signature=pool_sig,
                protocol=protocol, atom_count=qc.n_atom_graph, atom_fp=atom_fp,
                reason=canonical_error, canonical_name=canonical_out_name,
            )
            canonical_obj["source_torsion_sidecar_name"] = str(out_name)
            canonical_obj["ligand_identity_source_key"] = str(ligand_source_key)
            canonical_obj["input_coordinates_removed_before_embedding"] = True

        # Preserve v0.2 T=0 semantics: no Dynamic pool row despite a valid Static XYZ.
        if int(qc.n_torsion) == 0:
            theta_pool = np.zeros((0, 0), dtype=np.float32)
            theta_valid = np.zeros((0, 0), dtype=np.uint8)
            conf_energy = np.zeros((0,), dtype=np.float32)
            conf_weight = np.zeros((0,), dtype=np.float32)
            conf_source: List[str] = []
            n_kept_dynamic = 0
            canonical_pool_ref = -1
        else:
            theta_pool = theta_pool_all.astype(np.float32)
            theta_valid = theta_valid_all.astype(np.uint8)
            conf_energy = np.asarray([np.nan if e is None else float(e) for e in energies], dtype=np.float32)
            conf_weight = _make_weights(energies, temperature=energy_temperature)
            conf_source = list(methods)
            n_kept_dynamic = len(keep_ids)
            canonical_pool_ref = int(canonical_obj.get("canonical_pool_index", -1)) if qc.canonical_seed_valid else -1

        qc.n_valid_torsion_entries = int(theta_valid.sum())
        qc.valid_ratio = float(theta_valid.mean()) if theta_valid.size else 1.0
        torsion_obj = {
            "rdkit_torsion_version": RDKIT_TORSION_VERSION,
            **_convention_metadata(),
            "complex_id": complex_id,
            "rotatable_bonds": rot_bonds.astype(np.int64),
            "torsion_dihedral_quads": quads.astype(np.int64),
            "theta_crystal_rad": theta_crystal.astype(np.float32),
            "theta_crystal_valid": theta_crystal_valid.astype(np.uint8),
            "theta_rdkit_pool_rad": theta_pool,
            "theta_valid_mask": theta_valid,
            "conf_energy": conf_energy,
            "conf_weight": conf_weight,
            "conf_source": conf_source,
            "n_confs_generated": int(qc.n_confs_generated),
            "n_confs_kept": int(n_kept_dynamic),
            "torsion_count": int(qc.n_torsion),
            "rotatable_bonds_sha1": qc.rotatable_bonds_sha1,
            "torsion_quads_sha1": qc.torsion_quads_sha1,
            "used_fallback": False,
            "fallback_reason": "",
            "fallback_source": "",
            # Cross-file identity metadata; does not alter v0.2 numerical semantics.
            "generation_uid": generation_uid,
            "pool_signature": pool_sig,
            "canonical_conf_uid": str(canonical_obj.get("canonical_conf_uid", "INVALID")),
            "canonical_pool_index": int(canonical_pool_ref),
            "canonical_seed_sidecar_name": str(canonical_out_name),
        }
        _publish_pt_pair(torsion_obj, out_pt, canonical_obj, canonical_pt)

        meta_out = {
            "rdkit_torsion_version": RDKIT_TORSION_VERSION,
            **_convention_metadata(),
            "complex_id": complex_id,
            "input_ligand_sdf": ligand_path,
            "ligand_identity_source_key": str(ligand_source_key),
            "input_coordinates_removed_before_embedding": True,
            "ff_mode": str(ff_mode),
            "n_confs_request": int(n_confs),
            "n_confs_generated": int(qc.n_confs_generated),
            "n_confs_kept": int(n_kept_dynamic),
            "prune_rms_thresh": float(prune_rms_thresh),
            "max_ff_iters": int(max_ff_iters),
            "keep_top_k": int(keep_top_k),
            "random_seed": int(seed),
            "energy_temperature": float(energy_temperature),
            "atom_order_rmsd_diagnostic_only": float(qc.atom_order_rmsd),
            "atom_order_identity_ok": bool(qc.atom_order_identity_ok),
            "generation_uid": generation_uid,
            "pool_signature": pool_sig,
            "canonical_seed_sidecar_name": canonical_out_name,
            "canonical_seed_valid": bool(qc.canonical_seed_valid),
            "canonical_invalid_reason": canonical_error,
            "protocol": protocol,
            "alignment": {
                "rotatable_bonds_sha1": qc.rotatable_bonds_sha1,
                "torsion_quads_sha1": qc.torsion_quads_sha1,
                "schema": "matches graph.rotatable_bonds / graph.torsion_dihedral_quads exactly",
            },
        }
        out_meta.write_text(json.dumps(meta_out, indent=2, ensure_ascii=False), encoding="utf-8")
        canonical_meta.write_text(json.dumps({
            "schema_version": CANONICAL_SEED_SCHEMA_VERSION,
            "complex_id": complex_id,
            "generation_uid": generation_uid,
            "source_pool_signature": pool_sig,
            "source_torsion_sidecar_name": str(out_name),
            "ligand_identity_source_key": str(ligand_source_key),
            "input_coordinates_removed_before_embedding": True,
            "canonical_conf_uid": canonical_obj.get("canonical_conf_uid", "INVALID"),
            "canonical_seed_valid": bool(canonical_obj.get("canonical_seed_valid", False)),
            "canonical_invalid_reason": str(canonical_obj.get("canonical_invalid_reason", "")),
            "protocol": protocol,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        qc.ok = True
        qc.code = "OK"
        qc.message = "RDKit torsion sidecar and canonical Static seed generated from one in-memory pool."
        out_qc.write_text(json.dumps(asdict(qc), indent=2, ensure_ascii=False), encoding="utf-8")
        canonical_qc.write_text(json.dumps({
            "ok": True,
            "complex_id": complex_id,
            "schema_version": CANONICAL_SEED_SCHEMA_VERSION,
            "canonical_seed_valid": bool(qc.canonical_seed_valid),
            "canonical_invalid_reason": str(qc.canonical_invalid_reason),
            "generation_uid": generation_uid,
            "pool_signature": pool_sig,
            "canonical_conf_uid": str(canonical_obj.get("canonical_conf_uid", "INVALID")),
            "source_torsion_sidecar_name": str(out_name),
            "ligand_identity_source_key": str(ligand_source_key),
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        return asdict(qc)

    except Exception as e:
        # Preserve historical torsion fallback where possible, but NEVER promote
        # crystal theta/XYZ to a valid Static canonical seed.
        complex_id = str(meta.get("complex_id", complex_dir.name) if isinstance(meta, dict) else complex_dir.name)
        reason = f"top_level_exception:{type(e).__name__}:{e}"
        try:
            if crystal_pos.size and quads.ndim == 2:
                if theta_crystal.size == 0:
                    theta_crystal, theta_crystal_valid = _compute_theta_from_coords(crystal_pos, quads)
                torsion_obj = _make_fallback_torsion_sidecar(
                    complex_id=complex_id, rot_bonds=rot_bonds, quads=quads,
                    theta_crystal=theta_crystal, theta_crystal_valid=theta_crystal_valid,
                    qc=qc, source="emergency_crystal_fallback", reason=reason,
                    generation_uid=generation_uid, pool_signature=pool_sig, canonical_name=canonical_out_name,
                )
                canonical_obj = _invalid_canonical_sidecar(
                    complex_id=complex_id, generation_uid=generation_uid, pool_signature=pool_sig,
                    protocol=protocol, atom_count=qc.n_atom_graph, atom_fp=atom_fp,
                    reason=reason, canonical_name=canonical_out_name,
                )
                canonical_obj["source_torsion_sidecar_name"] = str(out_name)
                canonical_obj["ligand_identity_source_key"] = str(ligand_source_key)
                canonical_obj["input_coordinates_removed_before_embedding"] = True
                _publish_pt_pair(torsion_obj, out_pt, canonical_obj, canonical_pt)
                qc.ok = True
                qc.code = "OK"
                qc.message = reason
                qc.canonical_seed_valid = False
                qc.canonical_invalid_reason = reason
                qc.generation_uid = generation_uid
                qc.pool_signature = pool_sig
                out_meta.write_text(json.dumps({
                    "rdkit_torsion_version": RDKIT_TORSION_VERSION, **_convention_metadata(),
                    "complex_id": complex_id, "input_ligand_sdf": ligand_path,
                    "ligand_identity_source_key": str(ligand_source_key),
                    "input_coordinates_removed_before_embedding": True,
                    "used_fallback": True, "fallback_reason": reason,
                    "fallback_source": "emergency_crystal_fallback",
                    "canonical_seed_valid": False, "canonical_invalid_reason": reason,
                    "generation_uid": generation_uid, "pool_signature": pool_sig,
                    "canonical_seed_sidecar_name": canonical_out_name, "protocol": protocol,
                }, indent=2, ensure_ascii=False), encoding="utf-8")
                canonical_meta.write_text(json.dumps({
                    "schema_version": CANONICAL_SEED_SCHEMA_VERSION, "complex_id": complex_id,
                    "canonical_seed_valid": False, "canonical_invalid_reason": reason,
                    "generation_uid": generation_uid, "source_pool_signature": pool_sig, "protocol": protocol,
                    "source_torsion_sidecar_name": str(out_name),
                    "ligand_identity_source_key": str(ligand_source_key),
                }, indent=2, ensure_ascii=False), encoding="utf-8")
                out_qc.write_text(json.dumps(asdict(qc), indent=2, ensure_ascii=False), encoding="utf-8")
                canonical_qc.write_text(json.dumps({
                    "ok": True, "complex_id": complex_id, "schema_version": CANONICAL_SEED_SCHEMA_VERSION,
                    "canonical_seed_valid": False, "canonical_invalid_reason": reason,
                    "generation_uid": generation_uid, "pool_signature": pool_sig,
                    "source_torsion_sidecar_name": str(out_name),
                    "ligand_identity_source_key": str(ligand_source_key),
                }, indent=2, ensure_ascii=False), encoding="utf-8")
                return asdict(qc)
        except Exception:
            pass
        qc.ok = False
        qc.code = "FAIL"
        qc.message = f"{type(e).__name__}: {e}"
        try:
            out_qc.write_text(json.dumps(asdict(qc), indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
        return asdict(qc)


def main() -> None:
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--graph_cache_root", required=True, help="Root of graph cache (<cid>/graph.pt)")
    ap.add_argument("--out_name", default="rdkit_torsion_sidecar.pt", help="RDKit torsion sidecar filename")
    ap.add_argument("--canonical_out_name", default=DEFAULT_CANONICAL_OUT_NAME, help="Static min-energy ligand seed sidecar filename")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--n_confs", type=int, default=32)
    ap.add_argument("--keep_top_k", type=int, default=8)
    ap.add_argument("--prune_rms_thresh", type=float, default=0.5)
    ap.add_argument(
        "--ff",
        dest="ff_mode",
        default="mmff",
        choices=["mmff", "uff", "mmff_or_uff", "none"],
        help="mmff_or_uff selects one force-field scale per molecule and never mixes scales within a pool",
    )
    ap.add_argument("--max_ff_iters", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--atom_order_rmsd_tol", type=float, default=0.5, help="Retained for CLI compatibility; RMSD is diagnostic-only in v1 canonical selection")
    ap.add_argument("--energy_temperature", type=float, default=1.0)
    ap.add_argument("--id_list", default=None)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--fail_fast", action="store_true")
    ap.add_argument(
        "--require_canonical_valid",
        action="store_true",
        help="Exit nonzero when any Static canonical seed is invalid; use for formal clean-seed builds.",
    )
    args = ap.parse_args()

    root = Path(args.graph_cache_root)
    if not root.exists():
        raise SystemExit(f"Graph cache root not found: {root}")
    dirs = _list_complex_dirs(root)
    if args.id_list:
        wanted = {x.strip() for x in Path(args.id_list).read_text(encoding="utf-8").splitlines() if x.strip()}
        dirs = [d for d in dirs if d.name in wanted]

    ok = fail = skip = canonical_invalid = 0
    total = len(dirs)
    for i, d in enumerate(dirs, 1):
        qc = build_one(
            d,
            out_name=args.out_name,
            canonical_out_name=args.canonical_out_name,
            overwrite=args.overwrite,
            n_confs=args.n_confs,
            keep_top_k=args.keep_top_k,
            prune_rms_thresh=args.prune_rms_thresh,
            ff_mode=args.ff_mode,
            max_ff_iters=args.max_ff_iters,
            seed=args.seed,
            atom_order_rmsd_tol=args.atom_order_rmsd_tol,
            energy_temperature=args.energy_temperature,
        )
        code = str(qc.get("code", "UNKNOWN"))
        is_ok = bool(qc.get("ok", False))
        if not bool(qc.get("canonical_seed_valid", False)):
            canonical_invalid += 1
            if args.require_canonical_valid and args.fail_fast:
                print(
                    f"[CANONICAL_INVALID] {d.name}: {qc.get('canonical_invalid_reason', qc.get('message', ''))}",
                    flush=True,
                )
                raise SystemExit(3)
        if code == "SKIP":
            skip += 1
            if args.verbose:
                print(f"[SKIP] {d.name}: {qc.get('message','')}", flush=True)
        elif is_ok:
            ok += 1
            if args.verbose:
                print(f"[OK]   {d.name}: canonical_valid={int(bool(qc.get('canonical_seed_valid', False)))}", flush=True)
        else:
            fail += 1
            print(f"[FAIL] {d.name}: {code} {qc.get('message','')}", flush=True)
            if args.fail_fast:
                raise SystemExit(2)
        if args.log_every and i % int(args.log_every) == 0:
            print(f"[PROGRESS] {i}/{total} ok={ok} skip={skip} fail={fail} canonical_invalid={canonical_invalid}", flush=True)
    print(f"[DONE] total={total} ok={ok} skip={skip} fail={fail} canonical_invalid={canonical_invalid}", flush=True)
    if fail:
        raise SystemExit(2)
    if canonical_invalid and args.require_canonical_valid:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
