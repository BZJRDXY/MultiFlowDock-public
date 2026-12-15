from __future__ import annotations

"""Cross-file contract for the RDKit torsion pool and Static canonical seed."""

import hashlib
import math
from typing import Any

import numpy as np

from multiflowdock.geometry.torsion_geometry import (
    RDKIT_TORSION_SIDECAR_V02,
    signed_dihedral_from_points_numpy,
)

from .rdkit_conformer import CANONICAL_SEED_SCHEMA_VERSION


CANONICAL_THETA_CONSISTENCY_TOL_RAD = 5e-4


def as_numpy(value: Any, dtype=None) -> np.ndarray:
    try:
        import torch

        if torch.is_tensor(value):
            value = value.detach().cpu().numpy()
    except Exception:
        pass
    array = np.asarray(value)
    return array.astype(dtype, copy=False) if dtype is not None else array


def hash_array(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(value.shape).encode("utf-8"))
    digest.update(str(value.dtype).encode("utf-8"))
    digest.update(value.tobytes())
    return digest.hexdigest()


def graph_ligand_atomic_numbers(graph: dict[str, Any]) -> np.ndarray:
    """Recover the ordered ligand atomic numbers encoded in ``graph.pt``."""
    if graph.get("lig_atom_feat") is None:
        raise ValueError("graph.pt is missing lig_atom_feat")
    feat = as_numpy(graph.get("lig_atom_feat"), np.float32)
    if feat.ndim != 2 or int(feat.shape[1]) < 21:
        raise ValueError("graph.lig_atom_feat has unexpected shape")
    atomic_numbers = np.rint(np.clip(feat[:, 20], 0.0, 1.0) * 100.0).astype(np.int32)
    if np.any(atomic_numbers < 1):
        raise ValueError("graph ligand atomic-number encoding is invalid")
    return atomic_numbers


def graph_ligand_bond_topology(graph: dict[str, Any]) -> np.ndarray:
    """Return sorted undirected ``[atom_i, atom_j, bond_type_index]`` rows."""
    if graph.get("lig_bond_edge_index") is None:
        raise ValueError("graph.pt is missing lig_bond_edge_index")
    if graph.get("lig_bond_edge_attr") is None:
        raise ValueError("graph.pt is missing lig_bond_edge_attr")
    edge_index = as_numpy(graph.get("lig_bond_edge_index"), np.int64)
    edge_attr = as_numpy(graph.get("lig_bond_edge_attr"), np.float32)
    if edge_index.ndim != 2 or int(edge_index.shape[0]) != 2:
        raise ValueError("graph.lig_bond_edge_index has unexpected shape")
    if edge_attr.ndim != 2 or int(edge_attr.shape[0]) != int(edge_index.shape[1]) or int(edge_attr.shape[1]) < 4:
        raise ValueError("graph.lig_bond_edge_attr has unexpected shape")
    bonds: dict[tuple[int, int], int] = {}
    for column in range(int(edge_index.shape[1])):
        i = int(edge_index[0, column])
        j = int(edge_index[1, column])
        if i == j:
            raise ValueError("graph ligand topology contains a self bond")
        key = (min(i, j), max(i, j))
        type_bits = edge_attr[column, :4]
        active = np.flatnonzero(type_bits > 0.5)
        if len(active) != 1:
            raise ValueError("graph ligand bond type is not one-hot")
        bond_type = int(active[0])
        if key in bonds and bonds[key] != bond_type:
            raise ValueError("graph directed ligand edges disagree on bond type")
        bonds[key] = bond_type
    if not bonds:
        return np.zeros((0, 3), dtype=np.int64)
    return np.asarray(
        [(i, j, bonds[(i, j)]) for i, j in sorted(bonds)],
        dtype=np.int64,
    )


def canonical_conf_uid(
    *,
    protocol_signature: str,
    atom_fingerprint: str,
    xyz: np.ndarray,
    theta: np.ndarray,
    theta_valid: np.ndarray,
    energy: float,
    method: str,
) -> str:
    digest = hashlib.sha256()
    digest.update(CANONICAL_SEED_SCHEMA_VERSION.encode("utf-8"))
    digest.update(str(protocol_signature).encode("utf-8"))
    digest.update(str(atom_fingerprint).encode("utf-8"))
    digest.update(np.ascontiguousarray(xyz.astype(np.float32)).tobytes())
    digest.update(np.ascontiguousarray(theta.astype(np.float32)).tobytes())
    digest.update(np.ascontiguousarray(theta_valid.astype(np.uint8)).tobytes())
    digest.update(np.asarray([float(energy)], dtype=np.float64).tobytes())
    digest.update(str(method).encode("utf-8"))
    return digest.hexdigest()


def _theta_from_xyz(xyz: np.ndarray, quads: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    quads = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    theta = np.zeros((len(quads),), dtype=np.float32)
    valid = np.zeros((len(quads),), dtype=np.uint8)
    for index, quad in enumerate(quads):
        if quad.size != 4 or int(np.min(quad)) < 0 or int(np.max(quad)) >= len(xyz):
            continue
        points = xyz[quad][None, ...]
        angle, angle_valid = signed_dihedral_from_points_numpy(points)
        if bool(angle_valid[0]):
            theta[index] = float(angle[0])
            valid[index] = 1
    return theta, valid


def _wrapped_max_error(left: np.ndarray, right: np.ndarray, valid: np.ndarray) -> float:
    mask = np.asarray(valid, dtype=bool)
    if left.size == 0 or not np.any(mask):
        return 0.0
    delta = (np.asarray(left)[mask] - np.asarray(right)[mask] + np.pi) % (2.0 * np.pi) - np.pi
    return float(np.max(np.abs(delta)))


def validate_rdkit_seed_pair(
    torsion: dict[str, Any],
    canonical: dict[str, Any],
    *,
    require_valid: bool = False,
    expected_atom_count: int | None = None,
    expected_complex_id: str | None = None,
    expected_atomic_numbers: np.ndarray | None = None,
    expected_bond_topology: np.ndarray | None = None,
    expected_rotatable_bonds: np.ndarray | None = None,
    expected_torsion_quads: np.ndarray | None = None,
) -> dict[str, Any]:
    """Validate sibling identity plus the selected finite-energy pool minimum.

    Invalid canonical payloads are legitimate cache products only when
    ``require_valid`` is false. They may never be consumed by clean Static
    training.
    """
    if not isinstance(torsion, dict) or not isinstance(canonical, dict):
        raise TypeError("RDKit torsion/canonical sidecars must both be dictionaries")
    if str(torsion.get("rdkit_torsion_version", "")) != RDKIT_TORSION_SIDECAR_V02:
        raise ValueError("RDKit torsion sidecar is not v0.2")
    if str(canonical.get("schema_version", "")) != CANONICAL_SEED_SCHEMA_VERSION:
        raise ValueError("canonical seed sidecar schema mismatch")
    if str(torsion.get("complex_id", "")) != str(canonical.get("complex_id", "")):
        raise ValueError("cross-sidecar complex_id mismatch")
    if expected_complex_id is not None and str(canonical.get("complex_id", "")) != str(expected_complex_id):
        raise ValueError("sidecar complex_id does not match cache directory")

    identities = (
        ("generation_uid", "generation_uid"),
        ("pool_signature", "source_pool_signature"),
        ("canonical_conf_uid", "canonical_conf_uid"),
    )
    for torsion_key, canonical_key in identities:
        left = str(torsion.get(torsion_key, ""))
        right = str(canonical.get(canonical_key, ""))
        if not left or not right or left != right:
            raise ValueError(f"cross-sidecar {torsion_key} missing/mismatch")

    valid = bool(canonical.get("canonical_seed_valid", False))
    if not valid:
        if require_valid:
            reason = str(canonical.get("canonical_invalid_reason", "") or "unknown")
            raise ValueError(f"canonical seed is invalid: {reason}")
        if str(canonical.get("canonical_conf_uid", "")) != "INVALID":
            raise ValueError("invalid canonical seed must use canonical_conf_uid='INVALID'")
        return {"canonical_valid": False, "torsion_count": int(torsion.get("torsion_count", 0))}

    if not bool(canonical.get("input_coordinates_removed_before_embedding", False)):
        raise ValueError("canonical seed does not prove input conformers were removed before embedding")
    if bool(canonical.get("used_crystal_for_selection", False)) or bool(
        canonical.get("used_crystal_fallback", False)
    ):
        raise ValueError("canonical seed used crystal geometry for selection/fallback")

    xyz = as_numpy(canonical.get("lig_atom_pos_seed"), np.float32)
    if xyz.ndim != 2 or int(xyz.shape[1]) != 3 or not np.isfinite(xyz).all():
        raise ValueError("canonical XYZ is malformed or non-finite")
    atom_count = int(canonical.get("atom_count", -1))
    if atom_count != int(xyz.shape[0]):
        raise ValueError("canonical atom_count does not match XYZ")
    if expected_atom_count is not None and atom_count != int(expected_atom_count):
        raise ValueError("canonical atom_count does not match graph")
    if str(canonical.get("position_sha256", "")) != hash_array(xyz):
        raise ValueError("canonical position_sha256 mismatch")
    if expected_atomic_numbers is not None:
        atomic_numbers = np.asarray(expected_atomic_numbers, dtype=np.int32).reshape(-1)
        if len(atomic_numbers) != atom_count:
            raise ValueError("graph atomic-number count does not match canonical XYZ")
        stored_atomic_hash = str(canonical.get("atom_atomic_numbers_sha256", ""))
        if not stored_atomic_hash or stored_atomic_hash != hash_array(atomic_numbers):
            raise ValueError("canonical ordered atom identity does not match graph")
    if expected_bond_topology is not None:
        bond_topology = np.asarray(expected_bond_topology, dtype=np.int64).reshape(-1, 3)
        stored_bond_hash = str(canonical.get("graph_ligand_bond_topology_sha256", ""))
        if not stored_bond_hash or stored_bond_hash != hash_array(bond_topology):
            raise ValueError("canonical ligand bond topology does not match graph")

    energy = float(canonical.get("canonical_conf_energy", float("nan")))
    method = str(canonical.get("canonical_conf_source", ""))
    if not math.isfinite(energy) or not method or method == "none":
        raise ValueError("canonical seed lacks a finite comparable force-field energy")

    quads = as_numpy(torsion.get("torsion_dihedral_quads", np.zeros((0, 4))), np.int64).reshape(-1, 4)
    rotatable_bonds = as_numpy(torsion.get("rotatable_bonds", np.zeros((0, 2))), np.int64).reshape(-1, 2)
    if expected_rotatable_bonds is not None:
        expected_rotatable_bonds = np.asarray(expected_rotatable_bonds, dtype=np.int64).reshape(-1, 2)
        if not np.array_equal(rotatable_bonds, expected_rotatable_bonds):
            raise ValueError("torsion sidecar rotatable_bonds do not match graph")
    if expected_torsion_quads is not None:
        expected_torsion_quads = np.asarray(expected_torsion_quads, dtype=np.int64).reshape(-1, 4)
        if not np.array_equal(quads, expected_torsion_quads):
            raise ValueError("torsion sidecar dihedral quads do not match graph")
    theta = as_numpy(canonical.get("canonical_theta_rad", np.zeros((0,))), np.float32).reshape(-1)
    theta_valid = as_numpy(canonical.get("canonical_theta_valid", np.zeros((0,))), np.uint8).reshape(-1)
    if theta.shape != (len(quads),) or theta_valid.shape != (len(quads),):
        raise ValueError("canonical torsion schema does not match torsion sidecar")
    if str(canonical.get("torsion_sha256", "")) != hash_array(theta):
        raise ValueError("canonical torsion_sha256 mismatch")

    protocol = canonical.get("protocol", {})
    if not isinstance(protocol, dict):
        raise ValueError("canonical protocol metadata is missing")
    protocol_signature = str(protocol.get("protocol_signature", ""))
    atom_fingerprint = str(canonical.get("atom_order_sha256", ""))
    if not protocol_signature or not atom_fingerprint:
        raise ValueError("canonical protocol/atom identity metadata is incomplete")
    expected_uid = canonical_conf_uid(
        protocol_signature=protocol_signature,
        atom_fingerprint=atom_fingerprint,
        xyz=xyz,
        theta=theta,
        theta_valid=theta_valid,
        energy=energy,
        method=method,
    )
    if expected_uid != str(canonical.get("canonical_conf_uid", "")):
        raise ValueError("canonical_conf_uid is not reproducible from canonical payload")

    pool_index = int(canonical.get("canonical_pool_index", -1))
    if int(torsion.get("canonical_pool_index", -1)) != pool_index:
        raise ValueError("cross-sidecar canonical_pool_index mismatch")
    theta_pool = as_numpy(torsion.get("theta_rdkit_pool_rad", np.zeros((0, len(quads)))), np.float32)
    valid_pool = as_numpy(torsion.get("theta_valid_mask", np.zeros((0, len(quads)))), np.uint8)
    energies = as_numpy(torsion.get("conf_energy", np.zeros((0,))), np.float32).reshape(-1)
    sources = [str(value) for value in torsion.get("conf_source", [])]

    if len(quads) == 0:
        if pool_index != -1 or theta_pool.size or valid_pool.size or energies.size or sources:
            raise ValueError("T=0 requires empty Dynamic pool and canonical_pool_index=-1")
    else:
        if theta_pool.ndim != 2 or valid_pool.shape != theta_pool.shape:
            raise ValueError("Dynamic torsion pool shape mismatch")
        if not (0 <= pool_index < len(energies) == len(sources) == int(theta_pool.shape[0])):
            raise ValueError("canonical_pool_index is outside the Dynamic pool")
        selected_pool_energy = float(energies[pool_index])
        if not math.isclose(energy, selected_pool_energy, rel_tol=1e-6, abs_tol=1e-5):
            raise ValueError("canonical energy does not match selected Dynamic pool row")
        finite = np.isfinite(energies)
        if not bool(finite.any()):
            raise ValueError("canonical conformer pool has no finite energy")
        finite_min = float(np.min(energies[finite]))
        minimum_tol = max(
            1e-5,
            1e-6 * max(1.0, abs(selected_pool_energy), abs(finite_min)),
        )
        # Compare values on the pool's own float32 storage scale.  The
        # canonical scalar may retain higher precision than conf_energy, so
        # comparing it directly against the float32 minimum can reject the
        # correctly selected row through quantization alone.
        if selected_pool_energy > finite_min + minimum_tol:
            raise ValueError("canonical conformer is not a finite-energy pool minimum")
        if method != sources[pool_index]:
            raise ValueError("canonical force-field source does not match selected pool row")
        if theta.shape != theta_pool[pool_index].shape or not np.array_equal(theta_valid, valid_pool[pool_index]):
            raise ValueError("canonical theta/mask does not match selected pool row")
        if (
            _wrapped_max_error(theta, theta_pool[pool_index], theta_valid)
            > CANONICAL_THETA_CONSISTENCY_TOL_RAD
        ):
            raise ValueError("canonical theta values do not match selected pool row")

    theta_xyz, valid_xyz = _theta_from_xyz(xyz, quads)
    common_valid = (theta_valid.astype(bool) & valid_xyz.astype(bool)).astype(np.uint8)
    if (
        _wrapped_max_error(theta, theta_xyz, common_valid)
        > CANONICAL_THETA_CONSISTENCY_TOL_RAD
    ):
        raise ValueError("canonical XYZ does not reproduce canonical theta")
    return {"canonical_valid": True, "torsion_count": len(quads), "atom_count": atom_count}
