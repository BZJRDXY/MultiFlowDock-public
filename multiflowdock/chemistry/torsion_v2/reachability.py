"""Deterministic reachability measurements using only ligand SE(3)+V2 torsions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from typing import Any, Sequence

import numpy as np
from rdkit import Chem
from scipy.optimize import minimize

from multiflowdock.geometry.torsion_geometry import signed_dihedral_from_coords_numpy, wrap_to_pi
from multiflowdock.geometry.torsion_v2 import apply_torsion_v2_numpy

from .schema import TorsionTopology
from .validator import validate_conformer_geometry


@dataclass(frozen=True)
class SymmetryRmsdResult:
    rmsd: float
    match_count_evaluated: int
    truncated: bool
    max_matches: int
    elapsed_ms: float

    def payload(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReachabilityProtocol:
    version: str = "coflowdock_torsion_v2_reachability_protocol_v1"
    optimizer_method: str = "Powell"
    optimizer_n_starts: int = 5
    optimizer_maxiter: int = 300
    optimizer_seed: int = 20260803
    symmetry_max_matches: int = 256
    centroid_policy: str = "none"
    high_rmsd_threshold: float = 2.0

    def payload(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReachabilityResult:
    protocol: ReachabilityProtocol
    rigid_only_rmsd: float
    rigid_only_symmetry_rmsd: float
    target_theta_replay_rmsd: float
    target_theta_replay_symmetry_rmsd: float
    optimized_reachable_rmsd: float
    optimized_reachable_symmetry_rmsd: float
    target_delta_rad: tuple[float, ...]
    optimized_delta_rad: tuple[float, ...]
    optimized_xyz: tuple[tuple[float, float, float], ...]
    seed_geometry_valid_mask: tuple[bool, ...]
    target_geometry_valid_mask: tuple[bool, ...]
    forward_reverse_error: float
    torsion_order_error: float
    bond_length_max_abs_error: float
    bond_angle_max_abs_error_rad: float
    chirality_preserved: bool
    optimizer_converged: bool
    optimizer_nfev: int
    symmetry: dict[str, Any]
    failure_codes: tuple[str, ...]

    def payload(self) -> dict[str, Any]:
        data = asdict(self)
        data["protocol"] = self.protocol.payload()
        return data


def kabsch_align(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    x = np.asarray(mobile, dtype=np.float64).reshape(-1, 3)
    y = np.asarray(target, dtype=np.float64).reshape(-1, 3)
    if x.shape != y.shape or len(x) == 0:
        raise ValueError("mobile and target must have the same non-empty [N,3] shape")
    xc, yc = x.mean(0), y.mean(0)
    X, Y = x - xc, y - yc
    U, _, Vt = np.linalg.svd(X.T @ Y)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    aligned = X @ R + yc
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - y) ** 2, axis=1))))
    return aligned, rmsd


def bounded_symmetry_rmsd(
    mol: Chem.Mol,
    mobile: np.ndarray,
    target: np.ndarray,
    *,
    max_matches: int = 256,
) -> SymmetryRmsdResult:
    """Stereo-constrained and explicitly capped automorphism RMSD.

    Automorphisms are evaluated transiently and are never materialized into PT.
    """
    start = time.perf_counter()
    query = Chem.Mol(mol)
    matches = query.GetSubstructMatches(
        query,
        uniquify=False,
        useChirality=True,
        maxMatches=int(max_matches) + 1,
    )
    truncated = len(matches) > int(max_matches)
    matches = matches[: int(max_matches)]
    if not matches:
        matches = [tuple(range(query.GetNumAtoms()))]
    best = float("inf")
    target = np.asarray(target, dtype=np.float64)
    for match in matches:
        _, value = kabsch_align(mobile, target[np.asarray(match, dtype=np.int64)])
        best = min(best, value)
    return SymmetryRmsdResult(
        rmsd=float(best),
        match_count_evaluated=len(matches),
        truncated=bool(truncated),
        max_matches=int(max_matches),
        elapsed_ms=float((time.perf_counter() - start) * 1000.0),
    )


def _bond_lengths(mol: Chem.Mol, xyz: np.ndarray) -> np.ndarray:
    return np.asarray([
        np.linalg.norm(xyz[b.GetBeginAtomIdx()] - xyz[b.GetEndAtomIdx()]) for b in mol.GetBonds()
    ], dtype=np.float64)


def _bond_angles(mol: Chem.Mol, xyz: np.ndarray) -> np.ndarray:
    values: list[float] = []
    for center in mol.GetAtoms():
        nbrs = sorted(int(x.GetIdx()) for x in center.GetNeighbors())
        c = int(center.GetIdx())
        for ii in range(len(nbrs)):
            for jj in range(ii + 1, len(nbrs)):
                v1, v2 = xyz[nbrs[ii]] - xyz[c], xyz[nbrs[jj]] - xyz[c]
                den = float(np.linalg.norm(v1) * np.linalg.norm(v2))
                if den <= 1e-12:
                    values.append(float("nan"))
                else:
                    values.append(float(np.arccos(np.clip(np.dot(v1, v2) / den, -1.0, 1.0))))
    return np.asarray(values, dtype=np.float64)


def _chirality_signatures(mol: Chem.Mol, xyz: np.ndarray) -> dict[int, int]:
    signatures: dict[int, int] = {}
    for idx, _tag in Chem.FindMolChiralCenters(mol, includeUnassigned=False, useLegacyImplementation=False):
        atom = mol.GetAtomWithIdx(int(idx))
        nbrs = sorted(int(n.GetIdx()) for n in atom.GetNeighbors())
        if len(nbrs) < 3:
            continue
        vectors = [xyz[n] - xyz[int(idx)] for n in nbrs[:3]]
        volume = float(np.dot(vectors[0], np.cross(vectors[1], vectors[2])))
        signatures[int(idx)] = 0 if abs(volume) < 1e-10 else (1 if volume > 0 else -1)
    return signatures


def _apply_with_custom_order(coords: np.ndarray, topology: TorsionTopology, angles: np.ndarray, reverse_order: bool) -> np.ndarray:
    # Build an immutable topology copy with a deterministic alternative order.
    from dataclasses import replace
    ordered = list(reversed(range(len(topology.actions)))) if reverse_order else list(range(len(topology.actions)))
    rank = {idx: pos for pos, idx in enumerate(ordered)}
    actions = tuple(replace(a, apply_order=rank[i]) for i, a in enumerate(topology.actions))
    alt = replace(topology, actions=actions)
    out, _ = apply_torsion_v2_numpy(coords, alt, angles, centroid_policy="none", strict=True)
    return out


def measure_reachability(
    mol: Chem.Mol,
    topology: TorsionTopology,
    seed_xyz: np.ndarray,
    target_xyz: np.ndarray,
    *,
    protocol: ReachabilityProtocol | None = None,
) -> ReachabilityResult:
    protocol = protocol or ReachabilityProtocol()
    seed = np.asarray(seed_xyz, dtype=np.float64).reshape(-1, 3)
    target = np.asarray(target_xyz, dtype=np.float64).reshape(-1, 3)
    if seed.shape != target.shape or seed.shape[0] != mol.GetNumAtoms():
        raise ValueError("seed/target/molecule atom counts do not match")
    quads = np.asarray([a.quad for a in topology.actions], dtype=np.int64).reshape(-1, 4)
    theta_seed, valid_seed = signed_dihedral_from_coords_numpy(seed, quads) if len(quads) else (np.zeros(0), np.zeros(0, dtype=bool))
    theta_target, valid_target = signed_dihedral_from_coords_numpy(target, quads) if len(quads) else (np.zeros(0), np.zeros(0, dtype=bool))
    target_delta = np.asarray(wrap_to_pi(theta_target - theta_seed), dtype=np.float64)

    _, rigid = kabsch_align(seed, target)
    rigid_sym = bounded_symmetry_rmsd(mol, seed, target, max_matches=protocol.symmetry_max_matches)
    failures: list[str] = []
    if len(target_delta) and not bool(np.all(valid_seed)):
        failures.append("SEED_QUAD_GEOMETRY_INVALID")
    if len(target_delta) and not bool(np.all(valid_target)):
        failures.append("TARGET_QUAD_GEOMETRY_INVALID")

    replay = seed.copy()
    replay_rmsd = rigid
    replay_sym = rigid_sym
    reverse_error = 0.0
    order_error = 0.0
    if len(target_delta) and bool(np.all(valid_seed & valid_target & np.asarray(topology.action_valid_mask, dtype=bool))):
        replay, _ = apply_torsion_v2_numpy(seed, topology, target_delta, centroid_policy=protocol.centroid_policy, strict=True)
        _, replay_rmsd = kabsch_align(replay, target)
        replay_sym = bounded_symmetry_rmsd(mol, replay, target, max_matches=protocol.symmetry_max_matches)
        restored, _ = apply_torsion_v2_numpy(replay, topology, target_delta, centroid_policy=protocol.centroid_policy, strict=True, inverse=True)
        reverse_error = float(np.max(np.abs(restored - seed)))
        if len(target_delta) > 1:
            alternate = _apply_with_custom_order(seed, topology, target_delta, reverse_order=True)
            order_error = float(np.max(np.abs(alternate - replay)))
    elif len(target_delta):
        failures.append("TARGET_THETA_REPLAY_SKIPPED_INVALID_ACTION")

    T = len(topology.actions)
    best_angles = np.zeros(T, dtype=np.float64)
    best_rmsd = rigid
    converged = True
    nfev = 0
    optimized_xyz = seed.copy()
    if T and replay_rmsd <= 1e-8:
        # Deterministic exact target-dihedral replay is already a constructive
        # reachability witness; do not spend thousands of optimizer calls near
        # the non-smooth RMSD zero point.
        best_angles = target_delta.copy()
        best_rmsd = float(replay_rmsd)
        optimized_xyz = replay.copy()
        converged = True
    elif T:
        rng = np.random.default_rng(int(protocol.optimizer_seed))
        starts = [np.zeros(T, dtype=np.float64), target_delta.copy()]
        while len(starts) < int(protocol.optimizer_n_starts):
            starts.append(rng.uniform(-math.pi, math.pi, size=T))

        def objective(values: np.ndarray) -> float:
            nonlocal nfev
            nfev += 1
            try:
                moved, _ = apply_torsion_v2_numpy(seed, topology, values, centroid_policy=protocol.centroid_policy, strict=True)
                return kabsch_align(moved, target)[1]
            except Exception:
                return 1e6

        best_opt = None
        for start_values in starts[: int(protocol.optimizer_n_starts)]:
            result = minimize(
                objective,
                np.asarray(start_values, dtype=np.float64),
                method=protocol.optimizer_method,
                bounds=[(-math.pi, math.pi)] * T,
                options={"maxiter": int(protocol.optimizer_maxiter), "xtol": 1e-5, "ftol": 1e-7},
            )
            if best_opt is None or float(result.fun) < float(best_opt.fun):
                best_opt = result
        if best_opt is not None:
            best_angles = np.asarray(wrap_to_pi(best_opt.x), dtype=np.float64)
            best_rmsd = float(best_opt.fun)
            converged = bool(best_opt.success)
            optimized_xyz, _ = apply_torsion_v2_numpy(seed, topology, best_angles, centroid_policy=protocol.centroid_policy, strict=True)
        else:
            converged = False
            failures.append("OPTIMIZER_FAILURE")
    optimized_sym = bounded_symmetry_rmsd(mol, optimized_xyz, target, max_matches=protocol.symmetry_max_matches)
    # ``optimized_xyz`` is persisted as a coordinate target, so it must live
    # in the target/apo frame rather than the seed's arbitrary internal frame.
    # The optimizer objective is already rigid-alignment invariant; publish
    # the corresponding Kabsch-aligned witness explicitly.
    optimized_xyz_aligned, optimized_rmsd_check = kabsch_align(
        optimized_xyz, target
    )
    if abs(float(optimized_rmsd_check) - float(best_rmsd)) > 1e-6:
        failures.append("OPTIMIZED_REACHABILITY_RMSD_RECHECK_MISMATCH")

    bond_before, bond_after = _bond_lengths(mol, seed), _bond_lengths(mol, optimized_xyz)
    angle_before, angle_after = _bond_angles(mol, seed), _bond_angles(mol, optimized_xyz)
    bond_err = float(np.nanmax(np.abs(bond_after - bond_before))) if len(bond_before) else 0.0
    angle_err = float(np.nanmax(np.abs(angle_after - angle_before))) if len(angle_before) else 0.0
    chirality_ok = _chirality_signatures(mol, seed) == _chirality_signatures(mol, optimized_xyz)
    if best_rmsd > float(protocol.high_rmsd_threshold):
        failures.append("HIGH_REACHABLE_RMSD")
    if bond_err > 1e-6:
        failures.append("BOND_LENGTH_INVARIANCE_FAILURE")
    if angle_err > 1e-5:
        failures.append("BOND_ANGLE_INVARIANCE_FAILURE")
    if not chirality_ok:
        failures.append("CHIRALITY_CHANGED")

    return ReachabilityResult(
        protocol=protocol,
        rigid_only_rmsd=float(rigid),
        rigid_only_symmetry_rmsd=float(rigid_sym.rmsd),
        target_theta_replay_rmsd=float(replay_rmsd),
        target_theta_replay_symmetry_rmsd=float(replay_sym.rmsd),
        optimized_reachable_rmsd=float(best_rmsd),
        optimized_reachable_symmetry_rmsd=float(optimized_sym.rmsd),
        target_delta_rad=tuple(float(x) for x in target_delta),
        optimized_delta_rad=tuple(float(x) for x in best_angles),
        optimized_xyz=tuple(
            tuple(float(value) for value in row)
            for row in np.asarray(optimized_xyz_aligned, dtype=np.float64)
        ),
        seed_geometry_valid_mask=tuple(bool(x) for x in valid_seed),
        target_geometry_valid_mask=tuple(bool(x) for x in valid_target),
        forward_reverse_error=float(reverse_error),
        torsion_order_error=float(order_error),
        bond_length_max_abs_error=float(bond_err),
        bond_angle_max_abs_error_rad=float(angle_err),
        chirality_preserved=bool(chirality_ok),
        optimizer_converged=bool(converged),
        optimizer_nfev=int(nfev),
        symmetry={
            "rigid": rigid_sym.payload(),
            "target_theta_replay": replay_sym.payload(),
            "optimized": optimized_sym.payload(),
            "policy": "transient_self_substructure_automorphisms_useChirality_true_bounded",
            "stored_in_pt": False,
        },
        failure_codes=tuple(sorted(set(failures))),
    )
