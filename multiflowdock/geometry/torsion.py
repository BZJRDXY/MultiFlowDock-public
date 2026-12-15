from __future__ import annotations
import numpy as np
from typing import Any, Sequence, Optional

def rotation_matrix_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    x, y, z = axis
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)
    C = 1 - c
    R = np.array([
        [c + x*x*C, x*y*C - z*s, x*z*C + y*s],
        [y*x*C + z*s, c + y*y*C, y*z*C - x*s],
        [z*x*C - y*s, z*y*C + x*s, c + z*z*C],
    ], dtype=np.float64)
    return R

def apply_torsions(
    coords: np.ndarray,
    torsion_groups: Sequence[Any],
    angles_deg: np.ndarray,
    torsion_bonds: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply torsion rotations to ligand coordinates.

    This function supports two torsion schemas:

    **Schema A (legacy dict)**
      torsion_groups[k] = {"bond":[a,b], "group":[atom_indices...]}
      torsion_bonds = None

    **Schema B (canonical cache schema)**
      torsion_bonds: int array [T,2] with oriented axis endpoints (a->b)
      torsion_groups: list[list[int]] of rotating-side atom indices, aligned with torsion_bonds order

    angles_deg:
      1D array-like of length T. Each entry is an angle (degrees) to apply for that torsion DOF.

    Convention:
      rotate atoms in the "group" around the axis defined by bond atoms a->b, with axis passing through atom a.

    Notes:
      - If the axis length is near-zero, the torsion is skipped.
      - Indices outside bounds are ignored defensively.
    """
    xyz = np.asarray(coords, dtype=np.float64).copy()
    angles_deg = np.asarray(angles_deg, dtype=np.float64).reshape(-1)

    if torsion_bonds is None:
        # Legacy schema: parse bonds/groups from dict entries
        bonds = []
        groups = []
        for tg in torsion_groups:
            if isinstance(tg, dict):
                bonds.append(tg.get("bond", [0, 0]))
                groups.append(tg.get("group", []))
            else:
                raise TypeError(
                    "apply_torsions: torsion_bonds is None but torsion_groups is not dict-like. "
                    "Provide torsion_bonds for canonical schema."
                )
        torsion_bonds = np.asarray(bonds, dtype=np.int64).reshape(-1, 2)
        torsion_groups = groups
    else:
        torsion_bonds = np.asarray(torsion_bonds, dtype=np.int64).reshape(-1, 2)

    T = int(torsion_bonds.shape[0])
    if angles_deg.size != T:
        raise ValueError(f"apply_torsions: angles_deg length {angles_deg.size} != T {T}")

    n = xyz.shape[0]
    for k in range(T):
        a, b = int(torsion_bonds[k, 0]), int(torsion_bonds[k, 1])
        if not (0 <= a < n and 0 <= b < n):
            continue
        group = torsion_groups[k]
        angle = np.deg2rad(float(angles_deg[k]))
        pa = xyz[a]
        pb = xyz[b]
        axis = pb - pa
        if np.linalg.norm(axis) < 1e-8:
            continue
        R = rotation_matrix_axis_angle(axis, angle)

        # rotate group atoms around axis passing through pa
        for idx in group:
            idx = int(idx)
            if not (0 <= idx < n):
                continue
            v = xyz[idx] - pa
            xyz[idx] = (v @ R) + pa
    return xyz
