from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from rdkit import Chem

from multiflowdock.geometry.torsion_geometry import signed_dihedral_from_coords_numpy

from .schema import TorsionTopology


@dataclass(frozen=True)
class TorsionValidationResult:
    valid: bool
    action_valid_mask: tuple[bool, ...]
    counters: dict[str, int]
    failures: tuple[str, ...]
    geometry_valid_mask: tuple[bool, ...] = tuple()

    def payload(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "action_valid_mask": list(self.action_valid_mask),
            "geometry_valid_mask": list(self.geometry_valid_mask),
            "counters": dict(self.counters),
            "failures": list(self.failures),
        }


def _axis_separates_heavy_graph(mol: Chem.Mol, a: int, b: int) -> bool:
    """Return whether removing axis ``a-b`` disconnects its endpoints."""

    seen: set[int] = set()
    stack = [int(a)]
    while stack:
        atom = stack.pop()
        if atom in seen:
            continue
        seen.add(atom)
        for neighbor in mol.GetAtomWithIdx(atom).GetNeighbors():
            other = int(neighbor.GetIdx())
            if (atom == a and other == b) or (atom == b and other == a):
                continue
            if other not in seen:
                stack.append(other)
    return int(b) not in seen


def validate_torsion_topology_strict(mol: Chem.Mol, topology: TorsionTopology) -> TorsionValidationResult:
    failures: list[str] = []
    masks: list[bool] = []
    groups = [set(a.rotating_group) for a in topology.actions]
    for action in topology.actions:
        ok = bool(action.topology_valid)
        a, b = action.oriented_bond
        group = set(action.rotating_group)
        bond = mol.GetBondBetweenAtoms(int(a), int(b)) if 0 <= a < mol.GetNumAtoms() and 0 <= b < mol.GetNumAtoms() else None
        reasons = list(action.topology_reasons)
        if bond is None:
            ok = False; reasons.append("MISSING_AXIS_BOND")
        elif not _axis_separates_heavy_graph(mol, int(a), int(b)):
            ok = False; reasons.append("NONSEPARATING_ROTATION_AXIS")
        if any(mol.GetAtomWithIdx(int(x)).GetAtomicNum() == 1 for x in group if 0 <= x < mol.GetNumAtoms()):
            ok = False; reasons.append("GROUP_CONTAINS_H")
        if a in group or b not in group:
            ok = False; reasons.append("ORIENTATION_GROUP_MISMATCH")
        if len(set(action.quad)) != 4 or min(action.quad) < 0:
            ok = False; reasons.append("INVALID_QUAD")
        if not action.action_uid:
            ok = False; reasons.append("MISSING_ACTION_UID")
        if not ok:
            failures.append(f"action[{action.action_index}]:" + ",".join(sorted(set(reasons))))
        masks.append(ok)
    laminar = True
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            inter = groups[i] & groups[j]
            if inter and not (groups[i] <= groups[j] or groups[j] <= groups[i]):
                laminar = False
    if not laminar:
        failures.append("NON_LAMINAR_ACTION_SET")
        masks = [False] * len(masks)
    uids = [a.action_uid for a in topology.actions]
    uid_unique = len(uids) == len(set(uids))
    if not uid_unique:
        failures.append("ACTION_UID_COLLISION")
        masks = [False] * len(masks)
    counters = {
        "action_count": len(masks),
        "action_valid_count": sum(int(x) for x in masks),
        "action_invalid_count": sum(int(not x) for x in masks),
        "laminar": int(laminar),
        "uid_unique": int(uid_unique),
    }
    return TorsionValidationResult(not failures, tuple(masks), counters, tuple(failures))


def validate_conformer_geometry(
    coords: np.ndarray,
    topology: TorsionTopology,
    *,
    eps: float = 1e-8,
) -> TorsionValidationResult:
    coords = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    quads = np.asarray([a.quad for a in topology.actions], dtype=np.int64).reshape(-1, 4)
    if len(quads) == 0:
        return TorsionValidationResult(True, tuple(), {"action_count": 0, "geometry_valid_count": 0}, tuple(), tuple())
    _, valid = signed_dihedral_from_coords_numpy(coords, quads)
    axis_valid = []
    for action in topology.actions:
        a, b = action.oriented_bond
        ok = 0 <= a < len(coords) and 0 <= b < len(coords) and np.isfinite(coords[[a, b]]).all() and float(np.linalg.norm(coords[b] - coords[a])) > eps
        axis_valid.append(bool(ok))
    mask = tuple(bool(v and av and tv) for v, av, tv in zip(valid.tolist(), axis_valid, topology.action_valid_mask))
    failures = tuple(f"action[{i}]:GEOMETRY_INVALID" for i, ok in enumerate(mask) if not ok)
    counters = {
        "action_count": len(mask),
        "geometry_valid_count": sum(int(x) for x in mask),
        "geometry_invalid_count": sum(int(not x) for x in mask),
        "degenerate_axis_count": sum(int(not x) for x in axis_valid),
    }
    return TorsionValidationResult(not failures, tuple(topology.action_valid_mask), counters, failures, mask)
