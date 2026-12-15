from __future__ import annotations

"""Deterministic ligand-only RDKit conformer utilities.

This module owns the canonical conformer-generation protocol used by cache
builders and future blind inference.  It deliberately removes every input
conformer before ETKDG embedding so crystal coordinates cannot influence the
canonical seed geometry.
"""

from dataclasses import dataclass, asdict
import hashlib
import json
import math
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

try:
    from rdkit import Chem, rdBase
    from rdkit.Chem import AllChem
except Exception:  # pragma: no cover
    Chem = None
    AllChem = None
    rdBase = None


CANONICAL_SEED_SCHEMA_VERSION = "ligand_rdkit_min_energy_seed_v1"
CANONICAL_PROTOCOL_VERSION = "rdkit_min_energy_protocol_v1"


@dataclass(frozen=True)
class RDKitConformerProtocol:
    version: str = CANONICAL_PROTOCOL_VERSION
    etkdg_version: str = "ETKDGv3"
    n_confs: int = 32
    keep_top_k: int = 8
    prune_rms_thresh: float = 0.5
    ff_mode: str = "mmff"
    max_ff_iters: int = 200
    random_seed: int = 0

    def normalized(self) -> "RDKitConformerProtocol":
        mode = str(self.ff_mode or "mmff").strip().lower()
        if mode not in {"mmff", "uff", "mmff_or_uff", "none"}:
            raise ValueError(f"Unsupported ff_mode={self.ff_mode!r}")
        return RDKitConformerProtocol(
            version=str(self.version or CANONICAL_PROTOCOL_VERSION),
            etkdg_version="ETKDGv3",
            n_confs=max(1, int(self.n_confs)),
            keep_top_k=max(1, int(self.keep_top_k)),
            prune_rms_thresh=float(self.prune_rms_thresh),
            ff_mode=mode,
            max_ff_iters=max(1, int(self.max_ff_iters)),
            random_seed=int(self.random_seed),
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self.normalized())

    def signature(self) -> str:
        payload = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def rdkit_version() -> str:
    return str(getattr(rdBase, "rdkitVersion", "unknown")) if rdBase is not None else "unavailable"


def coords_from_conf(mol: "Chem.Mol", conf_id: int) -> np.ndarray:
    conf = mol.GetConformer(int(conf_id))
    xyz = np.empty((mol.GetNumAtoms(), 3), dtype=np.float32)
    for i in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        xyz[i] = (float(p.x), float(p.y), float(p.z))
    return xyz


def atom_order_fingerprint(mol: "Chem.Mol") -> str:
    """Stable identity for ordered atoms plus ligand bond/stereo topology."""
    atoms = []
    for atom in mol.GetAtoms():
        atoms.append(
            (
                int(atom.GetAtomicNum()),
                int(atom.GetFormalCharge()),
                int(atom.GetIsotope()),
                int(atom.GetChiralTag()),
                int(atom.GetIsAromatic()),
            )
        )
    bonds = []
    for bond in mol.GetBonds():
        i, j = int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx())
        bonds.append(
            (
                min(i, j),
                max(i, j),
                str(bond.GetBondType()),
                int(bond.GetIsAromatic()),
                int(bond.GetStereo()),
            )
        )
    bonds.sort()
    payload = json.dumps({"atoms": atoms, "bonds": bonds}, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _build_etkdg_params(seed: int, prune_rms_thresh: float, max_attempts: int):
    if AllChem is None:
        raise RuntimeError("RDKit is required for conformer generation")
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed) & 0xFFFFFFFF
    params.enforceChirality = True
    params.useExpTorsionAnglePrefs = True
    params.useBasicKnowledge = True
    if hasattr(params, "useSmallRingTorsions"):
        params.useSmallRingTorsions = True
    if hasattr(params, "useMacrocycleTorsions"):
        params.useMacrocycleTorsions = True
    if hasattr(params, "pruneRmsThresh"):
        params.pruneRmsThresh = float(prune_rms_thresh)
    if hasattr(params, "maxAttempts"):
        params.maxAttempts = int(max_attempts)
    elif hasattr(params, "maxIterations"):
        params.maxIterations = int(max_attempts)
    params.numThreads = 0
    return params


def _optimize_conf_energy(
    mol: "Chem.Mol", conf_id: int, *, ff_mode: str, max_ff_iters: int
) -> Tuple[bool, Optional[float], str]:
    """Optimize one conformer on one requested force-field scale.

    A generation never mixes MMFF and UFF energies.  ``ff_mode=mmff`` means
    every finite energy in the pool is MMFF94s; a failed candidate remains
    invalid instead of silently switching to UFF.  ``ff_mode=uff`` behaves
    analogously. ``ff_mode=mmff_or_uff`` selects one scale for the entire
    molecule: MMFF94s when parameters exist, otherwise UFF. This preserves
    meaningful within-molecule argmin comparisons.
    """
    mode = str(ff_mode or "mmff").strip().lower()
    if mode == "none":
        return True, None, "none"
    try:
        if mode == "mmff":
            props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
            if props is None:
                return False, None, "mmff_unavailable"
            ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=int(conf_id))
            if ff is None:
                return False, None, "mmff_noff"
            ff.Minimize(maxIts=int(max_ff_iters))
            energy = float(ff.CalcEnergy())
            return bool(math.isfinite(energy)), energy if math.isfinite(energy) else None, "mmff94s"
        if mode == "uff":
            ff = AllChem.UFFGetMoleculeForceField(mol, confId=int(conf_id))
            if ff is None:
                return False, None, "uff_noff"
            ff.Minimize(maxIts=int(max_ff_iters))
            energy = float(ff.CalcEnergy())
            return bool(math.isfinite(energy)), energy if math.isfinite(energy) else None, "uff"
        return False, None, f"unknown_ff:{mode}"
    except Exception:
        return False, None, f"{mode}_error"


def generate_rdkit_pool(
    mol: "Chem.Mol",
    *,
    n_confs: int,
    keep_top_k: int,
    prune_rms_thresh: float,
    ff_mode: str,
    max_ff_iters: int,
    seed: int,
) -> Tuple["Chem.Mol", List[int], List[Optional[float]], List[str]]:
    """Generate a ligand-only conformer pool while preserving historical return shape.

    Critical no-leak rule: input 3D coordinates are removed before any ETKDG
    operation.  The returned conformers are sorted by finite energy first; all
    invalid-energy candidates are kept after valid candidates for legacy Dynamic
    compatibility, but they are never eligible for canonical minimum selection.
    """
    if Chem is None or AllChem is None:
        raise RuntimeError("RDKit is required for conformer generation")
    m = Chem.Mol(mol)
    m.RemoveAllConformers()
    requested_ff_mode = str(ff_mode or "mmff").strip().lower()
    effective_ff_mode = requested_ff_mode
    if requested_ff_mode == "mmff_or_uff":
        try:
            mmff_props = AllChem.MMFFGetMoleculeProperties(m, mmffVariant="MMFF94s")
        except Exception:
            mmff_props = None
        effective_ff_mode = "mmff" if mmff_props is not None else "uff"
    params = _build_etkdg_params(seed=seed, prune_rms_thresh=prune_rms_thresh, max_attempts=max(50, 2 * int(n_confs)))
    conf_ids = [int(x) for x in AllChem.EmbedMultipleConfs(m, numConfs=int(max(1, n_confs)), params=params)]
    if not conf_ids:
        params.useRandomCoords = True
        cid = int(AllChem.EmbedMolecule(m, params))
        if cid < 0:
            raise RuntimeError("RDKit ETKDG failed to generate any conformer")
        conf_ids = [cid]

    scored: List[Tuple[float, int, Optional[float], str]] = []
    for rank, cid in enumerate(conf_ids):
        ok, energy, method = _optimize_conf_energy(
            m,
            cid,
            ff_mode=effective_ff_mode,
            max_ff_iters=max_ff_iters,
        )
        finite = energy is not None and math.isfinite(float(energy))
        score = float(energy) if finite else float(1e9 + rank)
        source = str(method) if ok else f"{method}:fallback"
        scored.append((score, int(cid), float(energy) if finite else None, source))
    scored.sort(key=lambda row: (row[0], row[1]))
    kept = scored[: max(1, int(keep_top_k))]
    return (
        m,
        [int(row[1]) for row in kept],
        [row[2] for row in kept],
        [str(row[3]) for row in kept],
    )


def select_finite_energy_minimum(
    keep_ids: Sequence[int], energies: Sequence[Optional[float]], methods: Sequence[str]
) -> Tuple[int, int, float, str]:
    """Return ``(pool_index, rdkit_conf_id, energy, method)`` for the finite minimum.

    All finite candidates must lie on the same force-field scale.  Mixed finite
    methods are rejected rather than compared.
    """
    if not (len(keep_ids) == len(energies) == len(methods)):
        raise ValueError("keep_ids/energies/methods length mismatch")
    finite_rows: List[Tuple[float, int, int, str]] = []
    scales = set()
    for k, (cid, energy, method) in enumerate(zip(keep_ids, energies, methods)):
        if energy is None or not math.isfinite(float(energy)):
            continue
        method_base = str(method).split(":", 1)[0]
        scales.add(method_base)
        finite_rows.append((float(energy), int(k), int(cid), str(method)))
    if not finite_rows:
        raise RuntimeError("No finite force-field energy conformer available for canonical seed")
    if len(scales) != 1:
        raise RuntimeError(f"Mixed force-field energy scales are not comparable: {sorted(scales)}")
    energy, pool_index, conf_id, method = min(finite_rows, key=lambda row: (row[0], row[2]))
    return int(pool_index), int(conf_id), float(energy), str(method)
