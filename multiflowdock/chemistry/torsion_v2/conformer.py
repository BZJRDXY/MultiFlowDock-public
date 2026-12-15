"""Deterministic canonical conformer protocol used by PT V2."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Literal

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

from .identity import canonical_heavy_identity
from .schema import HeavyIdentity, sha256_array, sha256_json

HydrogenMode = Literal["no_h", "temporary_add_hs"]


@dataclass(frozen=True)
class CanonicalConformerProtocol:
    version: str = "coflowdock_canonical_conformer_v2_protocol_v3"
    rdkit_version: str = "AUTO_RUNTIME"
    embedding_method: str = "ETKDGv3"
    hydrogen_mode: HydrogenMode = "temporary_add_hs"
    num_confs: int = 16
    random_seed: int = 20260803
    prune_rms_thresh: float = 0.25
    max_iterations: int = 400
    force_field_preference: str = "MMFF94s_if_parameterized_else_UFF"
    rdkit_internal_threads: int = 1
    allow_no_symmetry_fallback: bool = True
    allow_random_coordinates_fallback: bool = True
    require_optimizer_convergence: bool = False

    def payload(self) -> dict:
        return asdict(self)

    def signature(self) -> str:
        return sha256_json(self.payload())


@dataclass(frozen=True)
class CanonicalConformerResult:
    success: bool
    protocol: CanonicalConformerProtocol
    protocol_signature: str
    identity_uid: str
    atom_order_uid: str
    conformer_uid: str
    xyz: np.ndarray
    energy: float
    force_field: str
    selected_conf_id: int
    embedded_conf_count: int
    embedding_strategy: str
    valid_energy_count: int
    selected_optimizer_status: int
    optimizer_converged: bool
    heavy_order_preserved: bool
    formal_charge_preserved: bool
    stereo_preserved: bool
    canonical_smiles_before: str
    canonical_smiles_after: str
    failure_code: str = ""

    def payload(self, *, include_xyz: bool = False) -> dict:
        data = {
            "success": bool(self.success),
            "protocol": self.protocol.payload(),
            "protocol_signature": self.protocol_signature,
            "identity_uid": self.identity_uid,
            "atom_order_uid": self.atom_order_uid,
            "conformer_uid": self.conformer_uid,
            "energy": float(self.energy),
            "force_field": self.force_field,
            "selected_conf_id": int(self.selected_conf_id),
            "embedded_conf_count": int(self.embedded_conf_count),
            "embedding_strategy": self.embedding_strategy,
            "valid_energy_count": int(self.valid_energy_count),
            "selected_optimizer_status": int(self.selected_optimizer_status),
            "optimizer_converged": bool(self.optimizer_converged),
            "heavy_order_preserved": bool(self.heavy_order_preserved),
            "formal_charge_preserved": bool(self.formal_charge_preserved),
            "stereo_preserved": bool(self.stereo_preserved),
            "canonical_smiles_before": self.canonical_smiles_before,
            "canonical_smiles_after": self.canonical_smiles_after,
            "failure_code": self.failure_code,
            "xyz_sha256": sha256_array(self.xyz),
        }
        if include_xyz:
            data["xyz"] = np.asarray(self.xyz, dtype=np.float64).tolist()
        return data


def _stereo_signature(mol: Chem.Mol) -> tuple:
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    centers = tuple(Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False))
    bonds = []
    for bond in mol.GetBonds():
        if bond.GetStereo() != Chem.BondStereo.STEREONONE:
            bonds.append((min(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()), max(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()), int(bond.GetStereo())))
    return centers, tuple(sorted(bonds))


def _optimize_conformers(work: Chem.Mol, protocol: CanonicalConformerProtocol) -> tuple[str, list[tuple[int, float]]]:
    if AllChem.MMFFHasAllMoleculeParams(work):
        rows = AllChem.MMFFOptimizeMoleculeConfs(
            work,
            numThreads=int(protocol.rdkit_internal_threads),
            maxIters=int(protocol.max_iterations),
            mmffVariant="MMFF94s",
        )
        return "MMFF94s", [(int(status), float(energy)) for status, energy in rows]
    if AllChem.UFFHasAllMoleculeParams(work):
        rows = AllChem.UFFOptimizeMoleculeConfs(
            work,
            numThreads=int(protocol.rdkit_internal_threads),
            maxIters=int(protocol.max_iterations),
        )
        return "UFF", [(int(status), float(energy)) for status, energy in rows]
    return "NONE", []


def _embedding_attempts(protocol: CanonicalConformerProtocol) -> tuple[tuple[str, bool, bool], ...]:
    """Return a small deterministic ETKDG fallback ladder.

    The first row is the historical path.  Later rows are used only after that
    path raises or returns no conformer, so already-buildable molecules retain
    their previous coordinate-generation behavior.
    """

    attempts: list[tuple[str, bool, bool]] = [("ETKDGv3", True, False)]
    if bool(protocol.allow_no_symmetry_fallback):
        attempts.append(("ETKDGv3_NO_SYMMETRY_PRUNING", False, False))
    if bool(protocol.allow_random_coordinates_fallback):
        attempts.append(("ETKDGv3_RANDOM_COORDS", False, True))
    return tuple(attempts)


def _fresh_embedding_work(heavy: Chem.Mol, protocol: CanonicalConformerProtocol) -> Chem.Mol:
    if protocol.hydrogen_mode == "temporary_add_hs":
        work = Chem.AddHs(Chem.Mol(heavy), addCoords=False)
    elif protocol.hydrogen_mode == "no_h":
        work = Chem.Mol(heavy)
    else:
        raise ValueError(f"unsupported hydrogen_mode={protocol.hydrogen_mode!r}")
    work.RemoveAllConformers()
    return work


def build_canonical_conformer_candidate(
    identity_mol: Chem.Mol,
    *,
    protocol: CanonicalConformerProtocol | None = None,
) -> CanonicalConformerResult:
    protocol = protocol or CanonicalConformerProtocol()
    runtime_rdkit = str(rdBase.rdkitVersion)
    if protocol.rdkit_version == "AUTO_RUNTIME":
        protocol = replace(protocol, rdkit_version=runtime_rdkit)
    elif str(protocol.rdkit_version) != runtime_rdkit:
        raise RuntimeError(
            f"canonical conformer protocol pins RDKit {protocol.rdkit_version}, runtime is {runtime_rdkit}"
        )
    if protocol.embedding_method != "ETKDGv3":
        raise ValueError(f"unsupported embedding_method={protocol.embedding_method!r}")
    if protocol.force_field_preference != "MMFF94s_if_parameterized_else_UFF":
        raise ValueError(f"unsupported force_field_preference={protocol.force_field_preference!r}")
    if int(protocol.rdkit_internal_threads) != 1:
        raise ValueError("candidate canonical conformer protocol requires rdkit_internal_threads=1")
    if int(protocol.num_confs) <= 0:
        raise ValueError("num_confs must be positive")
    heavy_before, identity_before = canonical_heavy_identity(identity_mol)
    heavy_before.RemoveAllConformers()
    smiles_before = Chem.MolToSmiles(heavy_before, canonical=True, isomericSmiles=True)
    charge_before = int(Chem.GetFormalCharge(heavy_before))
    stereo_before = _stereo_signature(Chem.Mol(heavy_before))

    work: Chem.Mol | None = None
    conf_ids: list[int] = []
    embedding_strategy = ""
    embedding_errors: list[str] = []
    for strategy, use_symmetry, use_random_coords in _embedding_attempts(protocol):
        candidate = _fresh_embedding_work(heavy_before, protocol)
        params = AllChem.ETKDGv3()
        params.randomSeed = int(protocol.random_seed)
        params.pruneRmsThresh = float(protocol.prune_rms_thresh)
        params.numThreads = int(protocol.rdkit_internal_threads)
        params.useSymmetryForPruning = bool(use_symmetry)
        params.useRandomCoords = bool(use_random_coords)
        try:
            candidate_ids = list(
                AllChem.EmbedMultipleConfs(
                    candidate,
                    numConfs=int(protocol.num_confs),
                    params=params,
                )
            )
        except (RuntimeError, ValueError) as exc:
            embedding_errors.append(f"{strategy}:{type(exc).__name__}")
            continue
        if candidate_ids:
            work = candidate
            conf_ids = [int(value) for value in candidate_ids]
            embedding_strategy = strategy
            break
    if not conf_ids:
        empty = np.zeros((heavy_before.GetNumAtoms(), 3), dtype=np.float64)
        return CanonicalConformerResult(
            False, protocol, protocol.signature(), identity_before.identity_uid, identity_before.atom_order_uid,
            "", empty, float("nan"), "NONE", -1, 0,
            "FAILED:" + ",".join(embedding_errors), 0, -1, False, False, False, False,
            smiles_before, "", "EMBED_FAILURE",
        )

    assert work is not None

    ff_name, rows = _optimize_conformers(work, protocol)
    finite_candidates: list[tuple[float, int, int]] = []
    for conf_id, row in zip(conf_ids, rows):
        status, energy = row
        if np.isfinite(energy):
            finite_candidates.append((float(energy), int(conf_id), int(status)))
    converged_candidates = [row for row in finite_candidates if row[2] == 0]
    if not finite_candidates:
        empty = np.zeros((heavy_before.GetNumAtoms(), 3), dtype=np.float64)
        return CanonicalConformerResult(
            False, protocol, protocol.signature(), identity_before.identity_uid, identity_before.atom_order_uid,
            "", empty, float("nan"), ff_name, -1, len(conf_ids), embedding_strategy,
            0, -1, False, False, False, False,
            smiles_before, "", "FORCE_FIELD_PARAMETER_OR_ENERGY_FAILURE",
        )
    if bool(protocol.require_optimizer_convergence) and not converged_candidates:
        empty = np.zeros((heavy_before.GetNumAtoms(), 3), dtype=np.float64)
        return CanonicalConformerResult(
            False, protocol, protocol.signature(), identity_before.identity_uid, identity_before.atom_order_uid,
            "", empty, float("nan"), ff_name, -1, len(conf_ids), embedding_strategy,
            len(finite_candidates), -1, False, False, False, False,
            smiles_before, "", "NO_CONVERGED_FORCE_FIELD_CONFORMER",
        )
    eligible_candidates = converged_candidates or finite_candidates
    energy, selected_conf_id, selected_status = min(
        eligible_candidates, key=lambda x: (x[0], x[1])
    )

    if protocol.hydrogen_mode == "temporary_add_hs":
        selected = Chem.Mol(work)
        keep = Chem.Conformer(selected.GetConformer(int(selected_conf_id)))
        selected.RemoveAllConformers()
        selected.AddConformer(keep, assignId=True)
        after_raw = Chem.RemoveAllHs(selected, sanitize=True)
    else:
        after_raw = Chem.Mol(work)
        keep = Chem.Conformer(after_raw.GetConformer(int(selected_conf_id)))
        after_raw.RemoveAllConformers()
        after_raw.AddConformer(keep, assignId=True)

    heavy_after, identity_after = canonical_heavy_identity(after_raw)
    if heavy_after.GetNumConformers() != 1:
        raise RuntimeError("canonical heavy conformer was not preserved")
    xyz = np.asarray(heavy_after.GetConformer(0).GetPositions(), dtype=np.float64)
    smiles_after = Chem.MolToSmiles(heavy_after, canonical=True, isomericSmiles=True)
    charge_after = int(Chem.GetFormalCharge(heavy_after))
    stereo_after = _stereo_signature(Chem.Mol(heavy_after))
    order_preserved = identity_after.atom_order_uid == identity_before.atom_order_uid
    identity_preserved = identity_after.identity_uid == identity_before.identity_uid
    formal_charge_preserved = charge_after == charge_before
    stereo_preserved = stereo_after == stereo_before
    optimizer_converged = int(selected_status) == 0
    identity_contract_ok = bool(order_preserved and identity_preserved and formal_charge_preserved and stereo_preserved)
    success = bool(
        identity_contract_ok
        and (optimizer_converged or not protocol.require_optimizer_convergence)
    )
    if not identity_contract_ok:
        failure = "IDENTITY_ORDER_CHARGE_OR_STEREO_CHANGED"
    elif protocol.require_optimizer_convergence and not optimizer_converged:
        failure = "OPTIMIZER_NOT_CONVERGED"
    else:
        failure = ""
    conformer_uid = sha256_json(
        {
            "protocol_signature": protocol.signature(),
            "identity_uid": identity_before.identity_uid,
            "atom_order_uid": identity_before.atom_order_uid,
            "xyz_sha256": sha256_array(xyz),
            "energy": round(float(energy), 12),
            "force_field": ff_name,
        }
    )
    return CanonicalConformerResult(
        success=success,
        protocol=protocol,
        protocol_signature=protocol.signature(),
        identity_uid=identity_before.identity_uid,
        atom_order_uid=identity_before.atom_order_uid,
        conformer_uid=conformer_uid,
        xyz=xyz,
        energy=float(energy),
        force_field=ff_name,
        selected_conf_id=int(selected_conf_id),
        embedded_conf_count=len(conf_ids),
        embedding_strategy=embedding_strategy,
        valid_energy_count=len(finite_candidates),
        selected_optimizer_status=int(selected_status),
        optimizer_converged=bool(optimizer_converged),
        heavy_order_preserved=bool(order_preserved and identity_preserved),
        formal_charge_preserved=formal_charge_preserved,
        stereo_preserved=stereo_preserved,
        canonical_smiles_before=smiles_before,
        canonical_smiles_after=smiles_after,
        failure_code=failure,
    )


def compare_canonical_conformer_hydrogen_modes(identity_mol: Chem.Mol, *, seed: int = 20260803, num_confs: int = 16) -> dict:
    no_h = build_canonical_conformer_candidate(
        identity_mol,
        protocol=CanonicalConformerProtocol(hydrogen_mode="no_h", random_seed=seed, num_confs=num_confs),
    )
    add_h = build_canonical_conformer_candidate(
        identity_mol,
        protocol=CanonicalConformerProtocol(hydrogen_mode="temporary_add_hs", random_seed=seed, num_confs=num_confs),
    )
    return {
        "no_h": no_h.payload(),
        "temporary_add_hs": add_h.payload(),
        "both_preserve_identity_order_charge_stereo": bool(
            no_h.success and add_h.success and no_h.identity_uid == add_h.identity_uid and no_h.atom_order_uid == add_h.atom_order_uid
        ),
        "candidate_frozen": False,
        "decision": "EXPERIMENTAL_COMPARE_NOT_FROZEN",
    }
