from __future__ import annotations

import hashlib
import json
import math
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from rdkit import Chem, RDConfig, rdBase
from rdkit.Chem import ChemicalFeatures, rdPartialCharges
from multiflowdock.chemistry.protein import parse_pdb_residues
from multiflowdock.chemistry.protein_bonds import (
    PROTEIN_BOND_PROTOCOL, RES_EXTRA_BONDS, build_apo_protein_bonds,
    parse_observed_segments as _parse_segments,
    sequence_adjacent as _sequence_adjacent,
)
from multiflowdock.geometry.torsion_geometry import signed_dihedral_from_coords_numpy, wrap_to_pi


LIGAND_STATIC_CHEMISTRY_PROTOCOL = "coflowdock-ligand-static-chemistry-v1"
PROTEIN_GEOMETRY_INPUT_PROTOCOL = (
    "coflowdock-protein-geometry-input-v5-covalent-authority-arg-chi4"
)
PROTEIN_ENDPOINT_TARGET_PROTOCOL = (
    "coflowdock-protein-endpoint-target-v3-arg-chi4-period"
)
LIGAND_TORSION_TARGET_PROTOCOL = "coflowdock-ligand-torsion-target-v2-geometry-valid"
TARGET_ALIGNMENT_PROTOCOL = "coflowdock-target-only-stable-core-alignment-gauge-v1"

_CHI_TEMPLATES: dict[str, tuple[tuple[str, str, str, str], ...]] = {
    "ALA": (),
    "ARG": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "NE"), ("CG", "CD", "NE", "CZ")),
    "ASN": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1")),
    "ASP": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1")),
    "CYS": (("N", "CA", "CB", "SG"),),
    "GLN": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "OE1")),
    "GLU": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "OE1")),
    "GLY": (),
    "HIS": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "ND1")),
    "ILE": (("N", "CA", "CB", "CG1"), ("CA", "CB", "CG1", "CD1")),
    "LEU": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")),
    "LYS": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "CE"), ("CG", "CD", "CE", "NZ")),
    "MET": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "SD"), ("CB", "CG", "SD", "CE")),
    "PHE": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")),
    "PRO": (("N", "CA", "CB", "CG"),),
    "SER": (("N", "CA", "CB", "OG"),),
    "THR": (("N", "CA", "CB", "OG1"),),
    "TRP": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")),
    "TYR": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")),
    "VAL": (("N", "CA", "CB", "CG1"),),
}
_SYMMETRY_CLASS = {
    ("ASP", 2): 1,
    ("GLU", 3): 1,
    ("ASN", 2): 2,
    ("GLN", 3): 2,
    ("PHE", 2): 3,
    ("TYR", 2): 3,
    ("ARG", 4): 4,
}
# ARG terminal NH1/NH2 exchange is not a pi rotation of CG-CD-NE-CZ (chi4).
# Match the standard chi-pi table: ASP2, GLU3, PHE2, TYR2 only.
_PI_PERIOD_CLASSES = frozenset({1, 3})


def _uid(label: str, payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return f"{label}:sha256:{hashlib.sha256(raw.encode('utf-8')).hexdigest()}"


def _array(value: Any, *, dtype: Any, shape: tuple[int, ...], key: str) -> np.ndarray:
    arr = np.asarray(value, dtype=dtype)
    if tuple(arr.shape) != tuple(shape):
        raise ValueError(f"PT_V2_SHAPE_MISMATCH:{key}:actual={arr.shape}:expected={shape}")
    return arr


def _finite(arr: np.ndarray, *, key: str) -> None:
    if not np.isfinite(np.asarray(arr)).all():
        raise ValueError(f"PT_V2_NONFINITE:{key}")


def _binary_mask(value: Any, *, size: int, key: str) -> np.ndarray:
    mask = np.asarray(value)
    if mask.shape != (size,) or not np.isin(mask, [0, 1]).all():
        raise ValueError(f"PT_V2_MASK_SHAPE_OR_VALUES:{key}")
    return mask.astype(bool)


def build_ligand_torsion_targets(
    topology: Mapping[str, Any], seed_xyz: Any, target_xyz: Any,
    reachability: Mapping[str, Any],
) -> dict[str, Any]:
    """Measured holo-minus-seed supervision, not optimized projection angles.

    The target geometry mask is loss-only. It never changes INPUT action support.
    Invalid angular targets stay explicitly masked, even when atan2 returns 0.
    """
    quads = np.asarray(topology["torsion_v2_dihedral_quads"], dtype=np.int64)
    if quads.ndim != 2 or quads.shape[1] != 4:
        raise ValueError("PT_V2_LIGAND_TORSION_QUAD_SHAPE")
    count = quads.shape[0]
    seed, target = np.asarray(seed_xyz, dtype=np.float64), np.asarray(target_xyz, dtype=np.float64)
    if seed.ndim != 2 or seed.shape[1] != 3 or target.shape != seed.shape:
        raise ValueError("PT_V2_LIGAND_TORSION_COORDINATE_SHAPE")
    _finite(seed, key="lig_atom_pos_seed")
    _finite(target, key="target_lig_atom_pos_holo_apo")
    if quads.size and (quads.min() < 0 or quads.max() >= len(seed)):
        raise ValueError("PT_V2_LIGAND_TORSION_QUAD_RANGE")
    action = _binary_mask(topology["torsion_v2_action_valid_mask"], size=count, key="torsion_action")
    if count:
        seed_theta, seed_valid = signed_dihedral_from_coords_numpy(seed, quads)
        target_theta, target_valid = signed_dihedral_from_coords_numpy(target, quads)
    else:
        seed_theta = target_theta = np.zeros(0)
        seed_valid = target_valid = np.zeros(0, dtype=bool)
    for key, actual in (("seed_geometry_valid_mask", seed_valid), ("target_geometry_valid_mask", target_valid)):
        recorded = _binary_mask(reachability[key], size=count, key=key)
        if not np.array_equal(recorded, actual):
            raise ValueError(f"PT_V2_LIGAND_TORSION_GEOMETRY_MASK_MISMATCH:{key}")
    delta = np.asarray(wrap_to_pi(target_theta - seed_theta), dtype=np.float64)
    recorded_delta = _array(reachability["target_delta_rad"], dtype=np.float64, shape=(count,), key="target_delta_rad")
    _finite(recorded_delta, key="target_delta_rad")
    valid = action & seed_valid & target_valid
    if np.any(np.abs(wrap_to_pi(recorded_delta[valid] - delta[valid])) > 1e-5):
        raise ValueError("PT_V2_LIGAND_TORSION_MEASURED_DELTA_MISMATCH")
    return {
        "ligand_torsion_target_protocol": LIGAND_TORSION_TARGET_PROTOCOL,
        "target_lig_torsion_semantics": "MEASURED_HOLO_MINUS_SEED_NOT_OPTIMIZED_PROJECTION",
        "target_lig_torsion_delta_rad": np.where(valid, delta, 0.).astype(np.float32),
        "target_lig_torsion_valid": valid.astype(np.uint8),
    }


def validate_ligand_torsion_targets(inputs: Mapping[str, Any], targets: Mapping[str, Any]) -> None:
    expected = build_ligand_torsion_targets(
        inputs, inputs["lig_atom_pos_seed"], targets["target_lig_atom_pos_holo_apo"],
        targets["torsion_v2_reachability"],
    )
    for key, value in expected.items():
        if key not in targets:
            raise ValueError(f"PT_V2_LIGAND_TORSION_TARGET_MISSING:{key}")
        if isinstance(value, str):
            equal = str(targets[key]) == value
        else:
            actual = np.asarray(targets[key])
            if key == "target_lig_torsion_valid":
                actual = _binary_mask(actual, size=len(value), key=key)
                equal = np.array_equal(actual, value)
            else:
                equal = actual.shape == value.shape and np.allclose(actual, value, rtol=0., atol=1e-6)
        if not equal:
            raise ValueError(f"PT_V2_LIGAND_TORSION_TARGET_MISMATCH:{key}")


def _unit(vector: np.ndarray) -> tuple[np.ndarray, bool]:
    vector = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm < 1e-8:
        return np.zeros((3,), dtype=np.float64), False
    return vector / norm, True


def _frame(n: np.ndarray, ca: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    n = np.asarray(n, dtype=np.float64)
    ca = np.asarray(ca, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    if not np.isfinite(np.stack([n, ca, c])).all():
        return np.eye(3, dtype=np.float32), np.zeros((3,), dtype=np.float32), False
    x, ok_x = _unit(c - ca)
    y_raw = (n - ca) - float(np.dot(n - ca, x)) * x
    y, ok_y = _unit(y_raw)
    z, ok_z = _unit(np.cross(x, y))
    if not (ok_x and ok_y and ok_z):
        return np.eye(3, dtype=np.float32), np.zeros((3,), dtype=np.float32), False
    y = np.cross(z, x)
    rotation = np.stack([x, y, z], axis=1).astype(np.float32)
    if abs(float(np.linalg.det(rotation)) - 1.0) > 1e-4:
        return np.eye(3, dtype=np.float32), np.zeros((3,), dtype=np.float32), False
    return rotation, ca.astype(np.float32), True


def _rotmat_to_rotvec(rotation: np.ndarray) -> np.ndarray:
    r = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    cos_angle = max(-1.0, min(1.0, (float(np.trace(r)) - 1.0) * 0.5))
    angle = math.acos(cos_angle)
    # Float32 frame products can have trace < 3 but zero skew at identity.
    # Near zero, log(R) = vee(R-R.T)/2 + O(theta**3); the trace-derived
    # angle and a normalized near-zero axis are numerically unreliable.
    if angle < 1e-3:
        return (0.5 * np.asarray(
            [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]
        )).astype(np.float32)
    if math.pi - angle < 1e-5:
        values, vectors = np.linalg.eigh((r + np.eye(3)) * 0.5)
        axis = vectors[:, int(np.argmax(values))]
    else:
        axis = np.asarray(
            [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]],
            dtype=np.float64,
        )
    axis, valid = _unit(axis)
    if not valid:
        raise ValueError("PT_V2_ROTATION_LOG_DEGENERATE")
    return (axis * angle).astype(np.float32)


def _dihedral_rad(points: np.ndarray) -> float:
    p0, p1, p2, p3 = np.asarray(points, dtype=np.float64).reshape(4, 3)
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    n1, ok1 = _unit(np.cross(b0, b1))
    n2, ok2 = _unit(np.cross(b1, b2))
    b1u, ok3 = _unit(b1)
    if not (ok1 and ok2 and ok3):
        raise ValueError("PT_V2_CHI_DIHEDRAL_DEGENERATE")
    return float(math.atan2(float(np.dot(np.cross(n1, b1u), n2)), float(np.dot(n1, n2))))


def _wrap_period(value: float, period: float) -> float:
    if not (math.isfinite(value) and math.isfinite(period) and period > 0.0):
        raise ValueError("PT_V2_CHI_PERIOD_INVALID")
    return float((value + 0.5 * period) % period - 0.5 * period)


def build_ligand_static_chemistry(
    mol: Chem.Mol,
    *,
    ligand_identity_uid: str,
    ligand_atom_order_uid: str,
) -> dict[str, Any]:
    work = Chem.Mol(mol)
    n_atom = int(work.GetNumAtoms())
    if n_atom <= 0 or any(int(atom.GetAtomicNum()) <= 1 for atom in work.GetAtoms()):
        raise ValueError("PT_V2_LIGAND_CHEMISTRY_REQUIRES_CANONICAL_HEAVY_MOL")
    # Match the established energy_sidecar INPUT convention: unavailable
    # auxiliary Gasteiger features are zero, not a reason to reject geometry.
    # This is NOT a physical zero charge and must not become an RL energy label.
    charges = np.full((n_atom,), np.nan, dtype=np.float32)
    try:
        rdPartialCharges.ComputeGasteigerCharges(work)
        for index, atom in enumerate(work.GetAtoms()):
            if atom.HasProp("_GasteigerCharge"):
                charges[index] = float(atom.GetProp("_GasteigerCharge"))
    except (RuntimeError, ValueError):
        pass
    charge_valid = np.isfinite(charges)
    charge_fallback = not bool(charge_valid.all())
    if charge_fallback:
        warnings.warn(
            f"PT_V2_OPTIONAL_CHARGE_UNAVAILABLE:identity={ligand_identity_uid}:"
            f"atoms={int((~charge_valid).sum())}/{n_atom}; zero INPUT placeholder",
            RuntimeWarning, stacklevel=2,
        )
        charges[~charge_valid] = 0.0
    try:
        factory = ChemicalFeatures.BuildFeatureFactory(str(Path(RDConfig.RDDataDir) / "BaseFeatures.fdef"))
        features = factory.GetFeaturesForMol(work)
    except Exception as exc:
        raise ValueError("PT_V2_LIGAND_FEATURE_PERCEPTION_FAILED") from exc
    donor = np.zeros((n_atom,), dtype=np.uint8)
    acceptor = np.zeros((n_atom,), dtype=np.uint8)
    for feature in features:
        family = str(feature.GetFamily())
        if family not in {"Donor", "Acceptor"}:
            continue
        for atom_index in feature.GetAtomIds():
            if int(atom_index) < 0 or int(atom_index) >= n_atom:
                raise ValueError("PT_V2_LIGAND_FEATURE_ATOM_INDEX_OUT_OF_RANGE")
            (donor if family == "Donor" else acceptor)[int(atom_index)] = 1
    aromatic = np.asarray([int(atom.GetIsAromatic()) for atom in work.GetAtoms()], dtype=np.uint8)
    hydrophobe = np.zeros((n_atom,), dtype=np.uint8)
    for index, atom in enumerate(work.GetAtoms()):
        if int(atom.GetFormalCharge()) == 0 and int(atom.GetAtomicNum()) in {6, 9, 16, 17, 35, 53}:
            hydrophobe[index] = int(not donor[index] and not acceptor[index])
    payload = {
        "lig_static_chem_protocol": LIGAND_STATIC_CHEMISTRY_PROTOCOL,
        "lig_static_chem_protocol_uid": _uid("ligchem", {"protocol": LIGAND_STATIC_CHEMISTRY_PROTOCOL, "rdkit": rdBase.rdkitVersion}),
        "lig_static_chem_identity_uid": str(ligand_identity_uid),
        "lig_static_chem_atom_order_uid": str(ligand_atom_order_uid),
        "lig_partial_charge": charges,
        "lig_is_hbond_donor": donor,
        "lig_is_hbond_acceptor": acceptor,
        "lig_is_aromatic": aromatic,
        "lig_is_hydrophobe": hydrophobe,
    }
    if charge_fallback:
        payload["lig_partial_charge_valid"] = charge_valid.astype(np.uint8)
        payload["lig_partial_charge_source"] = "GASTEIGER_WITH_ZERO_FOR_UNAVAILABLE"
    return payload


def _atom_tables(atom_payload: Mapping[str, Any]) -> tuple[list[str], list[dict[str, int]], np.ndarray]:
    res_ids = [str(value) for value in atom_payload["prot_res_ids"]]
    n_res = len(res_ids)
    positions = np.asarray(atom_payload["prot_atom_pos"], dtype=np.float32)
    names = [str(value).strip() for value in atom_payload["prot_atom_name"]]
    res_index = np.asarray(atom_payload["prot_atom_res_index"], dtype=np.int64).reshape(-1)
    if positions.shape != (len(names), 3) or res_index.shape != (len(names),):
        raise ValueError("PT_V2_PROTEIN_ATOM_IDENTITY_SHAPE_MISMATCH")
    if len(names) and (int(res_index.min()) < 0 or int(res_index.max()) >= n_res):
        raise ValueError("PT_V2_PROTEIN_ATOM_RES_INDEX_OUT_OF_RANGE")
    _finite(positions, key="prot_atom_pos")
    tables: list[dict[str, int]] = [dict() for _ in range(n_res)]
    for atom_index, (name, residue_index) in enumerate(zip(names, res_index.tolist())):
        if name in tables[int(residue_index)]:
            raise ValueError(f"PT_V2_PROTEIN_DUPLICATE_ATOM_NAME:res={residue_index}:atom={name}")
        tables[int(residue_index)][name] = atom_index
    return res_ids, tables, positions


def _component_without_axis(adjacency: list[set[int]], start: int, blocked_edge: tuple[int, int]) -> set[int]:
    left, right = blocked_edge
    seen = {int(start)}
    stack = [int(start)]
    while stack:
        current = stack.pop()
        for neighbor in adjacency[current]:
            if {current, neighbor} == {left, right} or neighbor in seen:
                continue
            seen.add(neighbor)
            stack.append(neighbor)
    return seen


def build_protein_geometry_input(
    atom_payload: Mapping[str, Any],
    *,
    apo_pdb: str | Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    res_ids, atom_tables, positions = _atom_tables(atom_payload)
    n_res, n_atom = len(res_ids), int(positions.shape[0])
    # The legacy atom sidecar stores canonical prot_atom_resname (SEP -> SER).
    # Raw names and modification flags must come from the same apo parser used
    # by the residue graph, never be reconstructed from that lossy canonical name.
    apo_residues = parse_pdb_residues(str(apo_pdb), preserve_observed_order=True)
    apo_res_ids = [f"{r.chain}:{r.resseq}:{r.icode}:{r.resname}" for r in apo_residues]
    if res_ids != apo_res_ids:
        raise ValueError("PT_V2_PROTEIN_RESIDUE_ORDER_APO_MISMATCH")
    chains = [str(value) for value in atom_payload["prot_atom_chain"]]
    resseq_atom = np.asarray(atom_payload["prot_atom_resseq"], dtype=np.int64).reshape(-1)
    icodes_atom = [str(value).strip() or "_" for value in atom_payload["prot_atom_icode"]]
    resnames_atom = [str(value).upper() for value in atom_payload["prot_atom_resname"]]
    atom_res_index = np.asarray(atom_payload["prot_atom_res_index"], dtype=np.int64).reshape(-1)
    residue_chain, residue_resseq, residue_icode = [], [], []
    residue_resname_raw, residue_resname = [], []
    for residue_index, table in enumerate(atom_tables):
        if not table:
            raise ValueError(f"PT_V2_PROTEIN_RESIDUE_WITHOUT_ATOMS:{residue_index}")
        values = {
            (chains[index], int(resseq_atom[index]), icodes_atom[index], resnames_atom[index])
            for index in table.values()
        }
        if len(values) != 1:
            raise ValueError(f"PT_V2_PROTEIN_RESIDUE_IDENTITY_INCONSISTENT:{residue_index}")
        chain, resseq, icode, resname = next(iter(values))
        apo_residue = apo_residues[residue_index]
        if (chain, resseq, icode, resname) != (
            apo_residue.chain, apo_residue.resseq, apo_residue.icode, apo_residue.resname,
        ):
            raise ValueError(f"PT_V2_PROTEIN_ATOM_RESIDUE_IDENTITY_APO_MISMATCH:{residue_index}")
        residue_chain.append(chain)
        residue_resseq.append(resseq)
        residue_icode.append(icode)
        residue_resname_raw.append(apo_residue.resname_raw)
        fields = str(res_ids[residue_index]).split(":")
        if len(fields) != 4:
            raise ValueError(
                f"PT_V2_PROTEIN_RESIDUE_ID_FORMAT:{res_ids[residue_index]}"
            )
        residue_resname.append(str(fields[3]).upper())

    segment_by_key = _parse_segments(Path(apo_pdb).expanduser().resolve())
    segment_ids = []
    for key in zip(residue_chain, residue_resseq, residue_icode):
        if key not in segment_by_key:
            raise ValueError(f"PT_V2_PROTEIN_RESIDUE_NOT_FOUND_IN_APO_PDB:{key}")
        segment_ids.append(int(segment_by_key[key]))

    # The legacy atom cache is retained only as an atom/feature producer. Its
    # proximity-derived graph must not decide PT V2 action or supervision masks.
    atom_payload = {**atom_payload, **build_apo_protein_bonds(
        atom_payload, apo_pdb=Path(apo_pdb).expanduser().resolve()
    )}
    bond_index = np.asarray(atom_payload["prot_atom_bond_index"], dtype=np.int64)
    if bond_index.ndim != 2 or bond_index.shape[0] != 2:
        raise ValueError("PT_V2_PROTEIN_BOND_INDEX_SHAPE")
    adjacency = [set() for _ in range(n_atom)]
    bond_pairs: set[tuple[int, int]] = set()
    for a, b in bond_index.T.tolist():
        a, b = int(a), int(b)
        if a < 0 or b < 0 or a >= n_atom or b >= n_atom or a == b:
            raise ValueError("PT_V2_PROTEIN_BOND_INDEX_OUT_OF_RANGE")
        adjacency[a].add(b)
        adjacency[b].add(a)
        bond_pairs.add(tuple(sorted((a, b))))

    peptide_res: list[tuple[int, int]] = []
    peptide_atom: list[tuple[int, int]] = []
    chain_break_after = np.ones((n_res,), dtype=np.uint8)
    chain_break_after[-1:] = 1
    for left in range(max(0, n_res - 1)):
        right = left + 1
        key_left = (residue_chain[left], residue_resseq[left], residue_icode[left])
        key_right = (residue_chain[right], residue_resseq[right], residue_icode[right])
        same_observed_polymer = (
            segment_ids[left] == segment_ids[right]
            and _sequence_adjacent(key_left, key_right)
        )
        if not same_observed_polymer:
            continue
        if "C" not in atom_tables[left] or "N" not in atom_tables[right]:
            continue
        c_index, n_index = atom_tables[left]["C"], atom_tables[right]["N"]
        if tuple(sorted((c_index, n_index))) not in bond_pairs:
            # A numbering-adjacent pair without a covalent bond is a chain gap,
            # not permission to fabricate a peptide bond.  A near-geometry pair
            # missing from the atom graph, however, is an internal builder bug.
            c_n_distance = float(np.linalg.norm(positions[c_index] - positions[n_index]))
            if c_n_distance <= 1.9:
                raise ValueError(
                    f"PT_V2_PEPTIDE_NEAR_BOND_MISSING:{left}:{right}:distance={c_n_distance:.4f}"
                )
            continue
        peptide_res.append((left, right))
        peptide_atom.append((c_index, n_index))
        chain_break_after[left] = 0

    disulfide_res = np.zeros((n_res,), dtype=np.uint8)
    crosslink_res = np.zeros((n_res,), dtype=np.uint8)
    names = [str(value).strip() for value in atom_payload["prot_atom_name"]]
    peptide_bonds = {tuple(sorted(edge)) for edge in peptide_atom}
    for a, b in bond_pairs:
        ra, rb = int(atom_res_index[a]), int(atom_res_index[b])
        if ra == rb or (a, b) in peptide_bonds:
            continue
        if names[a] == names[b] == "SG" and residue_resname[ra] == residue_resname[rb] == "CYS":
            disulfide_res[ra] = disulfide_res[rb] = 1
        else:
            crosslink_res[ra] = crosslink_res[rb] = 1

    frame_r = np.tile(np.eye(3, dtype=np.float32), (n_res, 1, 1))
    frame_t = np.zeros((n_res, 3), dtype=np.float32)
    frame_valid = np.zeros((n_res,), dtype=np.uint8)
    for residue_index, table in enumerate(atom_tables):
        if all(name in table for name in ("N", "CA", "C")):
            rotation, translation, valid = _frame(
                positions[table["N"]], positions[table["CA"]], positions[table["C"]]
            )
            if valid:
                frame_r[residue_index], frame_t[residue_index], frame_valid[residue_index] = rotation, translation, 1
    modified = np.asarray([r.is_modified for r in apo_residues], dtype=np.uint8)
    frame_action = (frame_valid.astype(bool) & ~crosslink_res.astype(bool) & ~disulfide_res.astype(bool)).astype(np.uint8)

    chi_res_index: list[int] = []
    chi_order: list[int] = []
    chi_quad: list[list[int]] = []
    chi_axis: list[list[int]] = []
    chi_group_ptr = [0]
    chi_group_index: list[int] = []
    chi_apo_rad: list[float] = []
    chi_period_rad: list[float] = []
    chi_symmetry_class: list[int] = []
    chi_input_valid: list[int] = []
    chi_action_valid: list[int] = []
    for residue_index, (resname, table) in enumerate(zip(residue_resname, atom_tables)):
        for order, quad_names in enumerate(_CHI_TEMPLATES.get(resname, ()), start=1):
            if not all(name in table for name in quad_names):
                continue
            quad = [int(table[name]) for name in quad_names]
            axis = [quad[1], quad[2]]
            if tuple(sorted(axis)) not in bond_pairs:
                raise ValueError(f"PT_V2_CHI_AXIS_NOT_BONDED:res={residue_index}:chi={order}")
            angle = _dihedral_rad(positions[np.asarray(quad, dtype=np.int64)])
            component = _component_without_axis(adjacency, axis[1], (axis[0], axis[1]))
            symmetry_class = int(_SYMMETRY_CLASS.get((resname, order), 0))
            safe = (
                axis[0] not in component
                and len(component) > 0
                and resname != "PRO"
                and not disulfide_res[residue_index]
                and not crosslink_res[residue_index]
                and not modified[residue_index]
            )
            group = sorted(component) if safe else []
            chi_res_index.append(residue_index)
            chi_order.append(order)
            chi_quad.append(quad)
            chi_axis.append(axis)
            chi_group_index.extend(group)
            chi_group_ptr.append(len(chi_group_index))
            chi_apo_rad.append(angle)
            chi_period_rad.append(math.pi if symmetry_class in _PI_PERIOD_CLASSES else 2.0 * math.pi)
            chi_symmetry_class.append(symmetry_class)
            chi_input_valid.append(1)
            chi_action_valid.append(int(safe))

    residue_order_uid = _uid("protresorder", res_ids)
    atom_keys = [
        f"{chains[i]}:{int(resseq_atom[i])}:{icodes_atom[i]}:{names[i]}"
        for i in range(n_atom)
    ]
    atom_order_uid = _uid("protatomorder", atom_keys)
    atom_out = dict(atom_payload)
    atom_out["prot_atom_pos_apo"] = np.asarray(atom_out.pop("prot_atom_pos"), dtype=np.float32)
    atom_out.update(
        {
            "protein_residue_order_uid": residue_order_uid,
            "protein_atom_order_uid": atom_order_uid,
            "prot_res_chain": residue_chain,
            "prot_res_resseq": np.asarray(residue_resseq, dtype=np.int64),
            "prot_res_icode": residue_icode,
            "prot_res_resname_raw": residue_resname_raw,
            "prot_res_resname": residue_resname,
            "prot_res_is_modified": modified,
            "prot_res_is_disulfide": disulfide_res,
            "prot_res_has_covalent_crosslink": crosslink_res,
            "prot_observed_segment_id": np.asarray(segment_ids, dtype=np.int64),
            "prot_peptide_res_pair_index": np.asarray(peptide_res, dtype=np.int64).T if peptide_res else np.zeros((2, 0), dtype=np.int64),
            "prot_peptide_atom_pair_index": np.asarray(peptide_atom, dtype=np.int64).T if peptide_atom else np.zeros((2, 0), dtype=np.int64),
            "prot_chain_break_after": chain_break_after,
        }
    )
    flex_out = {
        "protein_geometry_input_protocol": PROTEIN_GEOMETRY_INPUT_PROTOCOL,
        "protein_residue_order_uid": residue_order_uid,
        "protein_atom_order_uid": atom_order_uid,
        "prot_res_ids": res_ids,
        "prot_res_frame_apo_R": frame_r,
        "prot_res_frame_apo_t": frame_t,
        "prot_res_frame_input_valid": frame_valid,
        "prot_res_frame_action_valid": frame_action,
        "prot_chi_res_index": np.asarray(chi_res_index, dtype=np.int64),
        "prot_chi_order": np.asarray(chi_order, dtype=np.int64),
        "prot_chi_quad": np.asarray(chi_quad, dtype=np.int64).reshape(-1, 4),
        "prot_chi_axis": np.asarray(chi_axis, dtype=np.int64).reshape(-1, 2),
        "prot_chi_group_ptr": np.asarray(chi_group_ptr, dtype=np.int64),
        "prot_chi_group_index": np.asarray(chi_group_index, dtype=np.int64),
        "prot_chi_apo_rad": np.asarray(chi_apo_rad, dtype=np.float32),
        "prot_chi_period_rad": np.asarray(chi_period_rad, dtype=np.float32),
        "prot_chi_symmetry_class": np.asarray(chi_symmetry_class, dtype=np.int64),
        "prot_chi_input_valid": np.asarray(chi_input_valid, dtype=np.uint8),
        "prot_chi_action_valid": np.asarray(chi_action_valid, dtype=np.uint8),
    }
    validate_protein_geometry_input(atom_out, flex_out)
    return atom_out, flex_out


def validate_protein_geometry_input(atom_payload: Mapping[str, Any], flex_payload: Mapping[str, Any]) -> None:
    if str(flex_payload.get("protein_geometry_input_protocol", "")) != PROTEIN_GEOMETRY_INPUT_PROTOCOL:
        raise ValueError("PT_V2_PROTEIN_GEOMETRY_PROTOCOL_MISMATCH:rebuild_required")
    if str(atom_payload.get("prot_atom_bond_protocol", "")) != PROTEIN_BOND_PROTOCOL:
        raise ValueError("PT_V2_PROTEIN_BOND_PROTOCOL_MISMATCH:rebuild_required")
    n_res = len(atom_payload["prot_res_ids"])
    n_atom = int(np.asarray(atom_payload["prot_atom_pos_apo"]).shape[0])
    n_chi = int(np.asarray(flex_payload["prot_chi_res_index"]).size)
    if tuple(np.asarray(atom_payload["prot_atom_pos_apo"]).shape) != (n_atom, 3):
        raise ValueError("PT_V2_PROTEIN_ATOM_POSITION_SHAPE")
    for key in (
        "prot_atom_name",
        "prot_atom_chain",
        "prot_atom_resseq",
        "prot_atom_icode",
        "prot_atom_resname",
        "prot_atom_res_index",
    ):
        if len(atom_payload[key]) != n_atom:
            raise ValueError(f"PT_V2_PROTEIN_ATOM_FIELD_LENGTH:{key}")
    for key in (
        "prot_observed_segment_id",
        "prot_chain_break_after",
        "prot_res_is_modified",
        "prot_res_is_disulfide",
        "prot_res_has_covalent_crosslink",
    ):
        if tuple(np.asarray(atom_payload[key]).shape) != (n_res,):
            raise ValueError(f"PT_V2_PROTEIN_RESIDUE_FIELD_SHAPE:{key}")
    peptide_res = np.asarray(
        atom_payload["prot_peptide_res_pair_index"], dtype=np.int64
    )
    peptide_atom = np.asarray(
        atom_payload["prot_peptide_atom_pair_index"], dtype=np.int64
    )
    if peptide_res.ndim != 2 or peptide_res.shape[0] != 2:
        raise ValueError("PT_V2_PEPTIDE_RES_PAIR_SHAPE")
    if peptide_atom.shape != peptide_res.shape:
        raise ValueError("PT_V2_PEPTIDE_ATOM_PAIR_SHAPE")
    if peptide_res.size and (
        int(peptide_res.min()) < 0 or int(peptide_res.max()) >= n_res
    ):
        raise ValueError("PT_V2_PEPTIDE_RES_PAIR_RANGE")
    if peptide_atom.size and (
        int(peptide_atom.min()) < 0 or int(peptide_atom.max()) >= n_atom
    ):
        raise ValueError("PT_V2_PEPTIDE_ATOM_PAIR_RANGE")
    atom_names = [str(value).strip() for value in atom_payload["prot_atom_name"]]
    atom_res_index = np.asarray(atom_payload["prot_atom_res_index"], dtype=np.int64)
    bonds = np.asarray(atom_payload["prot_atom_bond_index"], dtype=np.int64)
    if bonds.ndim != 2 or bonds.shape[0] != 2 or (bonds.size and (bonds.min() < 0 or bonds.max() >= n_atom)):
        raise ValueError("PT_V2_PROTEIN_BOND_INDEX_INVALID")
    sources = list(atom_payload["prot_atom_bond_source"])
    if len(sources) != bonds.shape[1]:
        raise ValueError("PT_V2_PROTEIN_BOND_SOURCE_LENGTH")
    explicit = {"pdb_conect", "pdb_link", "pdb_ssbond", "disulfide_geometry"}
    peptide_edges = {tuple(sorted(edge)) for edge in peptide_atom.T.tolist()}
    seen_bonds: set[tuple[int, int]] = set()
    for (a, b), source in zip(bonds.T.tolist(), sources):
        edge = tuple(sorted((a, b)))
        if a == b or edge in seen_bonds:
            raise ValueError("PT_V2_PROTEIN_DUPLICATE_OR_SELF_BOND")
        seen_bonds.add(edge)
        if source not in explicit | {"residue_template", "peptide_sequence"}:
            raise ValueError("PT_V2_PROTEIN_BOND_SOURCE_INVALID")
        if source == "peptide_sequence" and edge not in peptide_edges:
            raise ValueError("PT_V2_PROTEIN_PEPTIDE_SOURCE_MISMATCH")
        if source == "residue_template":
            resname = str(atom_payload["prot_atom_resname"][a])
            template = RES_EXTRA_BONDS.get(resname, []) + [("N", "CA"), ("CA", "C"), ("C", "O"), ("C", "OXT")]
            if atom_res_index[a] != atom_res_index[b] or frozenset((atom_names[a], atom_names[b])) not in {frozenset(e) for e in template}:
                raise ValueError("PT_V2_PROTEIN_TEMPLATE_BOND_MISMATCH")
    if not peptide_edges <= seen_bonds:
        raise ValueError("PT_V2_PEPTIDE_BOND_MISSING")
    expected_crosslink, expected_disulfide = np.zeros(n_res, dtype=bool), np.zeros(n_res, dtype=bool)
    for a, b in seen_bonds - peptide_edges:
        ra, rb = int(atom_res_index[a]), int(atom_res_index[b])
        if ra == rb:
            continue
        is_ss = atom_names[a] == atom_names[b] == "SG" and all(
            str(atom_payload["prot_atom_resname"][i]) == "CYS" for i in (a, b)
        )
        flags = expected_disulfide if is_ss else expected_crosslink
        flags[ra] = flags[rb] = True
    for key, expected in (("prot_res_has_covalent_crosslink", expected_crosslink), ("prot_res_is_disulfide", expected_disulfide)):
        if not np.array_equal(_binary_mask(atom_payload[key], size=n_res, key=key), expected):
            raise ValueError(f"PT_V2_PROTEIN_SPECIAL_BOND_MASK_MISMATCH:{key}")
    break_after = np.asarray(atom_payload["prot_chain_break_after"], dtype=np.uint8)
    expected_nonbreak: set[int] = set()
    for (left, right), (c_index, n_index) in zip(
        peptide_res.T.tolist(), peptide_atom.T.tolist()
    ):
        left, right, c_index, n_index = map(
            int, (left, right, c_index, n_index)
        )
        if right != left + 1 or left in expected_nonbreak:
            raise ValueError("PT_V2_PEPTIDE_RES_PAIR_ORDER")
        if (
            atom_names[c_index] != "C"
            or atom_names[n_index] != "N"
            or int(atom_res_index[c_index]) != left
            or int(atom_res_index[n_index]) != right
        ):
            raise ValueError("PT_V2_PEPTIDE_ATOM_RESIDUE_BINDING")
        expected_nonbreak.add(left)
    observed_nonbreak = set(np.flatnonzero(break_after == 0).tolist())
    if observed_nonbreak != expected_nonbreak or (n_res and int(break_after[-1]) != 1):
        raise ValueError("PT_V2_CHAIN_BREAK_PEPTIDE_MISMATCH")
    if str(atom_payload["protein_residue_order_uid"]) != str(
        flex_payload["protein_residue_order_uid"]
    ) or str(atom_payload["protein_atom_order_uid"]) != str(
        flex_payload["protein_atom_order_uid"]
    ):
        raise ValueError("PT_V2_PROTEIN_INPUT_ORDER_UID_MISMATCH")
    for key, shape in {
        "prot_res_frame_apo_R": (n_res, 3, 3),
        "prot_res_frame_apo_t": (n_res, 3),
        "prot_res_frame_input_valid": (n_res,),
        "prot_res_frame_action_valid": (n_res,),
        "prot_chi_order": (n_chi,),
        "prot_chi_quad": (n_chi, 4),
        "prot_chi_axis": (n_chi, 2),
        "prot_chi_group_ptr": (n_chi + 1,),
        "prot_chi_apo_rad": (n_chi,),
        "prot_chi_period_rad": (n_chi,),
        "prot_chi_symmetry_class": (n_chi,),
        "prot_chi_input_valid": (n_chi,),
        "prot_chi_action_valid": (n_chi,),
    }.items():
        arr = np.asarray(flex_payload[key])
        if tuple(arr.shape) != shape:
            raise ValueError(f"PT_V2_PROTEIN_GEOMETRY_SHAPE:{key}:{arr.shape}:{shape}")
    for key in ("prot_res_frame_apo_R", "prot_res_frame_apo_t", "prot_chi_apo_rad", "prot_chi_period_rad"):
        _finite(np.asarray(flex_payload[key]), key=key)
    if np.any(np.asarray(flex_payload["prot_chi_period_rad"]) <= 0):
        raise ValueError("PT_V2_CHI_PERIOD_NONPOSITIVE")
    for key, upper in (("prot_chi_res_index", n_res), ("prot_chi_quad", n_atom), ("prot_chi_axis", n_atom), ("prot_chi_group_index", n_atom)):
        arr = np.asarray(flex_payload[key], dtype=np.int64).reshape(-1)
        if arr.size and (int(arr.min()) < 0 or int(arr.max()) >= upper):
            raise ValueError(f"PT_V2_PROTEIN_GEOMETRY_INDEX_RANGE:{key}")
    for i, (res, order) in enumerate(zip(flex_payload["prot_chi_res_index"], flex_payload["prot_chi_order"])):
        resname = str(atom_payload["prot_res_ids"][int(res)]).split(":")[-1]
        symmetry = int(_SYMMETRY_CLASS.get((resname, int(order)), 0))
        period = math.pi if symmetry in _PI_PERIOD_CLASSES else 2 * math.pi
        if int(flex_payload["prot_chi_symmetry_class"][i]) != symmetry or not np.isclose(float(flex_payload["prot_chi_period_rad"][i]), period, atol=1e-6):
            raise ValueError("PT_V2_CHI_PERIOD_RESIDUE_CONTRACT_MISMATCH")
    ptr = np.asarray(flex_payload["prot_chi_group_ptr"], dtype=np.int64)
    if ptr[0] != 0 or np.any(ptr[1:] < ptr[:-1]) or int(ptr[-1]) != int(np.asarray(flex_payload["prot_chi_group_index"]).size):
        raise ValueError("PT_V2_CHI_GROUP_CSR_INVALID")
    if np.any(np.asarray(flex_payload["prot_res_frame_action_valid"], dtype=bool) & ~np.asarray(flex_payload["prot_res_frame_input_valid"], dtype=bool)):
        raise ValueError("PT_V2_FRAME_ACTION_EXCEEDS_INPUT_VALID")
    expected_frame_action = np.asarray(flex_payload["prot_res_frame_input_valid"], dtype=bool) & ~expected_crosslink & ~expected_disulfide
    if not np.array_equal(_binary_mask(flex_payload["prot_res_frame_action_valid"], size=n_res, key="frame_action"), expected_frame_action):
        raise ValueError("PT_V2_FRAME_ACTION_COVALENT_MASK_MISMATCH")
    if np.any(np.asarray(flex_payload["prot_chi_action_valid"], dtype=bool) & ~np.asarray(flex_payload["prot_chi_input_valid"], dtype=bool)):
        raise ValueError("PT_V2_CHI_ACTION_EXCEEDS_INPUT_VALID")
    group_ptr = np.asarray(flex_payload["prot_chi_group_ptr"], dtype=np.int64)
    group_size = group_ptr[1:] - group_ptr[:-1]
    if np.any(
        np.asarray(flex_payload["prot_chi_action_valid"], dtype=bool)
        & (group_size <= 0)
    ):
        raise ValueError("PT_V2_CHI_ACTION_WITHOUT_ROTATING_GROUP")


def build_strict_protein_targets(
    *,
    atom_input: Mapping[str, Any],
    flex_input: Mapping[str, Any],
    alignment: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    n_res = len(atom_input["prot_res_ids"])
    n_atom = int(np.asarray(atom_input["prot_atom_pos_apo"]).shape[0])
    n_chi = int(np.asarray(flex_input["prot_chi_res_index"]).size)
    if [str(value) for value in alignment["graph_res_keys"]] != [":".join(str(value).split(":")[:3]) for value in atom_input["prot_res_ids"]]:
        raise ValueError("PT_V2_TARGET_RESIDUE_ORDER_MISMATCH")
    target_atom_pos = _array(alignment["protein_atom_pos_holo_aligned"], dtype=np.float32, shape=(n_atom, 3), key="protein_atom_pos_holo_aligned")
    target_atom_valid = _array(alignment["protein_atom_holo_valid"], dtype=np.uint8, shape=(n_atom,), key="protein_atom_holo_valid")
    _finite(target_atom_pos[target_atom_valid.astype(bool)], key="target_prot_atom_pos_holo_aligned")
    apo_r = _array(flex_input["prot_res_frame_apo_R"], dtype=np.float32, shape=(n_res, 3, 3), key="prot_res_frame_apo_R")
    apo_t = _array(flex_input["prot_res_frame_apo_t"], dtype=np.float32, shape=(n_res, 3), key="prot_res_frame_apo_t")
    input_frame_valid = _array(flex_input["prot_res_frame_input_valid"], dtype=np.uint8, shape=(n_res,), key="prot_res_frame_input_valid")
    _, atom_tables, _ = _atom_tables({**atom_input, "prot_atom_pos": atom_input["prot_atom_pos_apo"]})
    target_r = np.tile(np.eye(3, dtype=np.float32), (n_res, 1, 1))
    target_t = np.zeros((n_res, 3), dtype=np.float32)
    frame_valid = np.zeros((n_res,), dtype=np.uint8)
    delta_t = np.zeros((n_res, 3), dtype=np.float32)
    delta_r = np.zeros((n_res, 3), dtype=np.float32)
    for residue_index, table in enumerate(atom_tables):
        if not input_frame_valid[residue_index] or not all(name in table for name in ("N", "CA", "C")):
            continue
        indices = [table["N"], table["CA"], table["C"]]
        if not bool(target_atom_valid[np.asarray(indices)].all()):
            continue
        rotation, translation, valid = _frame(*(target_atom_pos[index] for index in indices))
        if not valid:
            continue
        target_r[residue_index], target_t[residue_index], frame_valid[residue_index] = rotation, translation, 1
        delta_t[residue_index] = translation - apo_t[residue_index]
        delta_r[residue_index] = _rotmat_to_rotvec(rotation @ apo_r[residue_index].T)

    chi_quad = _array(flex_input["prot_chi_quad"], dtype=np.int64, shape=(n_chi, 4), key="prot_chi_quad")
    chi_apo = _array(flex_input["prot_chi_apo_rad"], dtype=np.float32, shape=(n_chi,), key="prot_chi_apo_rad")
    chi_period = _array(flex_input["prot_chi_period_rad"], dtype=np.float32, shape=(n_chi,), key="prot_chi_period_rad")
    chi_target = np.zeros((n_chi,), dtype=np.float32)
    chi_delta = np.zeros((n_chi,), dtype=np.float32)
    chi_valid = np.zeros((n_chi,), dtype=np.uint8)
    for chi_index, quad in enumerate(chi_quad):
        if not bool(target_atom_valid[quad].all()):
            continue
        angle = _dihedral_rad(target_atom_pos[quad])
        chi_target[chi_index] = angle
        chi_delta[chi_index] = _wrap_period(angle - float(chi_apo[chi_index]), float(chi_period[chi_index]))
        chi_valid[chi_index] = 1
    frame_loss_weight = (
        frame_valid.astype(bool)
        & np.asarray(flex_input["prot_res_frame_action_valid"], dtype=bool)
    ).astype(np.float32)
    chi_loss_weight = (
        chi_valid.astype(bool)
        & np.asarray(flex_input["prot_chi_action_valid"], dtype=bool)
    ).astype(np.float32)
    endpoint = {
        "protein_endpoint_target_protocol": PROTEIN_ENDPOINT_TARGET_PROTOCOL,
        "protein_residue_order_uid": str(atom_input["protein_residue_order_uid"]),
        "protein_atom_order_uid": str(atom_input["protein_atom_order_uid"]),
        "target_prot_atom_pos_holo_aligned": target_atom_pos,
        "target_prot_atom_valid": target_atom_valid,
        "target_res_frame_R": target_r,
        "target_res_frame_t": target_t,
        "target_res_frame_delta_trans": delta_t,
        "target_res_frame_delta_rotvec": delta_r,
        "target_res_frame_valid": frame_valid,
        "target_res_frame_loss_weight": frame_loss_weight,
        "target_chi_rad": chi_target,
        "target_chi_delta_rad": chi_delta,
        "target_chi_valid": chi_valid,
        "target_chi_loss_weight": chi_loss_weight,
    }
    stable_mask = _array(alignment["stable_core_mask"], dtype=np.uint8, shape=(n_res,), key="stable_core_mask")
    common_mask = _array(alignment["common_res_mask"], dtype=np.uint8, shape=(n_res,), key="common_res_mask")
    provenance = {
        "target_alignment_protocol": TARGET_ALIGNMENT_PROTOCOL,
        "alignment_visibility": "TARGET_ONLY_ALIGNMENT_GAUGE",
        "target_alignment_R": _array(alignment["holo_to_apo_R"], dtype=np.float32, shape=(3, 3), key="holo_to_apo_R"),
        "target_alignment_t": _array(alignment["holo_to_apo_t"], dtype=np.float32, shape=(3,), key="holo_to_apo_t"),
        "target_alignment_valid": np.asarray([int(np.asarray(alignment["stable_core_valid"]).reshape(-1)[0])], dtype=np.uint8),
        "target_stable_core_mask": stable_mask,
        "target_mapping_confidence": common_mask.astype(np.float32),
        "target_mapped_holo_res_keys": [str(value) for value in alignment["mapped_holo_res_keys"]],
        "target_mapping_method": str(alignment["mapping_method"]),
        "target_mapping_assembly_evidence": dict(alignment.get("mapping_assembly_evidence", {})),
    }
    validate_protein_targets(atom_input, flex_input, endpoint, provenance)
    return endpoint, provenance


def validate_protein_targets(
    atom_input: Mapping[str, Any],
    flex_input: Mapping[str, Any],
    endpoint: Mapping[str, Any],
    provenance: Mapping[str, Any],
) -> None:
    if str(endpoint.get("protein_endpoint_target_protocol", "")) != PROTEIN_ENDPOINT_TARGET_PROTOCOL:
        raise ValueError("PT_V2_PROTEIN_ENDPOINT_PROTOCOL_MISMATCH:rebuild_required")
    n_res = len(atom_input["prot_res_ids"])
    n_atom = int(np.asarray(atom_input["prot_atom_pos_apo"]).shape[0])
    n_chi = int(np.asarray(flex_input["prot_chi_res_index"]).size)
    shapes = {
        "target_prot_atom_pos_holo_aligned": (n_atom, 3),
        "target_prot_atom_valid": (n_atom,),
        "target_res_frame_R": (n_res, 3, 3),
        "target_res_frame_t": (n_res, 3),
        "target_res_frame_delta_trans": (n_res, 3),
        "target_res_frame_delta_rotvec": (n_res, 3),
        "target_res_frame_valid": (n_res,),
        "target_res_frame_loss_weight": (n_res,),
        "target_chi_rad": (n_chi,),
        "target_chi_delta_rad": (n_chi,),
        "target_chi_valid": (n_chi,),
        "target_chi_loss_weight": (n_chi,),
    }
    for key, shape in shapes.items():
        arr = np.asarray(endpoint[key])
        if tuple(arr.shape) != shape:
            raise ValueError(f"PT_V2_PROTEIN_TARGET_SHAPE:{key}:{arr.shape}:{shape}")
    for key in ("target_res_frame_R", "target_res_frame_t", "target_res_frame_delta_trans", "target_res_frame_delta_rotvec", "target_chi_rad", "target_chi_delta_rad"):
        _finite(np.asarray(endpoint[key]), key=key)
    frame_valid = np.asarray(endpoint["target_res_frame_valid"], dtype=bool)
    chi_valid = np.asarray(endpoint["target_chi_valid"], dtype=bool)
    expected_frame_loss = frame_valid & np.asarray(
        flex_input["prot_res_frame_action_valid"], dtype=bool
    )
    expected_chi_loss = chi_valid & np.asarray(
        flex_input["prot_chi_action_valid"], dtype=bool
    )
    if not np.array_equal(np.asarray(endpoint["target_res_frame_loss_weight"]) > 0, expected_frame_loss):
        raise ValueError("PT_V2_FRAME_LOSS_WEIGHT_MASK_MISMATCH")
    if not np.array_equal(np.asarray(endpoint["target_chi_loss_weight"]) > 0, expected_chi_loss):
        raise ValueError("PT_V2_CHI_LOSS_WEIGHT_MASK_MISMATCH")
    if np.any(frame_valid & ~np.asarray(flex_input["prot_res_frame_input_valid"], dtype=bool)):
        raise ValueError("PT_V2_FRAME_TARGET_EXCEEDS_INPUT_VALID")
    if np.any(chi_valid & ~np.asarray(flex_input["prot_chi_input_valid"], dtype=bool)):
        raise ValueError("PT_V2_CHI_TARGET_EXCEEDS_INPUT_VALID")
    for index in np.flatnonzero(chi_valid):
        expected_delta = _wrap_period(
            float(endpoint["target_chi_rad"][index]) - float(flex_input["prot_chi_apo_rad"][index]),
            float(flex_input["prot_chi_period_rad"][index]),
        )
        error = _wrap_period(float(endpoint["target_chi_delta_rad"][index]) - expected_delta,
                             float(flex_input["prot_chi_period_rad"][index]))
        if abs(error) > 1e-5:
            raise ValueError("PT_V2_CHI_TARGET_DELTA_PERIOD_MISMATCH")
    if tuple(np.asarray(provenance["target_alignment_R"]).shape) != (3, 3) or tuple(np.asarray(provenance["target_alignment_t"]).shape) != (3,):
        raise ValueError("PT_V2_ALIGNMENT_TARGET_SHAPE")
    if str(provenance.get("alignment_visibility", "")) != "TARGET_ONLY_ALIGNMENT_GAUGE":
        raise ValueError("PT_V2_ALIGNMENT_TARGET_VISIBILITY_MISMATCH")
