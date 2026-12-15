from __future__ import annotations

"""Energy sidecar feature extraction.

This module extracts *pose-independent* per-atom parameters for later
energy/scoring (AutoDock-like terms, simplified). It does NOT compute
energies; those depend on the current pose and should be evaluated
at runtime.

Design goals
- Keep the main graph cache small and stable.
- Keep energy parameters optional, versioned, and easy to regenerate.
- Be robust to missing atoms / non-standard residues: expose masks.
"""

from pathlib import Path
from typing import Dict, List

import numpy as np

# RDKit is required for ligand charges and feature perception.
try:
    from rdkit import Chem
    from rdkit.Chem import ChemicalFeatures
    from rdkit import RDConfig
    from rdkit.Chem import rdPartialCharges
except Exception:  # pragma: no cover
    Chem = None
    ChemicalFeatures = None
    RDConfig = None
    rdPartialCharges = None

from multiflowdock.chemistry.protein import parse_pdb_residues


# ---------------------------
# Basic element parameters (coarse defaults)
# ---------------------------
_VDW_R: Dict[str, float] = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "SE": 1.90,
    # common ions (if they slip through cleaning)
    "ZN": 1.39,
    "MG": 1.73,
    "CA": 1.94,
    "NA": 2.27,
}

# Very coarse epsilon table (kcal/mol-ish). Replace with your own.
_EPS: Dict[str, float] = {
    "H": 0.044,
    "C": 0.105,
    "N": 0.069,
    "O": 0.060,
    "F": 0.050,
    "P": 0.200,
    "S": 0.274,
    "CL": 0.227,
    "BR": 0.251,
    "I": 0.399,
    "SE": 0.291,
    "ZN": 0.050,
    "MG": 0.050,
    "CA": 0.050,
    "NA": 0.050,
}


def _norm_element(e: str) -> str:
    e = (e or "").strip().upper()
    if not e:
        return "X"
    if len(e) == 2:
        return e[0] + e[1]
    return e


def _element_from_pdb(line: str) -> str:
    """Best-effort element parsing from a PDB ATOM line."""
    # Standard PDB element column is 77-78 (0-index 76:78)
    if len(line) >= 78:
        elem = line[76:78].strip()
        if elem:
            return _norm_element(elem)
    # Fallback: infer from atom name
    atom = line[12:16].strip()
    if not atom:
        return "X"
    a = "".join([c for c in atom if c.isalpha()]).upper()
    if len(a) >= 2 and a[:2] in ("CL", "BR", "NA", "CA", "MG", "ZN", "SE"):
        return a[:2]
    return a[0]


def _vdw_r(elem: str) -> float:
    return float(_VDW_R.get(_norm_element(elem), 1.80))


def _eps(elem: str) -> float:
    return float(_EPS.get(_norm_element(elem), 0.10))


# ---------------------------
# Ligand: charges + donor/acceptor + vdW
# ---------------------------
def _get_feature_factory():
    if ChemicalFeatures is None or RDConfig is None:
        return None
    fdef = str(Path(RDConfig.RDDataDir) / "BaseFeatures.fdef")
    try:
        return ChemicalFeatures.BuildFeatureFactory(fdef)
    except Exception:
        return None


def ligand_sidecar_from_mol(mol) -> dict:
    """Return per-atom ligand parameters.

    Output keys:
        lig_elem: list[str] length N
        lig_charge: float32 [N] (Gasteiger; 0 if unavailable)
        lig_vdw_r: float32 [N]
        lig_vdw_eps: float32 [N]
        lig_is_donor: uint8 [N]
        lig_is_acceptor: uint8 [N]
        lig_dir_ref: int32 [N,2] neighbor refs for geometry (optional)
    """
    if Chem is None or rdPartialCharges is None:
        raise RuntimeError("RDKit is required for ligand sidecar extraction.")

    mol = Chem.Mol(mol)
    if mol.GetNumConformers() == 0:
        raise ValueError("Ligand mol has no conformer.")
    n = mol.GetNumAtoms()

    elems: List[str] = []
    vdw_r = np.zeros((n,), dtype=np.float32)
    vdw_eps = np.zeros((n,), dtype=np.float32)
    for i, a in enumerate(mol.GetAtoms()):
        e = a.GetSymbol().upper()
        elems.append(e)
        try:
            pt = Chem.GetPeriodicTable()
            r = float(pt.GetRvdw(a.GetAtomicNum()))
        except Exception:
            r = _vdw_r(e)
        vdw_r[i] = r
        vdw_eps[i] = _eps(e)

    charges = np.zeros((n,), dtype=np.float32)
    try:
        rdPartialCharges.ComputeGasteigerCharges(mol)
        for i, a in enumerate(mol.GetAtoms()):
            try:
                charges[i] = float(a.GetProp("_GasteigerCharge"))
            except Exception:
                charges[i] = 0.0
        charges = np.nan_to_num(charges, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    except Exception:
        pass

    is_d = np.zeros((n,), dtype=np.uint8)
    is_a = np.zeros((n,), dtype=np.uint8)
    ff = _get_feature_factory()
    if ff is not None:
        try:
            feats = ff.GetFeaturesForMol(mol)
            for ft in feats:
                fam = ft.GetFamily()
                for idx in ft.GetAtomIds():
                    if fam == "Donor":
                        is_d[int(idx)] = 1
                    elif fam == "Acceptor":
                        is_a[int(idx)] = 1
        except Exception:
            pass

    dir_ref = np.full((n, 2), -1, dtype=np.int32)
    for i, a in enumerate(mol.GetAtoms()):
        nbrs = [nb.GetIdx() for nb in a.GetNeighbors() if nb.GetAtomicNum() > 1]
        if len(nbrs) >= 1:
            dir_ref[i, 0] = int(nbrs[0])
        if len(nbrs) >= 2:
            dir_ref[i, 1] = int(nbrs[1])

    return {
        "lig_elem": elems,
        "lig_charge": charges,
        "lig_vdw_r": vdw_r,
        "lig_vdw_eps": vdw_eps,
        "lig_is_donor": is_d,
        "lig_is_acceptor": is_a,
        "lig_dir_ref": dir_ref,
    }


# ---------------------------
# Protein: heavy-atom list + simple donor/acceptor + coarse charge
# ---------------------------
_PROT_ACCEPTOR = {
    ("*", "O"),
    ("ASP", "OD1"), ("ASP", "OD2"),
    ("GLU", "OE1"), ("GLU", "OE2"),
    ("ASN", "OD1"),
    ("GLN", "OE1"),
    ("SER", "OG"),
    ("THR", "OG1"),
    ("TYR", "OH"),
    ("CYS", "SG"),
    ("HIS", "ND1"), ("HIS", "NE2"),
}

_PROT_DONOR = {
    ("*", "N"),
    ("LYS", "NZ"),
    ("ARG", "NE"), ("ARG", "NH1"), ("ARG", "NH2"),
    ("ASN", "ND2"),
    ("GLN", "NE2"),
    ("SER", "OG"),
    ("THR", "OG1"),
    ("TYR", "OH"),
    ("CYS", "SG"),
    ("HIS", "ND1"), ("HIS", "NE2"),
    ("TRP", "NE1"),
}

_PROT_CHARGE = {
    ("ASP", "OD1"): -0.5, ("ASP", "OD2"): -0.5,
    ("GLU", "OE1"): -0.5, ("GLU", "OE2"): -0.5,
    ("LYS", "NZ"): +1.0,
    ("ARG", "NH1"): +0.5, ("ARG", "NH2"): +0.5,
}


def protein_sidecar_from_pdb(pdb_path: str, keep_h: bool = False) -> dict:
    """Return protein atom parameters, aligned with residue graph indexing."""
    residues = parse_pdb_residues(pdb_path)
    if not residues:
        raise ValueError("No residues parsed from PDB for sidecar.")
    res_index = {(r.chain, int(r.resseq), r.icode): i for i, r in enumerate(residues)}
    resname_map = {i: r.resname for i, r in enumerate(residues)}

    pos: List[List[float]] = []
    elem: List[str] = []
    name: List[str] = []
    res_idx: List[int] = []
    is_d: List[int] = []
    is_a: List[int] = []
    charge: List[float] = []
    vdw_r: List[float] = []
    vdw_eps: List[float] = []

    in_model = False
    for line in Path(pdb_path).read_text(errors="ignore").splitlines():
        if line.startswith("MODEL"):
            in_model = True
            continue
        if in_model and line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM"):
            continue
        if len(line) < 54:
            continue

        atom_name = line[12:16].strip()
        chain = (line[21] or " ").strip() or "_"
        try:
            resseq = int(line[22:26])
        except Exception:
            continue
        icode = (line[26].strip() or "_")

        try:
            x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
        except Exception:
            continue

        e = _element_from_pdb(line)
        e_norm = _norm_element(e)
        if (not keep_h) and e_norm == "H":
            continue

        key = (chain, resseq, icode)
        if key not in res_index:
            continue
        ri = int(res_index[key])
        resn = resname_map.get(ri, "UNK")

        d = 1 if ((resn, atom_name) in _PROT_DONOR or ("*", atom_name) in _PROT_DONOR) else 0
        a = 1 if ((resn, atom_name) in _PROT_ACCEPTOR or ("*", atom_name) in _PROT_ACCEPTOR) else 0
        q = float(_PROT_CHARGE.get((resn, atom_name), 0.0))

        pos.append([x, y, z])
        elem.append(e_norm)
        name.append(atom_name)
        res_idx.append(ri)
        is_d.append(d)
        is_a.append(a)
        charge.append(q)
        vdw_r.append(_vdw_r(e_norm))
        vdw_eps.append(_eps(e_norm))

    if len(pos) == 0:
        raise ValueError("No protein atoms collected for sidecar (check cleaning).")

    return {
        "prot_atom_pos": np.asarray(pos, dtype=np.float32),
        "prot_atom_elem": elem,
        "prot_atom_name": name,
        "prot_atom_res_index": np.asarray(res_idx, dtype=np.int32),
        "prot_atom_is_donor": np.asarray(is_d, dtype=np.uint8),
        "prot_atom_is_acceptor": np.asarray(is_a, dtype=np.uint8),
        "prot_atom_charge": np.asarray(charge, dtype=np.float32),
        "prot_atom_vdw_r": np.asarray(vdw_r, dtype=np.float32),
        "prot_atom_vdw_eps": np.asarray(vdw_eps, dtype=np.float32),
        "prot_atom_valid": np.ones((len(res_idx),), dtype=np.uint8),
    }
