#!/usr/bin/env python
"""Build pose-independent ENERGY SIDECAR for an existing MultiFlowDock graph cache.

What it does
------------
For each `<cache_root>/<complex_id>/graph.pt`, this script writes a lightweight
energy sidecar file under the same complex directory, aligned to the main cache
ordering:

  <complex_dir>/energy_sidecar.pt
  <complex_dir>/energy_sidecar_meta.json
  <complex_dir>/energy_sidecar_qc.json

Design principles (as you requested)
------------------------------------
- DO NOT touch the main cache (`graph.pt`, `meta.json`, `qc.json`).
- Sidecar stores ONLY pose-independent parameters + minimal geometry anchors.
  It does NOT store any pose-dependent distances, contacts, masks, or energies.
- Strict alignment:
  - Ligand parameters are aligned with `graph.pt`'s `lig_atom_*` order.
  - Protein interaction sites are aligned through `site2res_index` pointing to
    `graph.pt`'s `prot_res_*` indexing.
- No solvent terms.

Sidecar contents (flat dict; training can load via CacheGraphDataset(sidecar_name=...))
--------------------------------------------------------------------------------------
Ligand (per-atom, aligned to lig_atom_* order):
  lig_atom_elem              : list[str] length N
  lig_atom_type              : list[str] length N   (stable simplified AD4-like scheme)
  lig_partial_charge         : float[ N ]
  lig_vdw_radius             : float[ N ]
  lig_vdw_epsilon            : float[ N ]
  lig_is_hbond_donor         : uint8[ N ]
  lig_is_hbond_acceptor      : uint8[ N ]
  lig_is_aromatic            : uint8[ N ]
  lig_is_hydrophobe          : uint8[ N ]
  lig_dir_ref                : int32[ N, 2 ]   (neighbor refs for directionality)

Protein (residue -> few interaction sites):
  prot_site_pos              : float[ M, 3 ]
  prot_site_dir              : float[ M, 3 ]   (0 if unavailable)
  prot_site_type             : int8[ M ]       (0 POS, 1 NEG, 2 HBD, 3 HBA, 4 HYD, 5 ARO)
  prot_site_charge           : float[ M ]
  prot_site_vdw_radius       : float[ M ]
  prot_site_vdw_epsilon      : float[ M ]
  prot_site_valid            : uint8[ M ]
  site2res_index             : int32[ M ]      (maps each site to graph's residue index)

Alignment / provenance:
  prot_res_ids               : list[str] (copied from graph for alignment sanity checks)
  prot_res_his_state         : list[str] length N_res ("NA" for non-HIS; "UNK" for HIS by default)

Notes
-----
- Ligand charges: Gasteiger (RDKit).
- Atom typing: simplified deterministic "AD4-like" labels (NOT full AutoDock4 typing).
- Protein protonation / HIS tautomer: stored but defaulted to "UNK" unless you add a tool later.

Example
-------
python scripts/build_energy_sidecar.py \
  --graph_cache_root /data1/wuzheyu/datasets/cache/MultiFlowDock_CASF2016_anchor512_poolfps \
  --out_name energy_sidecar.pt \
  --dtype fp16 \
  --device cpu

"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np

# Allow running as: `python scripts/build_energy_sidecar.py ...` without requiring editable install.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from multiflowdock.io import read_ligand_sdf

try:
    import torch
except Exception as e:  # pragma: no cover
    torch = None

try:
    from rdkit import Chem
    from rdkit.Chem import rdPartialCharges
    from rdkit.Chem import ChemicalFeatures
    from rdkit import RDConfig
except Exception:  # pragma: no cover
    Chem = None
    rdPartialCharges = None
    ChemicalFeatures = None
    RDConfig = None


ENERGY_SIDECAR_VERSION = "e0.2-sites+log"


# ----------------------------
# Utilities
# ----------------------------
def _sha1_str_list(xs: List[str]) -> str:
    h = hashlib.sha1()
    for x in xs:
        h.update((x + "\n").encode("utf-8", errors="ignore"))
    return h.hexdigest()


def _norm(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < eps:
        return np.zeros_like(v, dtype=np.float32)
    return (v / n).astype(np.float32)


def _safe_float(x, default=0.0) -> float:
    try:
        if x is None:
            return float(default)
        y = float(x)
        if math.isfinite(y):
            return y
        return float(default)
    except Exception:
        return float(default)


def _load_pt(path: Path) -> dict:
    if torch is None:
        raise RuntimeError("torch is required to load graph.pt")
    return torch.load(path, map_location="cpu", weights_only=False)


def _save_pt(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if torch is None:
        raise RuntimeError("torch is required to save .pt sidecar")
    torch.save(obj, path)


def _list_complex_dirs(cache_root: Path) -> List[Path]:
    out = []
    for p in cache_root.iterdir():
        if not p.is_dir():
            continue
        if (p / "graph.pt").exists() and (p / "meta.json").exists():
            out.append(p)
    out.sort(key=lambda x: x.name)
    return out


# ----------------------------
# vdW / epsilon (coarse defaults)
# ----------------------------
_VDW_R_FALLBACK: Dict[str, float] = {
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
    "ZN": 1.39,
    "MG": 1.73,
    "CA": 1.94,
    "NA": 2.27,
}
_EPS_FALLBACK: Dict[str, float] = {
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


def _norm_elem(e: str) -> str:
    e = (e or "").strip().upper()
    if not e:
        return "X"
    if len(e) == 2:
        return e[0] + e[1]
    return e


def _vdw_radius_from_elem(elem: str) -> float:
    elem = _norm_elem(elem)
    return float(_VDW_R_FALLBACK.get(elem, 1.80))


def _eps_from_elem(elem: str) -> float:
    elem = _norm_elem(elem)
    return float(_EPS_FALLBACK.get(elem, 0.10))


# ----------------------------
# Ligand extraction (aligned to graph lig_atom_* order)
# ----------------------------
def _get_feature_factory():
    if ChemicalFeatures is None or RDConfig is None:
        return None
    fdef = str(Path(RDConfig.RDDataDir) / "BaseFeatures.fdef")
    try:
        return ChemicalFeatures.BuildFeatureFactory(fdef)
    except Exception:
        return None


def _infer_graph_atomic_nums(lig_atom_feat: np.ndarray) -> np.ndarray:
    """
    Recover (approx) atomic number from the cached ligand atom features:
    feats = [z_bins(20), z_scalar, ...]
    We use z_scalar * 100 and round.
    """
    if lig_atom_feat.ndim != 2 or lig_atom_feat.shape[1] < 21:
        return np.full((lig_atom_feat.shape[0],), -1, dtype=np.int32)
    z_scalar = lig_atom_feat[:, 20]
    z = np.rint(z_scalar * 100.0).astype(np.int32)
    return z


def _simple_ad4_like_type(atom, is_aromatic: bool, is_acceptor: bool, is_donor: bool) -> str:
    """
    Deterministic, simplified AD4-like typing. Not chemistry-perfect, but stable.

    Examples:
      aromatic carbon -> "A"
      aliphatic carbon -> "C"
      acceptor oxygen -> "OA"
      donor/acceptor nitrogen -> "N" / "NA"
      halogens -> "F"/"Cl"/"Br"/"I"
    """
    sym = atom.GetSymbol().upper()
    Z = atom.GetAtomicNum()

    # Halogens
    if Z in (9, 17, 35, 53):
        return {9: "F", 17: "Cl", 35: "Br", 53: "I"}[Z]

    if sym == "C":
        return "A" if is_aromatic else "C"
    if sym == "N":
        if is_aromatic:
            return "NA"  # aromatic nitrogen
        return "N" if is_acceptor else "Nn"  # non-acceptor Nn
    if sym == "O":
        return "OA" if is_acceptor else "O"
    if sym == "S":
        return "SA" if is_acceptor else "S"
    if sym == "P":
        return "P"
    # fallback: element label
    return sym


def ligand_params_from_mol_aligned(mol, graph: dict) -> dict:
    if Chem is None or rdPartialCharges is None:
        raise RuntimeError("RDKit is required for ligand energy sidecar extraction.")
    mol = Chem.Mol(mol)
    if mol.GetNumConformers() == 0:
        raise ValueError("Ligand mol has no conformer.")

    n_graph = int(np.asarray(graph["lig_atom_feat"]).shape[0])
    n = int(mol.GetNumAtoms())
    if n != n_graph:
        raise ValueError(f"Atom count mismatch: mol={n} vs graph={n_graph}")

    # Alignment sanity check: atomic numbers
    lig_feat = np.asarray(graph["lig_atom_feat"])
    z_graph = _infer_graph_atomic_nums(lig_feat)
    z_mol = np.asarray([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int32)
    # tolerate -1 for unknown (should not happen)
    mism = int(np.sum((z_graph >= 0) & (z_mol != z_graph)))
    if mism > 0:
        raise ValueError(f"Atomic number mismatch between mol and cached lig_atom_feat: mismatched_atoms={mism}")

    # Elements
    elems = [a.GetSymbol().upper() for a in mol.GetAtoms()]

    # vdW
    vdw_r = np.zeros((n,), dtype=np.float32)
    vdw_eps = np.zeros((n,), dtype=np.float32)
    pt = Chem.GetPeriodicTable()
    for i, a in enumerate(mol.GetAtoms()):
        sym = a.GetSymbol().upper()
        try:
            vdw_r[i] = float(pt.GetRvdw(a.GetAtomicNum()))
        except Exception:
            vdw_r[i] = float(_vdw_radius_from_elem(sym))
        vdw_eps[i] = float(_eps_from_elem(sym))

    # charges (Gasteiger)
    charges = np.zeros((n,), dtype=np.float32)
    try:
        rdPartialCharges.ComputeGasteigerCharges(mol)
        for i, a in enumerate(mol.GetAtoms()):
            charges[i] = _safe_float(a.GetProp("_GasteigerCharge"), default=0.0)
        charges = np.nan_to_num(charges, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    except Exception:
        pass

    # donor/acceptor (RDKit chemical features, cheap)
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

    is_ar = np.asarray([1 if a.GetIsAromatic() else 0 for a in mol.GetAtoms()], dtype=np.uint8)

    # hydrophobe: simple stable rule
    hyd = np.zeros((n,), dtype=np.uint8)
    for i, a in enumerate(mol.GetAtoms()):
        Z = a.GetAtomicNum()
        fc = int(a.GetFormalCharge())
        if fc != 0:
            hyd[i] = 0
            continue
        if Z in (6, 16, 9, 17, 35, 53):  # C, S, halogens
            if is_a[i] == 0 and is_d[i] == 0:
                hyd[i] = 1

    # directionality refs: two heavy-atom neighbors
    dir_ref = np.full((n, 2), -1, dtype=np.int32)
    for i, a in enumerate(mol.GetAtoms()):
        nbrs = [nb.GetIdx() for nb in a.GetNeighbors() if nb.GetAtomicNum() > 1]
        if len(nbrs) >= 1:
            dir_ref[i, 0] = int(nbrs[0])
        if len(nbrs) >= 2:
            dir_ref[i, 1] = int(nbrs[1])

    # atom types (stable simplified AD4-like)
    atom_type = [
        _simple_ad4_like_type(mol.GetAtomWithIdx(i), bool(is_ar[i]), bool(is_a[i]), bool(is_d[i]))
        for i in range(n)
    ]

    # identity mapping (explicit, for future-proofing)
    idx_map = np.arange(n, dtype=np.int32)

    return {
        "lig_atom_elem": elems,
        "lig_atom_type": atom_type,
        "lig_partial_charge": charges,
        "lig_vdw_radius": vdw_r,
        "lig_vdw_epsilon": vdw_eps,
        "lig_is_hbond_donor": is_d,
        "lig_is_hbond_acceptor": is_a,
        "lig_is_aromatic": is_ar,
        "lig_is_hydrophobe": hyd,
        "lig_dir_ref": dir_ref,
        "lig_index_map": idx_map,
    }


# ----------------------------
# Protein sites (residue -> few interaction sites)
# ----------------------------
SITE_POS = 0
SITE_NEG = 1
SITE_HBD = 2
SITE_HBA = 3
SITE_HYD = 4
SITE_ARO = 5

SITE_TYPE_STR = {
    SITE_POS: "POS",
    SITE_NEG: "NEG",
    SITE_HBD: "HBD",
    SITE_HBA: "HBA",
    SITE_HYD: "HYD",
    SITE_ARO: "ARO",
}

# Sidechain donor/acceptor atoms + a neighbor atom for direction approximation.
# Direction convention:
#   - acceptor_dir: normalize(acceptor_pos - neighbor_pos)
#   - donor_dir:    normalize(donor_pos - neighbor_pos)
SC_ACCEPTOR: Dict[str, List[Tuple[str, str]]] = {
    "ASP": [("OD1", "CG"), ("OD2", "CG")],
    "GLU": [("OE1", "CD"), ("OE2", "CD")],
    "ASN": [("OD1", "CG")],
    "GLN": [("OE1", "CD")],
    "SER": [("OG", "CB")],
    "THR": [("OG1", "CB")],
    "TYR": [("OH", "CZ")],
    "CYS": [("SG", "CB")],
    "HIS": [("ND1", "CG"), ("NE2", "CD2")],
}
SC_DONOR: Dict[str, List[Tuple[str, str]]] = {
    "LYS": [("NZ", "CE")],
    "ARG": [("NE", "CD"), ("NH1", "CZ"), ("NH2", "CZ")],
    "ASN": [("ND2", "CG")],
    "GLN": [("NE2", "CD")],
    "SER": [("OG", "CB")],
    "THR": [("OG1", "CB")],
    "TYR": [("OH", "CZ")],
    "CYS": [("SG", "CB")],
    "HIS": [("ND1", "CG"), ("NE2", "CD2")],
    "TRP": [("NE1", "CD1")],
}

# Charged residue sites (coarse, single site each).
CHARGE_SITE: Dict[str, Tuple[int, float, List[str], str]] = {
    # resname: (site_type, site_charge, atoms_for_center, neighbor_for_dir)
    "ASP": (SITE_NEG, -1.0, ["OD1", "OD2"], "CG"),
    "GLU": (SITE_NEG, -1.0, ["OE1", "OE2"], "CD"),
    "LYS": (SITE_POS, +1.0, ["NZ"], "CE"),
    "ARG": (SITE_POS, +1.0, ["NE", "NH1", "NH2"], "CZ"),
    # HIS is ambiguous: do not assign charge by default
}

HYDROPHOBIC_RES = {"ALA","VAL","ILE","LEU","MET","PHE","TRP","PRO","TYR"}
AROMATIC_RES = {"PHE","TYR","TRP","HIS"}

RING_ATOMS: Dict[str, List[str]] = {
    "PHE": ["CG","CD1","CD2","CE1","CE2","CZ"],
    "TYR": ["CG","CD1","CD2","CE1","CE2","CZ"],
    "HIS": ["CG","ND1","CD2","CE1","NE2"],
    "TRP": ["CG","CD1","CD2","NE1","CE2","CE3","CZ2","CZ3","CH2"],
}


def parse_pdb_atom_dict(pdb_path: str) -> Dict[Tuple[str, int, str], Dict[str, np.ndarray]]:
    """
    Returns:
      res_atoms[(chain, resseq, icode)][atom_name] = xyz(float32[3])
    Only ATOM records; resolves altloc by blank/'A' preferred then higher occupancy.
    """
    res_atoms: Dict[Tuple[str, int, str], Dict[str, Tuple[int, float, np.ndarray]]] = {}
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

        atom = line[12:16].strip()
        altloc = line[16].strip()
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
        occ = 0.0
        if len(line) >= 60:
            try:
                occ = float(line[54:60])
            except Exception:
                occ = 0.0

        key = (chain, resseq, icode)
        if key not in res_atoms:
            res_atoms[key] = {}

        # altloc priority: ''/'A' best
        prio = 2 if altloc in ("", "A") else 1
        cur = (prio, occ, np.asarray([x, y, z], dtype=np.float32))
        prev = res_atoms[key].get(atom)
        if prev is None or (cur[0] > prev[0]) or (cur[0] == prev[0] and cur[1] > prev[1]):
            res_atoms[key][atom] = cur

    # strip priority, occupancy
    out: Dict[Tuple[str, int, str], Dict[str, np.ndarray]] = {}
    for k, d in res_atoms.items():
        out[k] = {an: v[2] for an, v in d.items()}
    return out


def _ring_centroid_and_normal(res_atoms: Dict[str, np.ndarray], atom_names: List[str]) -> Tuple[np.ndarray, np.ndarray, bool]:
    pts = []
    for an in atom_names:
        if an in res_atoms:
            pts.append(res_atoms[an])
    if len(pts) < 3:
        return np.zeros((3,), dtype=np.float32), np.zeros((3,), dtype=np.float32), False
    pts = np.stack(pts, axis=0).astype(np.float32)
    centroid = pts.mean(axis=0)
    # normal from first 3 points
    v1 = pts[1] - pts[0]
    v2 = pts[2] - pts[0]
    n = _norm(np.cross(v1, v2))
    return centroid.astype(np.float32), n.astype(np.float32), True


def protein_sites_from_pdb_aligned(pdb_path: str, graph: dict) -> dict:
    # residue order from graph
    prot_chain = list(graph["prot_res_chain"])
    prot_resseq = np.asarray(graph["prot_res_resseq"]).astype(np.int32)
    prot_icode = list(graph["prot_res_icode"])
    prot_resname = list(graph["prot_res_resname"])
    prot_res_ids = list(graph["prot_res_ids"])
    prot_centroid = np.asarray(graph.get("prot_res_pos_centroid", graph["prot_res_pos"])).astype(np.float32)

    n_res = len(prot_res_ids)
    if not (len(prot_chain) == len(prot_resseq) == len(prot_icode) == len(prot_resname) == n_res):
        raise ValueError("Protein residue fields length mismatch in graph.pt")

    # parse pdb atoms
    res_atoms_all = parse_pdb_atom_dict(pdb_path)

    site_pos: List[np.ndarray] = []
    site_dir: List[np.ndarray] = []
    site_type: List[int] = []
    site_charge: List[float] = []
    site_vdw_r: List[float] = []
    site_vdw_eps: List[float] = []
    site_valid: List[int] = []
    site2res: List[int] = []

    # HIS state placeholder
    his_state = ["NA"] * n_res
    for i in range(n_res):
        resn = (prot_resname[i] or "UNK").upper()
        if resn == "HIS":
            his_state[i] = "UNK"  # no explicit H -> unknown tautomer/protonation

    # helper to add a site
    def add_site(i_res: int, pos: np.ndarray, dirv: np.ndarray, stype: int, q: float, elem_for_vdw: str, valid: bool):
        site_pos.append(pos.astype(np.float32))
        site_dir.append(dirv.astype(np.float32))
        site_type.append(int(stype))
        site_charge.append(float(q))
        site_vdw_r.append(float(_vdw_radius_from_elem(elem_for_vdw)))
        site_vdw_eps.append(float(_eps_from_elem(elem_for_vdw)))
        site_valid.append(1 if valid else 0)
        site2res.append(int(i_res))

    # main loop in graph residue order
    for i in range(n_res):
        chain = str(prot_chain[i]) if prot_chain[i] is not None else "_"
        resseq = int(prot_resseq[i])
        icode = str(prot_icode[i]) if prot_icode[i] is not None else "_"
        key = (chain, resseq, icode)
        atoms = res_atoms_all.get(key, {})
        resn = (prot_resname[i] or "UNK").upper()

        # Backbone acceptor: O (dir from C)
        if "O" in atoms:
            o = atoms["O"]
            if "C" in atoms:
                dirv = _norm(o - atoms["C"])
                add_site(i, o, dirv, SITE_HBA, 0.0, "O", True)
            else:
                add_site(i, o, np.zeros((3,), dtype=np.float32), SITE_HBA, 0.0, "O", False)

        # Backbone donor: N (skip PRO)
        if resn != "PRO" and "N" in atoms:
            npos = atoms["N"]
            if "CA" in atoms:
                # approximate donor direction: from CA toward N
                dirv = _norm(npos - atoms["CA"])
                add_site(i, npos, dirv, SITE_HBD, 0.0, "N", True)
            else:
                add_site(i, npos, np.zeros((3,), dtype=np.float32), SITE_HBD, 0.0, "N", False)

        # Skip sidechain sites for unknown residues (still keep backbone)
        if resn == "UNK":
            continue

        # Charged site (coarse)
        if resn in CHARGE_SITE:
            st, q, center_atoms, nbr = CHARGE_SITE[resn]
            pts = [atoms[a] for a in center_atoms if a in atoms]
            if len(pts) >= 1:
                center = np.stack(pts, axis=0).mean(axis=0).astype(np.float32)
                if nbr in atoms:
                    dirv = _norm(center - atoms[nbr])
                    # NEG uses oxygen-like vdW; POS uses nitrogen-like
                    elem = "O" if st == SITE_NEG else "N"
                    add_site(i, center, dirv, st, q, elem, True)
                else:
                    elem = "O" if st == SITE_NEG else "N"
                    add_site(i, center, np.zeros((3,), dtype=np.float32), st, q, elem, False)

        # Sidechain acceptors
        if resn in SC_ACCEPTOR:
            for an, nb in SC_ACCEPTOR[resn]:
                if an in atoms:
                    pos = atoms[an]
                    dirv = _norm(pos - atoms[nb]) if nb in atoms else np.zeros((3,), dtype=np.float32)
                    valid = (nb in atoms)
                    # element heuristic from atom name (O*, N*, S*)
                    elem = "O" if an.startswith("O") else ("N" if an.startswith("N") else ("S" if an.startswith("S") else "X"))
                    add_site(i, pos, dirv, SITE_HBA, 0.0, elem, valid)

        # Sidechain donors
        if resn in SC_DONOR:
            for an, nb in SC_DONOR[resn]:
                if an in atoms:
                    pos = atoms[an]
                    dirv = _norm(pos - atoms[nb]) if nb in atoms else np.zeros((3,), dtype=np.float32)
                    valid = (nb in atoms)
                    elem = "N" if an.startswith("N") else ("O" if an.startswith("O") else ("S" if an.startswith("S") else "X"))
                    add_site(i, pos, dirv, SITE_HBD, 0.0, elem, valid)

        # Hydrophobe site: residue centroid (from graph, pose-independent)
        if resn in HYDROPHOBIC_RES:
            add_site(i, prot_centroid[i], np.zeros((3,), dtype=np.float32), SITE_HYD, 0.0, "C", True)

        # Aromatic site: ring centroid + normal if possible
        if resn in AROMATIC_RES:
            ring_atoms = RING_ATOMS.get(resn, [])
            c, nrm, ok = _ring_centroid_and_normal(atoms, ring_atoms)
            if ok:
                add_site(i, c, nrm, SITE_ARO, 0.0, "C", True)
            else:
                add_site(i, prot_centroid[i], np.zeros((3,), dtype=np.float32), SITE_ARO, 0.0, "C", False)

    if len(site_pos) == 0:
        # still allow empty site list, but flag
        return {
            "prot_site_pos": np.zeros((0, 3), dtype=np.float32),
            "prot_site_dir": np.zeros((0, 3), dtype=np.float32),
            "prot_site_type": np.zeros((0,), dtype=np.int8),
            "prot_site_charge": np.zeros((0,), dtype=np.float32),
            "prot_site_vdw_radius": np.zeros((0,), dtype=np.float32),
            "prot_site_vdw_epsilon": np.zeros((0,), dtype=np.float32),
            "prot_site_valid": np.zeros((0,), dtype=np.uint8),
            "site2res_index": np.zeros((0,), dtype=np.int32),
            "prot_res_ids": prot_res_ids,
            "prot_res_his_state": his_state,
        }

    return {
        "prot_site_pos": np.stack(site_pos, axis=0).astype(np.float32),
        "prot_site_dir": np.stack(site_dir, axis=0).astype(np.float32),
        "prot_site_type": np.asarray(site_type, dtype=np.int8),
        "prot_site_charge": np.asarray(site_charge, dtype=np.float32),
        "prot_site_vdw_radius": np.asarray(site_vdw_r, dtype=np.float32),
        "prot_site_vdw_epsilon": np.asarray(site_vdw_eps, dtype=np.float32),
        "prot_site_valid": np.asarray(site_valid, dtype=np.uint8),
        "site2res_index": np.asarray(site2res, dtype=np.int32),
        "prot_res_ids": prot_res_ids,
        "prot_res_his_state": his_state,
    }


# ----------------------------
# Builder per complex
# ----------------------------
@dataclass
class BuildQC:
    ok: bool = False
    code: str = "UNKNOWN"
    message: str = ""
    energy_version: str = ENERGY_SIDECAR_VERSION
    n_lig_atom: int = 0
    n_res: int = 0
    n_site: int = 0
    n_site_valid: int = 0
    prot_res_ids_sha1: str = ""


def build_one(complex_dir: Path, out_name: str, overwrite: bool, dtype: str) -> Dict[str, object]:
    out_pt = complex_dir / out_name
    out_meta = complex_dir / (Path(out_name).stem + "_meta.json")
    out_qc = complex_dir / (Path(out_name).stem + "_qc.json")

    qc = BuildQC()

    if out_pt.exists() and (not overwrite):
        qc.ok = True
        qc.code = "SKIP"
        qc.message = f"{out_name} exists (use --overwrite to rebuild)"
        out_qc.write_text(json.dumps(qc.__dict__, indent=2, ensure_ascii=False), encoding="utf-8")
        return qc.__dict__

    try:
        meta = json.loads((complex_dir / "meta.json").read_text(encoding="utf-8"))
        pdb_path = meta.get("input_protein_pdb", None)
        sdf_path = meta.get("input_ligand_sdf", None)
        if not pdb_path or not sdf_path:
            qc.code = "MISSING_INPUT"
            qc.message = "meta.json lacks input_protein_pdb / input_ligand_sdf"
            out_qc.write_text(json.dumps(qc.__dict__, indent=2, ensure_ascii=False), encoding="utf-8")
            return qc.__dict__

        pdb_path = str(pdb_path)
        sdf_path = str(sdf_path)
        if not Path(pdb_path).exists():
            qc.code = "MISSING_INPUT"
            qc.message = f"protein PDB not found: {pdb_path}"
            out_qc.write_text(json.dumps(qc.__dict__, indent=2, ensure_ascii=False), encoding="utf-8")
            return qc.__dict__
        if not Path(sdf_path).exists():
            qc.code = "MISSING_INPUT"
            qc.message = f"ligand SDF not found: {sdf_path}"
            out_qc.write_text(json.dumps(qc.__dict__, indent=2, ensure_ascii=False), encoding="utf-8")
            return qc.__dict__

        graph = _load_pt(complex_dir / "graph.pt")

        # Ligand
        mol = read_ligand_sdf(sdf_path)
        lig = ligand_params_from_mol_aligned(mol, graph)
        qc.n_lig_atom = int(np.asarray(graph["lig_atom_feat"]).shape[0])

        # Protein sites
        prot = protein_sites_from_pdb_aligned(pdb_path, graph)
        qc.n_res = int(len(prot["prot_res_ids"]))
        qc.n_site = int(np.asarray(prot["prot_site_type"]).shape[0])
        qc.n_site_valid = int(np.sum(np.asarray(prot["prot_site_valid"]).astype(np.int32)))
        qc.prot_res_ids_sha1 = _sha1_str_list(list(prot["prot_res_ids"]))

        # dtype cast
        want_fp16 = str(dtype).lower().strip() in ("fp16", "float16", "half")
        def cast_arr(x):
            if isinstance(x, np.ndarray) and x.dtype in (np.float32, np.float64):
                return x.astype(np.float16) if want_fp16 else x.astype(np.float32)
            return x

        sidecar = {
            "energy_version": ENERGY_SIDECAR_VERSION,
            "complex_id": meta.get("complex_id", complex_dir.name),
            # ligand
            **{k: cast_arr(v) for k, v in lig.items()},
            # protein
            **{k: cast_arr(v) for k, v in prot.items()},
        }

        _save_pt(sidecar, out_pt)

        # meta
        meta_out = {
            "energy_version": ENERGY_SIDECAR_VERSION,
            "complex_id": meta.get("complex_id", complex_dir.name),
            "graph_version": meta.get("graph_version", None),
            "input_protein_pdb": pdb_path,
            "input_ligand_sdf": sdf_path,
            "charge_method": "rdkit_gasteiger",
            "atomtype_scheme": "simple_ad4_like",
            "pH_assumption": "7.4 (rule-based; no explicit protonation tool)",
            "his_state": "UNK (no H in PDB; tautomer not resolved)",
            "prot_site_type_map": SITE_TYPE_STR,
            "alignment": {
                "lig_order": "matches graph.lig_atom_* (validated by atomic number from lig_atom_feat)",
                "prot_order": "site2res_index refers to graph.prot_res_* indices",
                "prot_res_ids_sha1": qc.prot_res_ids_sha1,
            },
            "notes": [
                "Sidecar stores pose-independent parameters only; energies/distances are runtime.",
                "Protein sites are coarse residue-level interaction points (no solvent).",
            ],
        }
        out_meta.write_text(json.dumps(meta_out, indent=2, ensure_ascii=False), encoding="utf-8")

        qc.ok = True
        qc.code = "OK"
        qc.message = ""
        out_qc.write_text(json.dumps(qc.__dict__, indent=2, ensure_ascii=False), encoding="utf-8")
        return qc.__dict__

    except Exception as e:
        qc.ok = False
        qc.code = "FAIL"
        qc.message = f"{type(e).__name__}: {e}"
        out_qc.write_text(json.dumps(qc.__dict__, indent=2, ensure_ascii=False), encoding="utf-8")
        return qc.__dict__


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph_cache_root", required=True, help="Root of graph cache (contains <cid>/graph.pt)")
    ap.add_argument("--out_name", default="energy_sidecar.pt", help="Sidecar filename to write inside each complex dir")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--id_list", default=None, help="Optional text file with one complex_id per line")
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"], help="Float dtype for stored arrays")

    # logging / UX
    ap.add_argument("--verbose", action="store_true", help="Print per-complex status lines to stdout.")
    ap.add_argument("--log_every", type=int, default=50, help="Print progress every N complexes (0 disables).")
    ap.add_argument("--fail_fast", action="store_true", help="Stop immediately on first failure.")

    args = ap.parse_args()

    root = Path(args.graph_cache_root)
    if not root.exists():
        raise SystemExit(f"Graph cache root not found: {root}")

    dirs = _list_complex_dirs(root)
    if args.id_list:
        wanted = set([x.strip() for x in Path(args.id_list).read_text().splitlines() if x.strip()])
        dirs = [d for d in dirs if d.name in wanted]

    ok = 0
    fail = 0
    skip = 0

    total = len(dirs)
    for i, d in enumerate(dirs, 1):
        qc = build_one(d, out_name=args.out_name, overwrite=args.overwrite, dtype=args.dtype)

        code = qc.get("code", "UNKNOWN")
        is_ok = bool(qc.get("ok", False))

        if code == "SKIP":
            skip += 1
            if args.verbose:
                print(f"[SKIP] {d.name}: {qc.get('message','')}")
        elif is_ok:
            ok += 1
            if args.verbose:
                print(f"[OK]   {d.name}: wrote {d / args.out_name}")
        else:
            fail += 1
            msg = qc.get("message", "")
            print(f"[FAIL] {d.name}: {code} {msg}")
            if args.fail_fast:
                # still print summary line at exit
                print(json.dumps({"total": total, "ok": ok, "skip": skip, "fail": fail, "out_name": args.out_name}, indent=2, ensure_ascii=False))
                raise SystemExit(2)

        if args.log_every and (i % int(args.log_every) == 0):
            print(f"[PROGRESS] {i}/{total} ok={ok} skip={skip} fail={fail}")

    print(json.dumps({"total": total, "ok": ok, "skip": skip, "fail": fail, "out_name": args.out_name}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
