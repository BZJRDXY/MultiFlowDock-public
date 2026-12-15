#!/usr/bin/env python3
"""Build full-protein static atom cache aligned to an existing MultiFlowDock graph cache.

Outputs for each `<cache_root>/<complex_id>/`:
  - protein_atom_static.pt
  - protein_atom_static_meta.json
  - protein_atom_static_qc.json

This sidecar is receptor-level and ligand-independent. It stores a stable,
residue-aligned heavy-atom view of the protein together with an atom-level bond
graph that downstream flexible-docking sidecars can reuse.

Design goals
------------
- Do NOT modify graph.pt / meta.json / qc.json.
- Strict alignment to graph.pt residue order (`prot_res_*`).
- Prefer explicit PDB parsing for atom order / altloc handling.
- Use RDKit PDB bonding when available; augment/fallback with conservative
  residue templates so torsion kinematics remain usable.
- Default to heavy atoms only (keep hydrogens optional).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from multiflowdock.chemistry.protein import map_resname
from multiflowdock.chemistry.protein_bonds import RES_EXTRA_BONDS

try:
    import torch
except Exception as e:  # pragma: no cover
    torch = None

try:
    from rdkit import Chem
except Exception:  # pragma: no cover
    Chem = None


STATIC_VERSION = "protein_atom_static_v0.1"

BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}
HEAVY_FILL_VALUE = 1e6

ELEMENT_BUCKETS = ["C", "N", "O", "S", "P", "F", "CL", "BR", "I", "SE", "OTHER"]
ELEMENT_TO_IDX = {e: i for i, e in enumerate(ELEMENT_BUCKETS)}
ATOMIC_NUM = {
    "H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "P": 15, "S": 16,
    "CL": 17, "BR": 35, "I": 53, "SE": 34, "ZN": 30, "MG": 12,
    "CA": 20, "NA": 11,
}

# Templates are shared with PT V2; this legacy builder's bonding policy is unchanged.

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


@dataclass
class AtomRecord:
    atom_name: str
    element: str
    serial: int
    altloc: str
    occupancy: float
    pos: np.ndarray
    res_index: int
    resname: str
    resname_raw: str
    chain: str
    resseq: int
    icode: str


@dataclass
class BuildQC:
    ok: bool = False
    code: str = "UNKNOWN"
    message: str = ""
    protein_atom_static_version: str = STATIC_VERSION
    complex_id: str = ""
    n_res: int = 0
    n_atom: int = 0
    n_heavy_atom: int = 0
    n_bond: int = 0
    rdkit_bond_ok: bool = False
    rdkit_atom_match_rate: float = 0.0
    n_template_bond_added: int = 0
    n_res_with_atoms: int = 0
    prot_res_ids_sha1: str = ""


def _read_json(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _as_list(x):
    if isinstance(x, list):
        return x
    if torch is not None and torch.is_tensor(x):
        return x.detach().cpu().tolist()
    return list(x)


def _load_pt(path: Path) -> dict:
    if torch is None:
        raise RuntimeError("torch is required to load graph.pt")
    return torch.load(path, map_location="cpu", weights_only=False)


def _save_pt(obj: dict, path: Path) -> None:
    if torch is None:
        raise RuntimeError("torch is required to save .pt sidecar")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, path)


def _list_complex_dirs(cache_root: Path) -> List[Path]:
    dirs = []
    for p in cache_root.iterdir():
        if p.is_dir() and (p / "graph.pt").exists() and (p / "meta.json").exists():
            dirs.append(p)
    dirs.sort(key=lambda x: x.name)
    return dirs


def _sha1_str_list(xs: Sequence[str]) -> str:
    h = hashlib.sha1()
    for x in xs:
        h.update((str(x) + "\n").encode("utf-8", errors="ignore"))
    return h.hexdigest()


def _norm_element(e: str) -> str:
    e = (e or "").strip().upper()
    if not e:
        return "X"
    if len(e) == 2:
        return e[0] + e[1]
    return e


def _element_from_pdb(line: str) -> str:
    if len(line) >= 78:
        elem = line[76:78].strip()
        if elem:
            return _norm_element(elem)
    atom = line[12:16].strip()
    if not atom:
        return "X"
    a = "".join([c for c in atom if c.isalpha()]).upper()
    if len(a) >= 2 and a[:2] in ("CL", "BR", "NA", "CA", "MG", "ZN", "SE"):
        return a[:2]
    return a[0]


def _vdw_r(elem: str) -> float:
    table = {"H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47, "P": 1.80, "S": 1.80, "CL": 1.75, "BR": 1.85, "I": 1.98, "SE": 1.90, "ZN": 1.39, "MG": 1.73, "CA": 1.94, "NA": 2.27}
    return float(table.get(_norm_element(elem), 1.80))


def _eps(elem: str) -> float:
    table = {"H": 0.044, "C": 0.105, "N": 0.069, "O": 0.060, "F": 0.050, "P": 0.200, "S": 0.274, "CL": 0.227, "BR": 0.251, "I": 0.399, "SE": 0.291, "ZN": 0.050, "MG": 0.050, "CA": 0.050, "NA": 0.050}
    return float(table.get(_norm_element(elem), 0.10))


def _build_graph_residue_maps(graph: Dict[str, object]) -> Tuple[List[str], Dict[Tuple[str, int, str, str], int]]:
    prot_res_ids = [str(x) for x in _as_list(graph["prot_res_ids"])]
    chains = [str(x) for x in _as_list(graph["prot_res_chain"])]
    resseqs = [int(x) for x in _as_list(graph["prot_res_resseq"])]
    icodes = [str(x) for x in _as_list(graph["prot_res_icode"])]
    resnames = [str(x) for x in _as_list(graph["prot_res_resname"])]
    if not (len(prot_res_ids) == len(chains) == len(resseqs) == len(icodes) == len(resnames)):
        raise ValueError("graph prot_res_* fields length mismatch")
    mapping: Dict[Tuple[str, int, str, str], int] = {}
    for i, (ch, rn, ic, resn) in enumerate(zip(chains, resseqs, icodes, resnames)):
        key = (ch, int(rn), ic, resn)
        mapping[key] = i
    return prot_res_ids, mapping


def _parse_aligned_pdb_atoms(pdb_path: str, graph_res_map: Dict[Tuple[str, int, str, str], int], keep_h: bool = False) -> List[AtomRecord]:
    chosen: Dict[Tuple[int, str], Tuple[int, float, int, AtomRecord]] = {}
    # tuple value: (altloc_priority, occupancy, serial, record)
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
        altloc = line[16].strip()
        resname_raw = line[17:20].strip().upper()
        chain = (line[21] or " ").strip() or "_"
        try:
            serial = int(line[6:11])
            resseq = int(line[22:26])
            x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
        except Exception:
            continue
        icode = (line[26].strip() or "_")
        occ = 0.0
        if len(line) >= 60:
            try:
                occ = float(line[54:60])
            except Exception:
                occ = 0.0
        element = _norm_element(_element_from_pdb(line))
        if (not keep_h) and element == "H":
            continue
        resname, _ = map_resname(resname_raw)
        res_key = (chain, int(resseq), icode, resname)
        if res_key not in graph_res_map:
            continue
        res_index = int(graph_res_map[res_key])
        rec = AtomRecord(
            atom_name=atom_name,
            element=element,
            serial=int(serial),
            altloc=altloc,
            occupancy=float(occ),
            pos=np.asarray([x, y, z], dtype=np.float32),
            res_index=res_index,
            resname=resname,
            resname_raw=resname_raw,
            chain=chain,
            resseq=int(resseq),
            icode=icode,
        )
        prio = 2 if altloc in ("", "A") else 1
        key = (res_index, atom_name)
        prev = chosen.get(key)
        cur = (prio, float(occ), int(serial), rec)
        if prev is None or (cur[0] > prev[0]) or (cur[0] == prev[0] and cur[1] > prev[1]) or (cur[0] == prev[0] and abs(cur[1] - prev[1]) < 1e-8 and cur[2] < prev[2]):
            chosen[key] = cur
    atoms = [v[3] for v in chosen.values()]
    atoms.sort(key=lambda a: (a.res_index, a.serial, a.atom_name))
    if len(atoms) == 0:
        raise ValueError("No aligned protein atoms parsed from PDB.")
    return atoms


def _build_atom_index_maps(atoms: Sequence[AtomRecord]) -> Tuple[Dict[int, int], Dict[Tuple[int, str], List[int]], Dict[int, Dict[str, int]]]:
    by_serial: Dict[int, int] = {}
    by_res_atom: Dict[Tuple[int, str], List[int]] = {}
    by_res_name: Dict[int, Dict[str, int]] = {}
    for idx, a in enumerate(atoms):
        by_serial[int(a.serial)] = idx
        by_res_atom.setdefault((int(a.res_index), str(a.atom_name)), []).append(idx)
        by_res_name.setdefault(int(a.res_index), {})[str(a.atom_name)] = idx
    return by_serial, by_res_atom, by_res_name


def _rdkit_bonds_from_pdb(pdb_path: str, atoms: Sequence[AtomRecord], by_serial: Dict[int, int], by_res_atom: Dict[Tuple[int, str], List[int]], keep_h: bool = False) -> Tuple[List[Tuple[int, int]], List[float], List[int], float, bool]:
    if Chem is None:
        return [], [], [], 0.0, False
    mol = None
    try:
        mol = Chem.MolFromPDBFile(str(pdb_path), sanitize=False, removeHs=not keep_h, proximityBonding=True)
    except Exception:
        mol = None
    if mol is None:
        return [], [], [], 0.0, False

    atom_map: Dict[int, int] = {}
    matched = 0
    for a in mol.GetAtoms():
        info = a.GetPDBResidueInfo()
        if info is None:
            continue
        serial = int(info.GetSerialNumber()) if hasattr(info, "GetSerialNumber") else -1
        rd_atom_name = str(info.GetName()).strip()
        chain = (str(info.GetChainId()).strip() or "_")
        resseq = int(info.GetResidueNumber())
        icode = (str(info.GetInsertionCode()).strip() or "_")
        resname_raw = str(info.GetResidueName()).strip().upper()
        resname, _ = map_resname(resname_raw)
        mapped = None
        if serial in by_serial:
            mapped = by_serial[serial]
        else:
            # fallback by residue+atom name if unique
            candidates = by_res_atom.get((None, rd_atom_name), None)
            _ = candidates  # keep variable for readability; unused on purpose
            cands = by_res_atom.get((0, rd_atom_name), None)
            _ = cands
            # explicit scan to avoid building another map keyed by residue tuple
            local = []
            for idx, rec in enumerate(atoms):
                if rec.atom_name == rd_atom_name and rec.chain == chain and rec.resseq == resseq and rec.icode == icode and rec.resname == resname:
                    local.append(idx)
            if len(local) == 1:
                mapped = local[0]
        if mapped is not None:
            atom_map[a.GetIdx()] = int(mapped)
            matched += 1
    match_rate = float(matched) / float(max(1, mol.GetNumAtoms()))

    bonds: List[Tuple[int, int]] = []
    order: List[float] = []
    aromatic: List[int] = []
    seen = set()
    for b in mol.GetBonds():
        i0 = atom_map.get(int(b.GetBeginAtomIdx()), None)
        i1 = atom_map.get(int(b.GetEndAtomIdx()), None)
        if i0 is None or i1 is None or i0 == i1:
            continue
        u, v = (int(i0), int(i1)) if int(i0) < int(i1) else (int(i1), int(i0))
        if (u, v) in seen:
            continue
        seen.add((u, v))
        bonds.append((u, v))
        try:
            bo = float(b.GetBondTypeAsDouble())
        except Exception:
            bo = 1.0
        order.append(float(bo))
        aromatic.append(1 if bool(b.GetIsAromatic()) else 0)
    return bonds, order, aromatic, match_rate, True


def _template_bonds(atoms: Sequence[AtomRecord], residue_atom_name_to_idx: Dict[int, Dict[str, int]]) -> List[Tuple[int, int]]:
    bonds: List[Tuple[int, int]] = []
    # within-residue bonds
    for res_index, amap in residue_atom_name_to_idx.items():
        if not amap:
            continue
        any_idx = next(iter(amap.values()))
        resname = atoms[any_idx].resname
        # backbone
        for a, b in [("N", "CA"), ("CA", "C"), ("C", "O"), ("C", "OXT")]:
            if a in amap and b in amap:
                u, v = amap[a], amap[b]
                bonds.append((min(u, v), max(u, v)))
        # side chain / rings
        for a, b in RES_EXTRA_BONDS.get(resname, []):
            if a in amap and b in amap:
                u, v = amap[a], amap[b]
                bonds.append((min(u, v), max(u, v)))
    # peptide bonds across residues in the same chain / consecutive numbering
    residues_sorted = sorted(residue_atom_name_to_idx.keys())
    prev_idx: Optional[int] = None
    prev_rec: Optional[AtomRecord] = None
    prev_amap: Optional[Dict[str, int]] = None
    for res_index in residues_sorted:
        amap = residue_atom_name_to_idx[res_index]
        if not amap:
            continue
        cur_rec = atoms[next(iter(amap.values()))]
        if prev_idx is not None and prev_rec is not None and prev_amap is not None:
            if cur_rec.chain == prev_rec.chain and int(cur_rec.resseq) >= int(prev_rec.resseq):
                if "C" in prev_amap and "N" in amap:
                    u, v = prev_amap["C"], amap["N"]
                    # keep only chemically plausible peptide distance
                    d = float(np.linalg.norm(atoms[u].pos - atoms[v].pos))
                    if d <= 1.95:
                        bonds.append((min(u, v), max(u, v)))
        prev_idx, prev_rec, prev_amap = res_index, cur_rec, amap
    # de-dup preserve sort
    bonds = sorted(set(bonds))
    return bonds


def _merge_bonds(primary_bonds: Sequence[Tuple[int, int]], primary_order: Sequence[float], primary_aromatic: Sequence[int], template_bonds: Sequence[Tuple[int, int]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    merged: Dict[Tuple[int, int], Tuple[float, int]] = {}
    for (u, v), bo, aro in zip(primary_bonds, primary_order, primary_aromatic):
        merged[(int(min(u, v)), int(max(u, v)))] = (float(bo), int(aro))
    n_before = len(merged)
    for u, v in template_bonds:
        key = (int(min(u, v)), int(max(u, v)))
        merged.setdefault(key, (1.0, 0))
    keys = sorted(merged.keys())
    if len(keys) == 0:
        return np.zeros((2, 0), dtype=np.int64), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.uint8), 0
    edge_index = np.asarray(keys, dtype=np.int64).T
    order = np.asarray([merged[k][0] for k in keys], dtype=np.float32)
    aromatic = np.asarray([merged[k][1] for k in keys], dtype=np.uint8)
    n_added = len(merged) - n_before
    return edge_index, order, aromatic, int(n_added)


def _build_atom_feat(resname: str, atom_name: str, element: str, is_backbone: bool, is_sidechain: bool) -> Tuple[np.ndarray, int, int, float, float, float]:
    elem = _norm_element(element)
    x = np.zeros((len(ELEMENT_BUCKETS) + 6,), dtype=np.float32)
    eidx = ELEMENT_TO_IDX.get(elem, ELEMENT_TO_IDX["OTHER"])
    x[eidx] = 1.0
    z = int(ATOMIC_NUM.get(elem, 0))
    donor = 1 if ((resname, atom_name) in _PROT_DONOR or ("*", atom_name) in _PROT_DONOR) else 0
    acceptor = 1 if ((resname, atom_name) in _PROT_ACCEPTOR or ("*", atom_name) in _PROT_ACCEPTOR) else 0
    charge = float(_PROT_CHARGE.get((resname, atom_name), 0.0))
    base = len(ELEMENT_BUCKETS)
    x[base + 0] = float(z) / 30.0
    x[base + 1] = float(is_backbone)
    x[base + 2] = float(is_sidechain)
    x[base + 3] = float(donor)
    x[base + 4] = float(acceptor)
    x[base + 5] = float(charge)
    return x, donor, acceptor, charge, _vdw_r(elem), _eps(elem)


def _build_residue_summary(atoms: Sequence[AtomRecord], n_res: int, atom_res_index: np.ndarray, atom_is_backbone: np.ndarray, atom_is_heavy: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    atom_count = np.zeros((n_res,), dtype=np.int32)
    atom_ptr = np.zeros((n_res + 1,), dtype=np.int32)
    cb_pos = np.full((n_res, 3), HEAVY_FILL_VALUE, dtype=np.float32)
    sc_centroid = np.full((n_res, 3), HEAVY_FILL_VALUE, dtype=np.float32)
    sc_count = np.zeros((n_res,), dtype=np.int32)

    sc_accum = np.zeros((n_res, 3), dtype=np.float64)
    for idx, a in enumerate(atoms):
        ri = int(atom_res_index[idx])
        atom_count[ri] += 1
        if a.atom_name == "CB":
            cb_pos[ri] = a.pos.astype(np.float32)
        if (not bool(atom_is_backbone[idx])) and bool(atom_is_heavy[idx]):
            sc_accum[ri] += a.pos.astype(np.float64)
            sc_count[ri] += 1
    atom_ptr[0] = 0
    for i in range(n_res):
        atom_ptr[i + 1] = atom_ptr[i] + atom_count[i]
        if sc_count[i] > 0:
            sc_centroid[i] = (sc_accum[i] / float(sc_count[i])).astype(np.float32)
    return atom_count, atom_ptr, cb_pos, sc_centroid, sc_count


def build_one(complex_dir: Path, out_name: str, overwrite: bool, keep_h: bool) -> Dict[str, object]:
    out_pt = complex_dir / out_name
    stem = Path(out_name).stem
    out_meta = complex_dir / f"{stem}_meta.json"
    out_qc = complex_dir / f"{stem}_qc.json"
    qc = BuildQC(complex_id=complex_dir.name)

    if out_pt.exists() and not overwrite:
        qc.ok = True
        qc.code = "SKIP"
        qc.message = f"{out_name} exists (use --overwrite to rebuild)"
        out_qc.write_text(json.dumps(asdict(qc), indent=2, ensure_ascii=False), encoding="utf-8")
        return asdict(qc)

    try:
        graph = _load_pt(complex_dir / "graph.pt")
        meta = _read_json(complex_dir / "meta.json")
        pdb_path = str(meta.get("input_protein_pdb", ""))
        if not pdb_path:
            raise ValueError("meta.json lacks input_protein_pdb")
        if not Path(pdb_path).exists():
            raise FileNotFoundError(f"protein PDB not found: {pdb_path}")

        prot_res_ids, graph_res_map = _build_graph_residue_maps(graph)
        qc.n_res = len(prot_res_ids)
        qc.prot_res_ids_sha1 = _sha1_str_list(prot_res_ids)

        atoms = _parse_aligned_pdb_atoms(pdb_path, graph_res_map=graph_res_map, keep_h=keep_h)
        by_serial, by_res_atom, residue_atom_name_to_idx = _build_atom_index_maps(atoms)
        qc.n_atom = len(atoms)
        qc.n_heavy_atom = int(sum(1 for a in atoms if _norm_element(a.element) != "H"))
        qc.n_res_with_atoms = int(len(residue_atom_name_to_idx))

        rd_bonds, rd_order, rd_aromatic, match_rate, rd_ok = _rdkit_bonds_from_pdb(
            pdb_path=pdb_path,
            atoms=atoms,
            by_serial=by_serial,
            by_res_atom=by_res_atom,
            keep_h=keep_h,
        )
        qc.rdkit_bond_ok = bool(rd_ok)
        qc.rdkit_atom_match_rate = float(match_rate)
        tmpl_bonds = _template_bonds(atoms, residue_atom_name_to_idx)
        bond_index, bond_order, bond_aromatic, n_template_added = _merge_bonds(rd_bonds, rd_order, rd_aromatic, tmpl_bonds)
        qc.n_template_bond_added = int(n_template_added)
        qc.n_bond = int(bond_index.shape[1])

        pos = np.stack([a.pos for a in atoms], axis=0).astype(np.float32)
        atom_name = [a.atom_name for a in atoms]
        atom_elem = [a.element for a in atoms]
        atom_serial = np.asarray([a.serial for a in atoms], dtype=np.int32)
        atom_res_index = np.asarray([a.res_index for a in atoms], dtype=np.int32)
        atom_resname = [a.resname for a in atoms]
        atom_chain = [a.chain for a in atoms]
        atom_resseq = np.asarray([a.resseq for a in atoms], dtype=np.int32)
        atom_icode = [a.icode for a in atoms]
        atom_altloc = [a.altloc for a in atoms]
        atom_occ = np.asarray([a.occupancy for a in atoms], dtype=np.float32)
        atom_is_backbone = np.asarray([1 if a.atom_name in BACKBONE_ATOMS else 0 for a in atoms], dtype=np.uint8)
        atom_is_sidechain = np.asarray([0 if a.atom_name in BACKBONE_ATOMS else 1 for a in atoms], dtype=np.uint8)
        atom_is_heavy = np.asarray([0 if _norm_element(a.element) == "H" else 1 for a in atoms], dtype=np.uint8)

        feat_rows = []
        atom_is_donor = []
        atom_is_acceptor = []
        atom_charge = []
        atom_vdw_r = []
        atom_vdw_eps = []
        for a, bb, sc in zip(atoms, atom_is_backbone, atom_is_sidechain):
            f, d, ac, chg, vr, ve = _build_atom_feat(a.resname, a.atom_name, a.element, bool(bb), bool(sc))
            feat_rows.append(f)
            atom_is_donor.append(d)
            atom_is_acceptor.append(ac)
            atom_charge.append(chg)
            atom_vdw_r.append(vr)
            atom_vdw_eps.append(ve)
        atom_feat = np.stack(feat_rows, axis=0).astype(np.float32)
        atom_is_donor = np.asarray(atom_is_donor, dtype=np.uint8)
        atom_is_acceptor = np.asarray(atom_is_acceptor, dtype=np.uint8)
        atom_charge = np.asarray(atom_charge, dtype=np.float32)
        atom_vdw_r = np.asarray(atom_vdw_r, dtype=np.float32)
        atom_vdw_eps = np.asarray(atom_vdw_eps, dtype=np.float32)

        atom_count, atom_ptr, cb_pos, sc_centroid, sc_count = _build_residue_summary(
            atoms=atoms,
            n_res=qc.n_res,
            atom_res_index=atom_res_index,
            atom_is_backbone=atom_is_backbone,
            atom_is_heavy=atom_is_heavy,
        )

        sidecar = {
            "protein_atom_static_version": STATIC_VERSION,
            "complex_id": meta.get("complex_id", complex_dir.name),
            "prot_res_ids": prot_res_ids,
            "prot_res_ids_sha1": qc.prot_res_ids_sha1,
            "prot_atom_pos": pos,
            "prot_atom_feat": atom_feat,
            "prot_atom_name": atom_name,
            "prot_atom_element": atom_elem,
            "prot_atom_serial": atom_serial,
            "prot_atom_chain": atom_chain,
            "prot_atom_resseq": atom_resseq,
            "prot_atom_icode": atom_icode,
            "prot_atom_altloc": atom_altloc,
            "prot_atom_occupancy": atom_occ,
            "prot_atom_resname": atom_resname,
            "prot_atom_res_index": atom_res_index,
            "prot_atom_is_backbone": atom_is_backbone,
            "prot_atom_is_sidechain": atom_is_sidechain,
            "prot_atom_is_heavy": atom_is_heavy,
            "prot_atom_is_donor": atom_is_donor,
            "prot_atom_is_acceptor": atom_is_acceptor,
            "prot_atom_charge": atom_charge,
            "prot_atom_vdw_r": atom_vdw_r,
            "prot_atom_vdw_eps": atom_vdw_eps,
            "prot_atom_bond_index": bond_index,
            "prot_atom_bond_order": bond_order,
            "prot_atom_bond_is_aromatic": bond_aromatic,
            "prot_res_atom_count": atom_count,
            "prot_res_atom_ptr": atom_ptr,
            "prot_res_cb_pos": cb_pos,
            "prot_res_sc_centroid": sc_centroid,
            "prot_res_sc_heavy_count": sc_count,
        }
        _save_pt(sidecar, out_pt)

        meta_out = {
            "protein_atom_static_version": STATIC_VERSION,
            "complex_id": meta.get("complex_id", complex_dir.name),
            "graph_version": meta.get("graph_version", None),
            "input_protein_pdb": pdb_path,
            "keep_h": bool(keep_h),
            "alignment": {
                "residue_order": "matches graph.prot_res_ids exactly",
                "prot_res_ids_sha1": qc.prot_res_ids_sha1,
                "atom_order": "sorted by graph residue index, then PDB serial, after altloc resolution",
            },
            "bonding": {
                "primary": "RDKit MolFromPDBFile(sanitize=False, proximityBonding=True) when available",
                "fallback_or_augment": "conservative canonical residue heavy-atom templates + peptide C-N",
                "notes": [
                    "Bond graph is intended for atom-level kinematics / side-chain torsion caching, not exact cheminformatics protonation.",
                    "Template augmentation fills missing covalent edges if RDKit bonding is incomplete.",
                ],
            },
            "feature_schema": {
                "prot_atom_feat": {
                    "dim": int(atom_feat.shape[1]),
                    "layout": [
                        "element_onehot[C,N,O,S,P,F,CL,BR,I,SE,OTHER]",
                        "atomic_number_over_30",
                        "is_backbone",
                        "is_sidechain",
                        "is_donor",
                        "is_acceptor",
                        "coarse_charge",
                    ],
                },
            },
        }
        out_meta.write_text(json.dumps(meta_out, indent=2, ensure_ascii=False), encoding="utf-8")
        qc.ok = True
        qc.code = "OK"
        qc.message = ""
        out_qc.write_text(json.dumps(asdict(qc), indent=2, ensure_ascii=False), encoding="utf-8")
        return asdict(qc)
    except Exception as e:
        qc.ok = False
        qc.code = "FAIL"
        qc.message = f"{type(e).__name__}: {e}"
        out_qc.write_text(json.dumps(asdict(qc), indent=2, ensure_ascii=False), encoding="utf-8")
        return asdict(qc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph_cache_root", required=True, help="Root of graph cache (<cid>/graph.pt)")
    ap.add_argument("--out_name", default="protein_atom_static.pt", help="Static protein atom sidecar filename")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--keep_h", action="store_true", help="Keep hydrogens if present in cleaned PDB")
    ap.add_argument("--id_list", default=None, help="Optional text file with one complex_id per line")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--fail_fast", action="store_true")
    args = ap.parse_args()

    root = Path(args.graph_cache_root)
    if not root.exists():
        raise SystemExit(f"Graph cache root not found: {root}")
    dirs = _list_complex_dirs(root)
    if args.id_list:
        wanted = {x.strip() for x in Path(args.id_list).read_text(encoding="utf-8").splitlines() if x.strip()}
        dirs = [d for d in dirs if d.name in wanted]

    ok = fail = skip = 0
    total = len(dirs)
    for i, d in enumerate(dirs, 1):
        qc = build_one(d, out_name=args.out_name, overwrite=args.overwrite, keep_h=args.keep_h)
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
            print(f"[FAIL] {d.name}: {code} {qc.get('message','')}")
            if args.fail_fast:
                print(json.dumps({"total": total, "ok": ok, "skip": skip, "fail": fail, "out_name": args.out_name}, indent=2, ensure_ascii=False))
                raise SystemExit(2)
        if args.log_every and (i % int(args.log_every) == 0):
            print(f"[PROGRESS] {i}/{total} ok={ok} skip={skip} fail={fail}")

    print(json.dumps({"total": total, "ok": ok, "skip": skip, "fail": fail, "out_name": args.out_name}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
