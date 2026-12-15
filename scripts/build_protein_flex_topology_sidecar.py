#!/usr/bin/env python3
"""Build protein flex sidecars for USFM-Dock.

Selection modes:
  - all_valid / protein_only / topology: protein-only movable topology sidecar.
  - seed_distance: historical ligand-aware action-space builder; disabled by
    default because it uses crystal-ligand distance to define forward candidates. It stores all residues with
    valid chi kinematics after special-residue exclusions; crystal-ligand-derived
    distances/masks are retained only as labels/diagnostics and must not enter
    model.forward.

Legacy description:
Build ligand-aware training sidecar for protein side-chain flexibility.

Default outputs for each `<cache_root>/<complex_id>/`:
  - protein_flex_topology_sidecar.pt
  - protein_flex_topology_sidecar_meta.json
  - protein_flex_topology_sidecar_qc.json

This sidecar is intended for TRAINING on crystal complexes, but its default
action space is protein-only: it instantiates all chemically valid chi torsions
after topology/special-residue filtering. Crystal-ligand distances may be saved
as labels/diagnostics, but must not decide model.forward candidates.

Key properties
--------------
- Strict alignment to graph.prot_res_ids and protein_atom_static.pt atom indices.
- Stores local flexible residue masks + instantiated chi kinematics.
- Uses PackDock-like side-chain torsion definitions (chi1..chi4 tables), but
  stores rotating-atom memberships in a MultiFlowDock-friendly flat schema:
    prot_chi_group_index / prot_chi_group_cid
- Does NOT modify graph.pt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from multiflowdock.io import read_ligand_sdf

try:
    import torch
except Exception as e:  # pragma: no cover
    torch = None


FLEX_VERSION = "usfmdock_protein_flex_topology_sidecar_v1.1_no_leak"
FILL_DIST = 1e6
BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}

# PackDock-style chi templates (canonical heavy-atom definitions).
CHI_TEMPLATES: Dict[str, List[Tuple[str, str, str, str]]] = {
    "GLY": [],
    "ALA": [],
    "SER": [("N", "CA", "CB", "OG")],
    "CYS": [("N", "CA", "CB", "SG")],
    "VAL": [("N", "CA", "CB", "CG1")],
    "THR": [("N", "CA", "CB", "OG1")],
    "PRO": [("N", "CA", "CB", "CG")],
    "ILE": [("N", "CA", "CB", "CG1"), ("CA", "CB", "CG1", "CD1")],
    "LEU": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")],
    "ASP": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1")],
    "ASN": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1")],
    "HIS": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "ND1")],
    "PHE": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")],
    "TYR": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")],
    "TRP": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")],
    "GLU": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "OE1")],
    "GLN": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "OE1")],
    "MET": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "SD"), ("CB", "CG", "SD", "CE")],
    "ARG": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "NE"), ("CG", "CD", "NE", "CZ")],
    "LYS": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "CE"), ("CG", "CD", "CE", "NZ")],
    "UNK": [],
}

CHI_SYMMETRY_CLASS: Dict[Tuple[str, int], str] = {
    ("ASP", 2): "carboxylate",
    ("GLU", 3): "carboxylate",
    ("ASN", 2): "amide",
    ("GLN", 3): "amide",
    ("PHE", 2): "aromatic_ring",
    ("TYR", 2): "aromatic_ring",
    ("ARG", 4): "guanidinium",
}


@dataclass
class ChiEntry:
    res_index_global: int
    res_index_local: int
    resname: str
    chi_order: int
    valid: bool
    quad: Tuple[int, int, int, int]
    axis: Tuple[int, int]
    group: List[int]
    init_deg: float
    symmetry_class: str
    min_lig_dist: float


@dataclass
class BuildQC:
    ok: bool = False
    code: str = "UNKNOWN"
    message: str = ""
    protein_flex_train_version: str = FLEX_VERSION
    complex_id: str = ""
    n_res: int = 0
    n_res_candidate: int = 0
    n_res_selected: int = 0
    n_flex_atom: int = 0
    n_flex_bond: int = 0
    n_chi_total: int = 0
    n_chi_valid: int = 0
    n_group_membership: int = 0
    n_chi_core: int = 0
    n_chi_outer: int = 0
    n_chi_global_outside_flex: int = 0
    n_disulfide_cys: int = 0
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
        raise RuntimeError("torch is required to load .pt sidecars")
    return torch.load(path, map_location="cpu", weights_only=False)


def _save_pt(obj: dict, path: Path) -> None:
    if torch is None:
        raise RuntimeError("torch is required to save .pt sidecars")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, path)


def _list_complex_dirs(cache_root: Path) -> List[Path]:
    dirs = []
    for p in cache_root.iterdir():
        if p.is_dir() and (p / "graph.pt").exists() and (p / "meta.json").exists() and (p / "protein_atom_static.pt").exists():
            dirs.append(p)
    dirs.sort(key=lambda x: x.name)
    return dirs


def _sha1_str_list(xs: Sequence[str]) -> str:
    h = hashlib.sha1()
    for x in xs:
        h.update((str(x) + "\n").encode("utf-8", errors="ignore"))
    return h.hexdigest()


def _ligand_heavy_pos(sdf_path: str) -> np.ndarray:
    mol = read_ligand_sdf(str(sdf_path))
    conf = mol.GetConformer()
    pos = []
    for i, a in enumerate(mol.GetAtoms()):
        if int(a.GetAtomicNum()) <= 1:
            continue
        p = conf.GetAtomPosition(i)
        pos.append([float(p.x), float(p.y), float(p.z)])
    if len(pos) == 0:
        raise ValueError("Ligand has no heavy atoms.")
    return np.asarray(pos, dtype=np.float32)


def _pairwise_min_dist(points_a: np.ndarray, points_b: np.ndarray) -> float:
    if points_a.size == 0 or points_b.size == 0:
        return float(FILL_DIST)
    d = points_a[:, None, :] - points_b[None, :, :]
    d2 = np.sum(d * d, axis=-1)
    return float(np.sqrt(np.min(d2)))


def _dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    n1 = np.cross(b0, b1)
    n2 = np.cross(b1, b2)
    n1n = np.linalg.norm(n1)
    n2n = np.linalg.norm(n2)
    if n1n < 1e-8 or n2n < 1e-8:
        return 0.0
    n1 = n1 / n1n
    n2 = n2 / n2n
    b1u = b1 / (np.linalg.norm(b1) + 1e-12)
    m1 = np.cross(n1, b1u)
    x = float(np.dot(n1, n2))
    y = float(np.dot(m1, n2))
    return float(np.degrees(np.arctan2(y, x)))


def _build_adjacency(n_atom: int, bond_index: np.ndarray) -> List[List[int]]:
    adj = [[] for _ in range(n_atom)]
    if bond_index.size == 0:
        return adj
    for u, v in np.asarray(bond_index, dtype=np.int64).T.tolist():
        u = int(u); v = int(v)
        if 0 <= u < n_atom and 0 <= v < n_atom and u != v:
            adj[u].append(v)
            adj[v].append(u)
    return adj


def _component_after_cut(adj: List[List[int]], start: int, cut_u: int, cut_v: int) -> List[int]:
    seen = set([int(start)])
    stack = [int(start)]
    while stack:
        x = stack.pop()
        for y in adj[x]:
            if (x == cut_u and y == cut_v) or (x == cut_v and y == cut_u):
                continue
            if y not in seen:
                seen.add(int(y))
                stack.append(int(y))
    out = sorted(seen)
    return out


def _residue_atom_maps(static: Dict[str, object]) -> Tuple[List[Dict[str, int]], List[List[int]]]:
    atom_names = [str(x) for x in _as_list(static["prot_atom_name"])]
    atom_res_index = np.asarray(static["prot_atom_res_index"], dtype=np.int32)
    n_res = int(len(_as_list(static["prot_res_ids"])))
    name_map = [dict() for _ in range(n_res)]
    idx_map = [[] for _ in range(n_res)]
    for i, (name, ri) in enumerate(zip(atom_names, atom_res_index.tolist())):
        ri = int(ri)
        if 0 <= ri < n_res:
            name_map[ri][name] = i
            idx_map[ri].append(i)
    return name_map, idx_map


def _detect_disulfide(static: Dict[str, object]) -> np.ndarray:
    atom_names = [str(x) for x in _as_list(static["prot_atom_name"])]
    atom_resname = [str(x) for x in _as_list(static["prot_atom_resname"])]
    atom_res_index = np.asarray(static["prot_atom_res_index"], dtype=np.int32)
    atom_pos = np.asarray(static["prot_atom_pos"], dtype=np.float32)
    cys_sg = []
    for i, (name, resn) in enumerate(zip(atom_names, atom_resname)):
        if resn == "CYS" and name == "SG":
            cys_sg.append((int(atom_res_index[i]), i))
    marked = set()
    for i in range(len(cys_sg)):
        ri, ai = cys_sg[i]
        for j in range(i + 1, len(cys_sg)):
            rj, aj = cys_sg[j]
            d = float(np.linalg.norm(atom_pos[ai] - atom_pos[aj]))
            if d <= 2.3:
                marked.add(int(ri))
                marked.add(int(rj))
    n_res = int(len(_as_list(static["prot_res_ids"])))
    out = np.zeros((n_res,), dtype=np.uint8)
    for r in marked:
        if 0 <= r < n_res:
            out[r] = 1
    return out


def _instantiate_residue_chis(
    res_index_global: int,
    res_index_local: int,
    resname: str,
    name_to_idx: Dict[str, int],
    atom_pos: np.ndarray,
    adj: List[List[int]],
    lig_heavy_pos: np.ndarray,
) -> List[ChiEntry]:
    out: List[ChiEntry] = []
    templates = CHI_TEMPLATES.get(resname, [])
    for chi_order, quad_names in enumerate(templates, 1):
        symmetry = CHI_SYMMETRY_CLASS.get((resname, chi_order), "none")
        if all(a in name_to_idx for a in quad_names):
            q = tuple(int(name_to_idx[a]) for a in quad_names)
            axis = (int(q[1]), int(q[2]))
            group = _component_after_cut(adj, start=int(q[3]), cut_u=int(axis[0]), cut_v=int(axis[1]))
            valid = len(group) > 0 and (axis[1] in group)
            if valid:
                init_deg = _dihedral_deg(atom_pos[q[0]], atom_pos[q[1]], atom_pos[q[2]], atom_pos[q[3]])
                group_pos = atom_pos[np.asarray(group, dtype=np.int64)]
                min_lig = _pairwise_min_dist(group_pos, lig_heavy_pos)
            else:
                init_deg = 0.0
                min_lig = float(FILL_DIST)
        else:
            q = (-1, -1, -1, -1)
            axis = (-1, -1)
            group = []
            valid = False
            init_deg = 0.0
            min_lig = float(FILL_DIST)
        out.append(
            ChiEntry(
                res_index_global=int(res_index_global),
                res_index_local=int(res_index_local),
                resname=str(resname),
                chi_order=int(chi_order),
                valid=bool(valid),
                quad=q,
                axis=axis,
                group=[int(x) for x in group],
                init_deg=float(init_deg),
                symmetry_class=str(symmetry),
                min_lig_dist=float(min_lig),
            )
        )
    return out


def _induced_bond_subgraph(global_atom_idx: np.ndarray, full_bond_index: np.ndarray, full_bond_order: np.ndarray, full_bond_aromatic: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if global_atom_idx.size == 0 or full_bond_index.size == 0:
        z2 = np.zeros((2, 0), dtype=np.int64)
        z1f = np.zeros((0,), dtype=np.float32)
        z1u = np.zeros((0,), dtype=np.uint8)
        return z2, z2.copy(), z1f, z1u
    g2l = {int(g): i for i, g in enumerate(global_atom_idx.tolist())}
    keep_local = []
    keep_global = []
    keep_order = []
    keep_aro = []
    for eidx, (u, v) in enumerate(np.asarray(full_bond_index, dtype=np.int64).T.tolist()):
        if int(u) in g2l and int(v) in g2l:
            keep_local.append((int(g2l[int(u)]), int(g2l[int(v)])))
            keep_global.append((int(u), int(v)))
            keep_order.append(float(full_bond_order[eidx]))
            keep_aro.append(int(full_bond_aromatic[eidx]))
    if len(keep_local) == 0:
        z2 = np.zeros((2, 0), dtype=np.int64)
        return z2, z2.copy(), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.uint8)
    return (
        np.asarray(keep_local, dtype=np.int64).T,
        np.asarray(keep_global, dtype=np.int64).T,
        np.asarray(keep_order, dtype=np.float32),
        np.asarray(keep_aro, dtype=np.uint8),
    )


def build_one(
    complex_dir: Path,
    out_name: str,
    static_name: str,
    overwrite: bool,
    dist_core: float,
    dist_outer: float,
    top_k: int,
    exclude_pro: bool,
    exclude_disulfide_cys: bool,
    selection_mode: str = "all_valid",
    allow_legacy_seed_distance: bool = False,
) -> Dict[str, object]:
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

    selection_mode_norm = str(selection_mode or "all_valid").strip().lower()
    noleak_selection = selection_mode_norm in (
        "all_valid",
        "protein_only",
        "topology",
    )
    if selection_mode_norm == "seed_distance" and not bool(allow_legacy_seed_distance):
        qc.ok = False
        qc.code = "LEGACY_SEED_DISTANCE_DISABLED"
        qc.message = (
            "selection_mode=seed_distance is ligand-conditioned and can leak the "
            "crystal pocket into forward/action-space. Use all_valid/protein_only/"
            "topology, or pass --allow_legacy_seed_distance only for ablation."
        )
        out_qc.write_text(json.dumps(asdict(qc), indent=2, ensure_ascii=False), encoding="utf-8")
        return asdict(qc)

    try:
        graph = _load_pt(complex_dir / "graph.pt")
        static = _load_pt(complex_dir / static_name)
        meta = _read_json(complex_dir / "meta.json")
        sdf_path = str(meta.get("input_ligand_sdf", ""))
        if not noleak_selection:
            if not sdf_path:
                raise ValueError("meta.json lacks input_ligand_sdf")
            if not Path(sdf_path).exists():
                raise FileNotFoundError(f"ligand SDF not found: {sdf_path}")

        graph_res_ids = [str(x) for x in _as_list(graph["prot_res_ids"])]
        static_res_ids = [str(x) for x in _as_list(static["prot_res_ids"])]
        if graph_res_ids != static_res_ids:
            raise ValueError("protein_atom_static.pt prot_res_ids mismatch graph.pt")
        qc.n_res = len(graph_res_ids)
        qc.prot_res_ids_sha1 = _sha1_str_list(graph_res_ids)
        if str(static.get("prot_res_ids_sha1", "")) not in ("", qc.prot_res_ids_sha1):
            raise ValueError("protein_atom_static.pt prot_res_ids_sha1 mismatch")

        lig_heavy_pos = (
            np.zeros((0, 3), dtype=np.float32)
            if noleak_selection
            else _ligand_heavy_pos(sdf_path)
        )
        atom_pos = np.asarray(static["prot_atom_pos"], dtype=np.float32)
        atom_name = [str(x) for x in _as_list(static["prot_atom_name"])]
        atom_elem = [str(x) for x in _as_list(static["prot_atom_element"])]
        atom_resname = [str(x) for x in _as_list(static["prot_atom_resname"])]
        atom_res_index = np.asarray(static["prot_atom_res_index"], dtype=np.int32)
        atom_is_backbone = np.asarray(static["prot_atom_is_backbone"], dtype=np.uint8)
        atom_is_sidechain = np.asarray(static["prot_atom_is_sidechain"], dtype=np.uint8)
        atom_is_heavy = np.asarray(static["prot_atom_is_heavy"], dtype=np.uint8)
        bond_index = np.asarray(static["prot_atom_bond_index"], dtype=np.int64)
        bond_order = np.asarray(static["prot_atom_bond_order"], dtype=np.float32)
        bond_aromatic = np.asarray(static["prot_atom_bond_is_aromatic"], dtype=np.uint8)

        n_atom = int(atom_pos.shape[0])
        adj = _build_adjacency(n_atom=n_atom, bond_index=bond_index)
        name_maps, idx_maps = _residue_atom_maps(static)
        disulfide_mask = _detect_disulfide(static)
        qc.n_disulfide_cys = int(disulfide_mask.sum())

        res_min_sc_dist = np.full((qc.n_res,), FILL_DIST, dtype=np.float32)
        res_flex_3p5 = np.zeros((qc.n_res,), dtype=np.uint8)
        res_flex_5 = np.zeros((qc.n_res,), dtype=np.uint8)
        res_has_template_chi = np.zeros((qc.n_res,), dtype=np.uint8)
        res_has_valid_chi = np.zeros((qc.n_res,), dtype=np.uint8)
        res_nchi_template = np.zeros((qc.n_res,), dtype=np.int32)
        res_nchi_valid = np.zeros((qc.n_res,), dtype=np.int32)
        res_excluded_special = np.zeros((qc.n_res,), dtype=np.uint8)

        per_res_entries: List[List[ChiEntry]] = []
        for ri in range(qc.n_res):
            resname = graph_res_ids[ri].split(":")[-1]
            res_nchi_template[ri] = int(len(CHI_TEMPLATES.get(resname, [])))
            res_has_template_chi[ri] = 1 if res_nchi_template[ri] > 0 else 0

            atom_idx = idx_maps[ri]
            if len(atom_idx) > 0:
                sc_idx = [i for i in atom_idx if bool(atom_is_sidechain[i]) and bool(atom_is_heavy[i])]
                if len(sc_idx) > 0:
                    sc_pos = atom_pos[np.asarray(sc_idx, dtype=np.int64)]
                    res_min_sc_dist[ri] = float(_pairwise_min_dist(sc_pos, lig_heavy_pos))
            if res_min_sc_dist[ri] <= float(dist_core):
                res_flex_3p5[ri] = 1
            if res_min_sc_dist[ri] <= float(dist_outer):
                res_flex_5[ri] = 1

            special = False
            if exclude_pro and resname == "PRO":
                special = True
            if exclude_disulfide_cys and resname == "CYS" and bool(disulfide_mask[ri]):
                special = True
            if resname == "UNK":
                special = True
            res_excluded_special[ri] = 1 if special else 0

            entries = _instantiate_residue_chis(
                res_index_global=ri,
                res_index_local=-1,  # fill after final residue subset is selected
                resname=resname,
                name_to_idx=name_maps[ri],
                atom_pos=atom_pos,
                adj=adj,
                lig_heavy_pos=lig_heavy_pos,
            )
            n_valid = int(sum(1 for e in entries if e.valid))
            res_nchi_valid[ri] = n_valid
            res_has_valid_chi[ri] = 1 if n_valid > 0 else 0
            per_res_entries.append(entries)

        selection_mode = selection_mode_norm
        if noleak_selection:
            # Protein-only topology: every chemically valid chi residue is part of
            # the movable action space. Current-state active selection happens in
            # train/inference forward from lig_atom_pos_t, not from crystal-ligand
            # distances. GT distances/masks below are retained as labels/diagnostics.
            candidate_mask = (res_has_valid_chi > 0) & (res_excluded_special == 0)
        else:
            # Legacy ligand-distance selection for backward compatibility/ablation.
            candidate_mask = (res_flex_5 > 0) & (res_has_valid_chi > 0) & (res_excluded_special == 0)
        qc.n_res_candidate = int(candidate_mask.sum())
        selected_mask = candidate_mask.copy()
        if (not noleak_selection) and top_k > 0 and int(selected_mask.sum()) > int(top_k):
            cand_idx = np.where(selected_mask > 0)[0]
            order = np.argsort(res_min_sc_dist[cand_idx], kind="stable")
            keep = cand_idx[order[: int(top_k)]]
            selected_mask[:] = 0
            selected_mask[keep] = 1
        selected_res_global = np.where(selected_mask > 0)[0].astype(np.int64)
        qc.n_res_selected = int(selected_res_global.size)

        flex_res_resname = [graph_res_ids[int(ri)].split(":")[-1] for ri in selected_res_global.tolist()]
        global_to_local_res = {int(g): i for i, g in enumerate(selected_res_global.tolist())}

        chi_entries: List[ChiEntry] = []
        for ri_g in selected_res_global.tolist():
            ri_l = global_to_local_res[int(ri_g)]
            for e in per_res_entries[int(ri_g)]:
                chi_entries.append(
                    ChiEntry(
                        res_index_global=int(e.res_index_global),
                        res_index_local=int(ri_l),
                        resname=str(e.resname),
                        chi_order=int(e.chi_order),
                        valid=bool(e.valid),
                        quad=tuple(int(x) for x in e.quad),
                        axis=tuple(int(x) for x in e.axis),
                        group=[int(x) for x in e.group],
                        init_deg=float(e.init_deg),
                        symmetry_class=str(e.symmetry_class),
                        min_lig_dist=float(e.min_lig_dist),
                    )
                )

        qc.n_chi_total = int(len(chi_entries))
        qc.n_chi_valid = int(sum(1 for e in chi_entries if e.valid))

        group_index: List[int] = []
        group_cid: List[int] = []
        chi_res_index = []
        chi_res_local_index = []
        chi_order = []
        chi_valid = []
        chi_quads = []
        chi_axes = []
        chi_init_deg = []
        chi_sym_class = []
        chi_min_lig_dist = []
        chi_group_size = []
        chi_core_mask = []
        chi_outer_mask = []
        for cid, e in enumerate(chi_entries):
            chi_res_index.append(int(e.res_index_global))
            chi_res_local_index.append(int(e.res_index_local))
            chi_order.append(int(e.chi_order))
            chi_valid.append(1 if e.valid else 0)
            chi_quads.append([int(x) for x in e.quad])
            chi_axes.append([int(x) for x in e.axis])
            chi_init_deg.append(float(e.init_deg))
            chi_sym_class.append(str(e.symmetry_class))
            chi_min_lig_dist.append(float(e.min_lig_dist))
            chi_group_size.append(int(len(e.group)))
            is_core = bool(e.valid) and float(e.min_lig_dist) <= float(dist_core)
            is_outer = bool(e.valid) and float(e.min_lig_dist) <= float(dist_outer)
            chi_core_mask.append(1 if is_core else 0)
            chi_outer_mask.append(1 if is_outer else 0)
            if e.valid:
                for a in e.group:
                    group_index.append(int(a))
                    group_cid.append(int(cid))
        qc.n_group_membership = int(len(group_index))
        qc.n_chi_core = int(sum(chi_core_mask))
        qc.n_chi_outer = int(sum(chi_outer_mask))

        # Build the flexible atom subgraph as a strict closure over:
        #   (1) all atoms belonging to selected flexible residues, and
        #   (2) all atoms explicitly referenced by instantiated chi kinematics
        #       (axis bonds, dihedral quads, rotate-group members).
        # This prevents rare edge-cases where chi tensors reference a valid
        # protein_atom_static global atom that was not included by the initial
        # residue-only union, which would later break local remapping.
        flex_atom_required: set[int] = {int(i) for ri in selected_res_global.tolist() for i in idx_maps[int(ri)]}
        for arr in chi_axes:
            for x in arr:
                if int(x) >= 0:
                    flex_atom_required.add(int(x))
        for arr in chi_quads:
            for x in arr:
                if int(x) >= 0:
                    flex_atom_required.add(int(x))
        for x in group_index:
            if int(x) >= 0:
                flex_atom_required.add(int(x))

        flex_atom_global = np.asarray(sorted(flex_atom_required), dtype=np.int64)
        qc.n_flex_atom = int(flex_atom_global.size)
        flex_atom_local_bond, flex_atom_global_bond, flex_bond_order, flex_bond_aro = _induced_bond_subgraph(
            global_atom_idx=flex_atom_global,
            full_bond_index=bond_index,
            full_bond_order=bond_order,
            full_bond_aromatic=bond_aromatic,
        )
        qc.n_flex_bond = int(flex_atom_local_bond.shape[1])

        g2l_atom = {int(g): i for i, g in enumerate(flex_atom_global.tolist())}
        flex_atom_res_index_global = atom_res_index[flex_atom_global] if flex_atom_global.size > 0 else np.zeros((0,), dtype=np.int32)

        # Important: after promoting the flexible-atom subgraph to a strict chi-closure,
        # some atoms may come from non-selected support residues (for example, neighboring
        # atoms needed to keep a chi quad / axis / rotate-group fully represented).
        # Therefore we keep two residue-local views:
        #   (1) selected-flex-residue local indexing (atoms outside selected residues -> -1)
        #   (2) closure-residue local indexing over all residues present in flex_atom_global
        flex_atom_res_index_local = (
            np.asarray([global_to_local_res.get(int(r), -1) for r in flex_atom_res_index_global.tolist()], dtype=np.int32)
            if flex_atom_global.size > 0 else np.zeros((0,), dtype=np.int32)
        )
        flex_res_closure_global = (
            np.asarray(sorted(set(int(r) for r in flex_atom_res_index_global.tolist())), dtype=np.int64)
            if flex_atom_global.size > 0 else np.zeros((0,), dtype=np.int64)
        )
        global_to_local_closure_res = {int(g): i for i, g in enumerate(flex_res_closure_global.tolist())}
        flex_atom_res_index_closure_local = (
            np.asarray([global_to_local_closure_res[int(r)] for r in flex_atom_res_index_global.tolist()], dtype=np.int32)
            if flex_atom_global.size > 0 else np.zeros((0,), dtype=np.int32)
        )
        flex_atom_is_support_context = (flex_atom_res_index_local < 0).astype(np.uint8) if flex_atom_global.size > 0 else np.zeros((0,), dtype=np.uint8)

        # Remap chi-related global atom indices into local flexible-atom indexing for easier downstream consumption.
        chi_axes_local: List[List[int]] = []
        chi_quads_local: List[List[int]] = []
        group_index_local: List[int] = []
        n_global_outside_flex = 0

        for arr in chi_axes:
            remapped = []
            for x in arr:
                if int(x) < 0:
                    remapped.append(-1)
                elif int(x) in g2l_atom:
                    remapped.append(int(g2l_atom[int(x)]))
                else:
                    remapped.append(-1)
                    n_global_outside_flex += 1
            chi_axes_local.append(remapped)

        for arr in chi_quads:
            remapped = []
            for x in arr:
                if int(x) < 0:
                    remapped.append(-1)
                elif int(x) in g2l_atom:
                    remapped.append(int(g2l_atom[int(x)]))
                else:
                    remapped.append(-1)
                    n_global_outside_flex += 1
            chi_quads_local.append(remapped)

        for x in group_index:
            if int(x) in g2l_atom:
                group_index_local.append(int(g2l_atom[int(x)]))
            else:
                group_index_local.append(-1)
                n_global_outside_flex += 1

        qc.n_chi_global_outside_flex = int(n_global_outside_flex)

        if int(np.sum(np.asarray(chi_group_size, dtype=np.int32))) != int(len(group_index)):
            raise ValueError("chi group_size sum mismatch group_index length")
        if len(group_index_local) != len(group_index):
            raise ValueError("chi local/global group membership length mismatch")
        if n_global_outside_flex != 0:
            raise ValueError(f"chi atom indices reference atoms outside flex subgraph: {n_global_outside_flex}")
        if len(chi_axes_local) > 0:
            arr = np.asarray(chi_axes_local, dtype=np.int64)
            valid_mask = arr >= 0
            if valid_mask.any() and int(arr[valid_mask].max()) >= int(flex_atom_global.size):
                raise ValueError("chi axis local remap exceeds flex atom range")
        if len(chi_quads_local) > 0:
            arr = np.asarray(chi_quads_local, dtype=np.int64)
            valid_mask = arr >= 0
            if valid_mask.any() and int(arr[valid_mask].max()) >= int(flex_atom_global.size):
                raise ValueError("chi quad local remap exceeds flex atom range")
        if len(group_index_local) > 0:
            arr = np.asarray(group_index_local, dtype=np.int64)
            valid_mask = arr >= 0
            if valid_mask.any() and int(arr[valid_mask].max()) >= int(flex_atom_global.size):
                raise ValueError("chi group local remap exceeds flex atom range")

        sidecar = {
            "protein_flex_train_version": FLEX_VERSION,
            "selection_mode": str(selection_mode),
            "forward_safe_topology": bool(noleak_selection),
            "label_fields_may_use_crystal_ligand": bool(not noleak_selection),
            "ligand_distance_fields_semantics": (
                "UNAVAILABLE_FILL_VALUE_PROTEIN_ONLY_TOPOLOGY"
                if noleak_selection
                else "LIGAND_COORDINATE_DERIVED_LEGACY_LABEL"
            ),
            "complex_id": meta.get("complex_id", complex_dir.name),
            "prot_res_ids": graph_res_ids,
            "prot_res_ids_sha1": qc.prot_res_ids_sha1,
            # full-length residue supervision / selection signals
            "train_res_min_lig_sc_dist": res_min_sc_dist.astype(np.float32),
            "train_res_flex_mask_3p5A": res_flex_3p5.astype(np.uint8),
            "train_res_flex_mask_5A": res_flex_5.astype(np.uint8),
            "train_res_flex_mask_final": selected_mask.astype(np.uint8),
            "train_res_has_template_chi": res_has_template_chi.astype(np.uint8),
            "train_res_has_valid_chi": res_has_valid_chi.astype(np.uint8),
            "train_res_nchi_template": res_nchi_template.astype(np.int32),
            "train_res_nchi_valid": res_nchi_valid.astype(np.int32),
            "train_res_excluded_special": res_excluded_special.astype(np.uint8),
            "train_res_is_disulfide_cys": disulfide_mask.astype(np.uint8),
            # selected flexible residue subset
            "flex_res_index_global": selected_res_global.astype(np.int64),
            "flex_res_index_local": np.arange(int(selected_res_global.size), dtype=np.int32),
            "flex_res_resname": flex_res_resname,
            "flex_res_min_lig_sc_dist": res_min_sc_dist[selected_res_global].astype(np.float32) if selected_res_global.size > 0 else np.zeros((0,), dtype=np.float32),
            "flex_res_nchi_valid": res_nchi_valid[selected_res_global].astype(np.int32) if selected_res_global.size > 0 else np.zeros((0,), dtype=np.int32),
            # closure residue view over all residues touched by the flex atom subgraph
            "flex_res_closure_index_global": flex_res_closure_global.astype(np.int64),
            "flex_res_closure_index_local": np.arange(int(flex_res_closure_global.size), dtype=np.int32),
            "flex_res_closure_is_selected": np.asarray([1 if int(r) in global_to_local_res else 0 for r in flex_res_closure_global.tolist()], dtype=np.uint8),
            # selected flexible atom induced subgraph (local view)
            "flex_atom_index_global": flex_atom_global.astype(np.int64),
            "flex_atom_index_local": np.arange(int(flex_atom_global.size), dtype=np.int32),
            "flex_atom_pos": atom_pos[flex_atom_global].astype(np.float32) if flex_atom_global.size > 0 else np.zeros((0, 3), dtype=np.float32),
            "flex_atom_name": [atom_name[int(i)] for i in flex_atom_global.tolist()],
            "flex_atom_element": [atom_elem[int(i)] for i in flex_atom_global.tolist()],
            "flex_atom_res_index_global": flex_atom_res_index_global.astype(np.int32),
            # local residue id over selected flexible residues only; atoms from closure-only
            # support residues are marked as -1 here and should use *_closure_local below.
            "flex_atom_res_index_local": flex_atom_res_index_local.astype(np.int32),
            "flex_atom_res_index_closure_local": flex_atom_res_index_closure_local.astype(np.int32),
            "flex_atom_is_support_context": flex_atom_is_support_context.astype(np.uint8),
            "flex_atom_is_backbone": atom_is_backbone[flex_atom_global].astype(np.uint8) if flex_atom_global.size > 0 else np.zeros((0,), dtype=np.uint8),
            "flex_atom_is_sidechain": atom_is_sidechain[flex_atom_global].astype(np.uint8) if flex_atom_global.size > 0 else np.zeros((0,), dtype=np.uint8),
            "flex_atom_bond_index_local": flex_atom_local_bond.astype(np.int64),
            "flex_atom_bond_index_global": flex_atom_global_bond.astype(np.int64),
            "flex_atom_bond_order": flex_bond_order.astype(np.float32),
            "flex_atom_bond_is_aromatic": flex_bond_aro.astype(np.uint8),
            # chi torsion instances (selected flexible residues only)
            # Keep original global atom indexing for compatibility...
            "prot_chi_res_index": np.asarray(chi_res_index, dtype=np.int32),
            "prot_chi_res_local_index": np.asarray(chi_res_local_index, dtype=np.int32),
            "prot_chi_order": np.asarray(chi_order, dtype=np.int8),
            "prot_chi_valid": np.asarray(chi_valid, dtype=np.uint8),
            "prot_chi_dihedral_quads": np.asarray(chi_quads, dtype=np.int64) if len(chi_quads) > 0 else np.zeros((0, 4), dtype=np.int64),
            "prot_chi_axis_bonds": np.asarray(chi_axes, dtype=np.int64) if len(chi_axes) > 0 else np.zeros((0, 2), dtype=np.int64),
            "prot_chi_group_index": np.asarray(group_index, dtype=np.int64),
            "prot_chi_group_cid": np.asarray(group_cid, dtype=np.int64),
            "prot_chi_group_size": np.asarray(chi_group_size, dtype=np.int32),
            # ...and add local-indexed versions for direct use with flex_atom_* tensors.
            "prot_chi_dihedral_quads_local": np.asarray(chi_quads_local, dtype=np.int64) if len(chi_quads_local) > 0 else np.zeros((0, 4), dtype=np.int64),
            "prot_chi_axis_bonds_local": np.asarray(chi_axes_local, dtype=np.int64) if len(chi_axes_local) > 0 else np.zeros((0, 2), dtype=np.int64),
            "prot_chi_group_index_local": np.asarray(group_index_local, dtype=np.int64),
            "prot_chi_init_deg": np.asarray(chi_init_deg, dtype=np.float32),
            "prot_chi_symmetry_class": chi_sym_class,
            "train_chi_min_lig_dist": np.asarray(chi_min_lig_dist, dtype=np.float32),
            "train_chi_active_mask": np.asarray(chi_valid, dtype=np.uint8),
            "train_chi_core_mask": np.asarray(chi_core_mask, dtype=np.uint8),
            "train_chi_outer_mask": np.asarray(chi_outer_mask, dtype=np.uint8),
        }
        _save_pt(sidecar, out_pt)

        meta_out = {
            "protein_flex_train_version": FLEX_VERSION,
            "selection_mode": str(selection_mode),
            "complex_id": meta.get("complex_id", complex_dir.name),
            "graph_version": meta.get("graph_version", None),
            "input_ligand_sdf": sdf_path,
            "depends_on": {
                "graph": "graph.pt",
                "protein_atom_static": static_name,
            },
            "alignment": {
                "residue_order": "matches graph.prot_res_ids exactly",
                "prot_res_ids_sha1": qc.prot_res_ids_sha1,
                "atom_indices": "prot_chi_* use protein_atom_static global atom indexing; prot_chi_*_local use flex_atom_* local indexing",
            },
            "selection": {
                "selection_mode": str(selection_mode),
                "dist_core_A": float(dist_core),
                "dist_outer_A": float(dist_outer),
                "top_k": int(top_k),
                "distance_definition": "minimum ligand-heavy to residue side-chain-heavy atom distance",
                "exclude_pro": bool(exclude_pro),
                "exclude_disulfide_cys": bool(exclude_disulfide_cys),
                "final_rule": ("all_valid protein-only movable chi topology; no ligand-distance top-k in forward-safe modes" if str(selection_mode).lower() in ("all_valid", "protein_only", "topology") else "within_outer & has_valid_chi & not_special_excluded, then top-k by min distance if needed"),
            },
            "chi_templates": {
                "n_residue_types": int(len(CHI_TEMPLATES)),
                "n_symmetry_rules": int(len(CHI_SYMMETRY_CLASS)),
                "notes": [
                    "Chi definitions follow canonical side-chain torsion conventions equivalent in spirit to PackDock Tor1-Tor4.",
                    "prot_chi_group_index / prot_chi_group_cid store rotating-side memberships using protein_atom_static global atom indices.",
                    "prot_chi_axis_bonds_local / prot_chi_dihedral_quads_local / prot_chi_group_index_local are remapped to flex_atom_* local indexing for direct downstream use.",
                ],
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
    ap.add_argument("--static_name", default="protein_atom_static.pt", help="Required protein atom static sidecar filename")
    ap.add_argument("--out_name", default="protein_flex_topology_sidecar.pt", help="Protein flex topology sidecar filename")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dist_core", type=float, default=3.5, help="Core flexible residue threshold (Å)")
    ap.add_argument("--dist_outer", type=float, default=5.0, help="Outer candidate flexible residue threshold (Å)")
    ap.add_argument("--top_k", type=int, default=0, help="Legacy seed_distance only: keep at most top-K candidate residues by min distance (<=0 means no cap). Ignored by all_valid/protein_only/topology modes.")
    ap.add_argument("--selection_mode", type=str, default="all_valid", choices=["seed_distance", "all_valid", "protein_only", "topology"], help="Default no-leak: all_valid/protein_only/topology stores all chemically valid chi topology for forward; ligand-derived distances are retained only as labels/diagnostics. seed_distance is blocked unless --allow_legacy_seed_distance is set.")
    ap.add_argument("--allow_legacy_seed_distance", action="store_true", help="Dangerous ablation only: allow ligand-distance-selected flex action-space construction.")
    ap.add_argument("--exclude_pro", action="store_true", default=False, help="Exclude PRO residues from flexible training set")
    ap.add_argument("--exclude_disulfide_cys", action="store_true", default=False, help="Exclude disulfide-bonded CYS residues")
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
        qc = build_one(
            complex_dir=d,
            out_name=args.out_name,
            static_name=args.static_name,
            overwrite=args.overwrite,
            dist_core=args.dist_core,
            dist_outer=args.dist_outer,
            top_k=args.top_k,
            exclude_pro=bool(args.exclude_pro),
            exclude_disulfide_cys=bool(args.exclude_disulfide_cys),
            selection_mode=str(args.selection_mode),
            allow_legacy_seed_distance=bool(args.allow_legacy_seed_distance),
        )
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
