from __future__ import annotations

"""Apo2Mol preprocessing for CoFlowDock.

The raw Apo2Mol folder used by the user contains one directory per sample, e.g.::

    2xp8__1__1.A__1.C/
      receptor_apo_prot.pdb
      receptor_holo_prot.pdb
      1.C.sdf
      receptor_apo_pocket10.pdb
      receptor_holo_pocket10.pdb

CoFlowDock trains on the *apo full protein* as the receptor input.  Holo protein
and holo pocket are used only to build target sidecars and endpoint/path losses;
they must not be passed to model.forward as conditioning information.

The functions in this module build conservative, geometry-based sidecars:
- stable-core alignment of holo -> apo coordinates;
- per-residue holo targets in the apo frame;
- pocket/gate/moving masks;
- chi1 wrapped apo->holo targets when atom definitions are available;
- ColdBridge v0.3 metadata for B0-B5 and dense p-grid recognition-path training.

The code deliberately avoids a full protein-coordinate morph.  It stores targets
in reachable degrees of freedom (residue-frame deltas, chi1 deltas, pocket/gate
masks, ligand endpoint in apo frame), while keeping the legacy graph schema
unchanged.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple, Any, Sequence
import json
import math

import numpy as np

try:  # optional at import time; required when transforming ligands
    from rdkit import Chem
except Exception:  # pragma: no cover
    Chem = None

from multiflowdock.chemistry.protein import CHI1_FOUR_ATOMS, map_resname
from multiflowdock.chemistry.protein_atom_features import (
    is_backbone_atom,
    protein_atom_feature,
)
from multiflowdock.geometry.torsion import apply_torsions
from multiflowdock.chemistry.torsion_v2.schema import TorsionTopology


# Canonical heavy-atom chi definitions copied from the protein-flex builder so
# apo-holo supervision uses the same side-chain degrees of freedom as training.
# Shape convention in sidecars is always [n_res, 4]; unavailable chis are masked.
CHI_TEMPLATES_FULL: Dict[str, List[Tuple[str, str, str, str]]] = {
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


@dataclass(frozen=True)
class Apo2MolFiles:
    sample_dir: Path
    complex_id: str
    apo_prot: Path
    holo_prot: Path
    ligand_sdf: Path
    apo_pocket10: Path | None = None
    holo_pocket10: Path | None = None


def _pick_first_existing(d: Path, names: Sequence[str]) -> Path | None:
    for name in names:
        p = d / name
        if p.exists():
            return p
    return None


def _is_sample_dir(d: Path) -> bool:
    apo = _pick_first_existing(d, ("receptor_apo_prot.pdb", "apo.pdb"))
    holo = _pick_first_existing(d, ("receptor_holo_prot.pdb", "holo.pdb"))
    return apo is not None and holo is not None and bool(list(d.glob("*.sdf")))


def iter_apo2mol_sample_dirs(input_root: str | Path) -> List[Path]:
    """Return Apo2Mol sample directories.

    ``input_root`` may point directly to ``data_folder`` or to a parent that
    contains a ``data_folder`` directory.
    """
    root = Path(input_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(root)
    if _is_sample_dir(root):
        return [root]
    if (root / "data_folder").exists() and (root / "data_folder").is_dir():
        root = root / "data_folder"
    dirs = [p for p in root.iterdir() if p.is_dir() and _is_sample_dir(p)]
    dirs.sort(key=lambda p: p.name)
    return dirs


def locate_apo2mol_files(sample_dir: str | Path) -> Apo2MolFiles:
    d = Path(sample_dir).expanduser().resolve()
    if not d.exists():
        raise FileNotFoundError(d)
    apo = _pick_first_existing(d, ("receptor_apo_prot.pdb", "apo.pdb"))
    holo = _pick_first_existing(d, ("receptor_holo_prot.pdb", "holo.pdb"))
    if apo is None:
        raise FileNotFoundError(f"Apo2Mol apo full protein missing in {d}; expected receptor_apo_prot.pdb or apo.pdb")
    if holo is None:
        raise FileNotFoundError(f"Apo2Mol holo full protein missing in {d}; expected receptor_holo_prot.pdb or holo.pdb")
    # Prefer exact ligand.sdf, then any SDF with ligand in the name, then any SDF.
    ligand_exact = d / "ligand.sdf"
    if ligand_exact.exists():
        sdf = ligand_exact
    else:
        ligand_named = sorted([p for p in d.glob("*.sdf") if "ligand" in p.name.lower()], key=lambda p: p.name)
        sdf_cands = ligand_named or sorted(d.glob("*.sdf"), key=lambda p: p.name)
        if not sdf_cands:
            raise FileNotFoundError(f"Apo2Mol ligand SDF missing in {d}")
        sdf = sdf_cands[0]
    if not sdf.exists():
        raise FileNotFoundError(f"Apo2Mol ligand SDF missing in {d}")
    apo_pocket = d / "receptor_apo_pocket10.pdb"
    holo_pocket = d / "receptor_holo_pocket10.pdb"
    return Apo2MolFiles(
        sample_dir=d,
        complex_id=d.name,
        apo_prot=apo,
        holo_prot=holo,
        ligand_sdf=sdf,
        apo_pocket10=apo_pocket if apo_pocket.exists() else None,
        holo_pocket10=holo_pocket if holo_pocket.exists() else None,
    )


def _atom_element_from_pdb_line(line: str, atom_name: str) -> str:
    elem = line[76:78].strip().upper() if len(line) >= 78 else ""
    if elem:
        return elem
    # PDB atom names may start with a digit; strip it and infer from first char(s).
    s = atom_name.strip().upper()
    s = s[1:] if s and s[0].isdigit() else s
    if len(s) >= 2 and s[:2] in {"CL", "BR", "SE", "ZN", "MG", "CA", "NA", "FE", "MN", "CU"}:
        return s[:2]
    return s[:1] or "X"


def read_residue_atom_table(pdb_path: str | Path) -> Dict[Tuple[str, int, str], Dict[str, Any]]:
    """Parse PDB ATOM records into a residue -> atom-coordinate table.

    Keys are ``(chain, resseq, icode)``.  One residue-level alternate
    conformation is selected by summed occupancy, with blank-altloc atoms shared
    into that conformer.  Atom-wise altloc mixing is forbidden.  Non-standard
    residue names are mapped with the existing MultiFlowDock map so sequence
    mismatches from MSE/HID/etc. do not break alignment.
    """
    pdb_path = Path(pdb_path)
    table: Dict[Tuple[str, int, str], Dict[str, Any]] = {}
    in_model = False
    for line in pdb_path.read_text(errors="ignore").splitlines():
        if line.startswith("MODEL"):
            in_model = True
            continue
        if in_model and line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM") or len(line) < 54:
            continue
        atom = line[12:16].strip()
        altloc = line[16].strip()
        resname_raw = line[17:20].strip().upper()
        chain = (line[21] or " ").strip() or "_"
        try:
            resseq = int(line[22:26])
        except Exception:
            continue
        icode = line[26].strip() or "_"
        try:
            pos = np.asarray([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float32)
        except Exception:
            continue
        try:
            occ = float(line[54:60]) if len(line) >= 60 else 0.0
        except Exception:
            occ = 0.0
        key = (chain, resseq, icode)
        if key not in table:
            resname, is_modified = map_resname(resname_raw)
            table[key] = {
                "chain": chain,
                "resseq": resseq,
                "icode": icode,
                "resname_raw": resname_raw,
                "resname": resname,
                "is_modified": bool(is_modified),
                "atom_records_by_altloc": {},
            }
        alt_records = table[key]["atom_records_by_altloc"].setdefault(
            altloc, {}
        )
        prev = alt_records.get(atom)
        cur = (
            float(occ),
            pos,
            _atom_element_from_pdb_line(line, atom),
        )
        if prev is None or cur[0] > prev[0]:
            alt_records[atom] = cur
    # simplify atom records and compute CA/centroid
    clean: Dict[Tuple[str, int, str], Dict[str, Any]] = {}
    for key, r in table.items():
        records_by_alt = r["atom_records_by_altloc"]
        named_altlocs = sorted(alt for alt in records_by_alt if alt)
        selected_altloc = ""
        if named_altlocs:
            selected_altloc = max(
                named_altlocs,
                key=lambda alt: (
                    sum(float(value[0]) for value in records_by_alt[alt].values()),
                    len(records_by_alt[alt]),
                    1 if alt == "A" else 0,
                    # Deterministic lexical tie-break, preferring lower labels.
                    tuple(-ord(ch) for ch in alt),
                ),
            )
        selected_records = dict(records_by_alt.get("", {}))
        if selected_altloc:
            selected_records.update(records_by_alt[selected_altloc])
        atoms = {
            atom: np.asarray(value[1], dtype=np.float32)
            for atom, value in selected_records.items()
        }
        elements = {
            atom: str(value[2]) for atom, value in selected_records.items()
        }
        if not atoms:
            continue
        coords = np.stack(list(atoms.values()), axis=0)
        centroid = coords.mean(axis=0).astype(np.float32)
        ca = np.asarray(atoms.get("CA", centroid), dtype=np.float32)
        clean[key] = dict(r)
        clean[key].pop("atom_records_by_altloc", None)
        clean[key]["atoms"] = atoms
        clean[key]["elements"] = elements
        clean[key]["selected_altloc"] = selected_altloc or "_"
        clean[key]["available_altlocs"] = named_altlocs
        clean[key]["centroid"] = centroid
        clean[key]["ca"] = ca
        clean[key]["has_ca"] = "CA" in atoms
        clean[key]["bb_complete"] = all(a in atoms for a in ("N", "CA", "C", "O"))
    return clean


def _residue_order_from_graph_like_ids(ids: Iterable[str]) -> List[Tuple[str, int, str]]:
    out: List[Tuple[str, int, str]] = []
    for s in ids:
        # build_protein_residue_graph stores chain:resseq:icode:resname
        parts = str(s).split(":")
        if len(parts) >= 3:
            chain = parts[0] or "_"
            try:
                resseq = int(parts[1])
            except Exception:
                resseq = 0
            icode = parts[2] or "_"
            out.append((chain, resseq, icode))
    return out


_AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "UNK": "X",
}


def _residue_one_letter(res: Dict[str, Any]) -> str:
    return _AA3_TO_1.get(str(res.get("resname", "UNK")).upper(), "X")


def _chain_entries_from_keys(table: Dict[Tuple[str, int, str], Dict[str, Any]], keys: Sequence[Tuple[str, int, str]] | None = None) -> Dict[str, List[Tuple[Tuple[str, int, str], str]]]:
    """Return ordered residue entries by chain for sequence-based apo/holo mapping."""
    if keys is None:
        keys = sorted(table.keys(), key=lambda k: (str(k[0]), int(k[1]), str(k[2])))
    out: Dict[str, List[Tuple[Tuple[str, int, str], str]]] = {}
    for k in keys:
        if k not in table:
            continue
        if not table[k].get("has_ca", False):
            continue
        out.setdefault(str(k[0]), []).append((k, _residue_one_letter(table[k])))
    return out


def _align_residue_sequences(
    apo_entries: Sequence[Tuple[Tuple[str, int, str], str]],
    holo_entries: Sequence[Tuple[Tuple[str, int, str], str]],
) -> Tuple[Dict[Tuple[str, int, str], Tuple[str, int, str]], Dict[str, Any]]:
    """Small Needleman-Wunsch mapper for one apo chain against one holo chain.

    This is deliberately dependency-free so Apo2Mol preprocessing works on the
    user's remote environment.  It is used only for target-side mapping; it never
    becomes a model-forward input.  Exact residue-number/chain matching is still
    preferred, but this rescues Apo2Mol cases where apo/holo chain IDs or residue
    numbering differ even though the sequences match.
    """
    na, nh = len(apo_entries), len(holo_entries)
    if na == 0 or nh == 0:
        return {}, {"aligned_pairs": 0, "matches": 0, "score": -1e9, "identity": 0.0, "coverage": 0.0}
    gap = -2.0
    dp = np.zeros((na + 1, nh + 1), dtype=np.float32)
    bt = np.zeros((na + 1, nh + 1), dtype=np.int8)  # 0 diag, 1 up, 2 left
    for i in range(1, na + 1):
        dp[i, 0] = dp[i - 1, 0] + gap
        bt[i, 0] = 1
    for j in range(1, nh + 1):
        dp[0, j] = dp[0, j - 1] + gap
        bt[0, j] = 2
    for i in range(1, na + 1):
        ai = apo_entries[i - 1][1]
        for j in range(1, nh + 1):
            hj = holo_entries[j - 1][1]
            if ai == hj and ai != "X":
                sub = 3.0
            elif ai == "X" or hj == "X":
                sub = 0.0
            else:
                sub = -1.0
            cand = (dp[i - 1, j - 1] + sub, dp[i - 1, j] + gap, dp[i, j - 1] + gap)
            b = int(np.argmax(cand))
            dp[i, j] = cand[b]
            bt[i, j] = b
    i, j = na, nh
    mapping: Dict[Tuple[str, int, str], Tuple[str, int, str]] = {}
    aligned = 0
    matches = 0
    while i > 0 or j > 0:
        b = int(bt[i, j]) if i >= 0 and j >= 0 else 0
        if i > 0 and j > 0 and b == 0:
            ak, aa = apo_entries[i - 1]
            hk, ha = holo_entries[j - 1]
            aligned += 1
            if aa == ha or aa == "X" or ha == "X":
                mapping[ak] = hk
                if aa == ha and aa != "X":
                    matches += 1
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or b == 1):
            i -= 1
        else:
            j -= 1
    identity = float(matches) / float(max(1, aligned))
    coverage = float(len(mapping)) / float(max(1, min(na, nh)))
    return mapping, {
        "aligned_pairs": int(aligned),
        "mapped_pairs": int(len(mapping)),
        "matches": int(matches),
        "score": float(dp[na, nh]),
        "identity": float(identity),
        "coverage": float(coverage),
    }


def _build_apo_holo_residue_mapping_legacy(
    apo: Dict[Tuple[str, int, str], Dict[str, Any]],
    holo: Dict[Tuple[str, int, str], Dict[str, Any]],
    graph_keys: Sequence[Tuple[str, int, str]],
) -> Tuple[Dict[Tuple[str, int, str], Tuple[str, int, str]], Dict[str, Any]]:
    """Map apo graph residues to holo residues using exact keys, then sequence alignment.

    The original v0.3 cache builder only used exact ``chain:resseq:icode`` keys,
    causing complete failure for Apo2Mol entries whose apo/holo chain names differ
    (the observed n_common_res=0 cases).  This mapper keeps exact matches when
    available and rescues the remaining chains by a global injective chain
    assignment over sequence alignments.  The mapping and its confidence are
    saved for audit/loss masking.
    """
    graph_keys = [k for k in graph_keys if k in apo]
    exact: Dict[Tuple[str, int, str], Tuple[str, int, str]] = {}
    for k in graph_keys:
        if k in holo and apo[k].get("has_ca") and holo[k].get("has_ca"):
            # Avoid mapping obvious residue-type mismatches unless one side is unknown.
            aa = _residue_one_letter(apo[k])
            hh = _residue_one_letter(holo[k])
            if aa == hh or aa == "X" or hh == "X":
                exact[k] = k
    # Do not commit every coincidental exact key before deciding the chain-level
    # correspondence.  Apo/holo structures can use shifted residue numbering:
    # a handful of same-number, same-type residues may then match by accident.
    # Reserving their holo chain would remove that same chain from the sequence
    # assignment below, while keeping them alongside the sequence mapping can
    # create duplicate holo targets.  Only sufficiently complete exact chains
    # are committed up front; unresolved chains are mapped as a whole.
    mapping: Dict[Tuple[str, int, str], Tuple[str, int, str]] = {}
    apo_by_chain = _chain_entries_from_keys(apo, graph_keys)
    holo_by_chain = _chain_entries_from_keys(holo)
    used_holo_chains: set[str] = set()
    chain_map: Dict[str, str] = {}
    chain_scores: Dict[str, Any] = {}

    unresolved_apo: list[str] = []
    for achain, aentries in apo_by_chain.items():
        exact_for_chain = {
            ak: exact[ak]
            for ak, _ in aentries
            if ak in exact
        }
        n_exact = len(exact_for_chain)
        # Match the downstream protein-target coverage contract.  Short chains
        # can still be resolved exactly when every residue matches.
        required_exact = min(
            len(aentries),
            max(10, int(math.ceil(0.80 * len(aentries)))),
        )
        if n_exact >= required_exact:
            mapping.update(exact_for_chain)
            chain_map[achain] = achain
            used_holo_chains.add(achain)
            chain_scores[achain] = {
                "method": "exact",
                "mapped_pairs": int(n_exact),
                "coverage": float(n_exact) / float(max(1, len(aentries))),
            }
        else:
            unresolved_apo.append(achain)

    available_holo = [
        chain for chain in sorted(holo_by_chain) if chain not in used_holo_chains
    ]
    candidates: dict[tuple[str, str], tuple[dict, dict[str, Any]]] = {}
    assigned_apo_chains: set[str] = set()
    if unresolved_apo and available_holo:
        from scipy.optimize import linear_sum_assignment

        score_matrix = np.full(
            (len(unresolved_apo), len(available_holo)), -1.0e12, dtype=np.float64
        )
        for ai, achain in enumerate(unresolved_apo):
            aentries = apo_by_chain[achain]
            for hi, hchain in enumerate(available_holo):
                cand_map, stats = _align_residue_sequences(
                    aentries, holo_by_chain[hchain]
                )
                candidates[(achain, hchain)] = (cand_map, stats)
                # Lexicographic priority encoded at separated scales.
                score_matrix[ai, hi] = (
                    float(stats.get("coverage", 0.0)) * 1.0e6
                    + float(stats.get("identity", 0.0)) * 1.0e3
                    + float(stats.get("score", -1.0e9))
                )
        row_ind, col_ind = linear_sum_assignment(-score_matrix)
        for ai, hi in zip(row_ind.tolist(), col_ind.tolist()):
            achain = unresolved_apo[ai]
            hchain = available_holo[hi]
            cand_map, stats = candidates[(achain, hchain)]
            aentries = apo_by_chain[achain]
            hentries = holo_by_chain[hchain]
            minimum_pairs = max(10, int(0.25 * min(len(aentries), len(hentries))))
            if int(stats.get("mapped_pairs", 0)) < minimum_pairs:
                continue
            # No partial exact entries from an unresolved chain were committed,
            # so the selected injective sequence mapping is authoritative for
            # this chain and cannot collide with coincidental residue numbers.
            mapping.update(cand_map)
            chain_map[achain] = hchain
            used_holo_chains.add(hchain)
            assigned_apo_chains.add(achain)
            stats = dict(stats)
            stats["method"] = "sequence_alignment_injective_assignment"
            chain_scores[achain] = stats

    # If no acceptable sequence assignment exists, retain non-conflicting exact
    # residue pairs as partial supervision instead of silently discarding them.
    mapped_target_keys = set(mapping.values())
    for achain in unresolved_apo:
        if achain in assigned_apo_chains:
            continue
        partial = {
            ak: hk
            for ak, hk in exact.items()
            if str(ak[0]) == achain and hk not in mapped_target_keys
        }
        if not partial:
            continue
        mapping.update(partial)
        mapped_target_keys.update(partial.values())
        chain_map[achain] = achain
        chain_scores[achain] = {
            "method": "partial_exact_no_sequence_assignment",
            "mapped_pairs": int(len(partial)),
            "coverage": float(len(partial))
            / float(max(1, len(apo_by_chain[achain]))),
        }

    mapped = [k for k in graph_keys if k in mapping]
    exact_count = sum(1 for k in mapped if mapping[k] == k)
    mapped_targets = [mapping[k] for k in mapped]
    duplicate_target_count = len(mapped_targets) - len(set(mapped_targets))
    if duplicate_target_count:
        raise RuntimeError(
            "APO_HOLO_RESIDUE_MAPPING_NOT_INJECTIVE:"
            f"duplicate_target_count={duplicate_target_count}"
        )
    meta = {
        "schema": "coflow_mapping_sidecar_v0.5_injective",
        "mapping_method": "exact_plus_injective_chain_sequence_assignment",
        "n_graph_res": int(len(graph_keys)),
        "n_mapped_res": int(len(mapped)),
        "n_exact_res": int(exact_count),
        "common_res_ratio": float(len(mapped)) / float(max(1, len(graph_keys))),
        "chain_map": chain_map,
        "chain_scores": chain_scores,
        "mapping_duplicate_target_res": int(duplicate_target_count),
        "mapping_is_injective": True,
    }
    return mapping, meta



def _build_apo_holo_residue_mapping(
    apo: Dict[Tuple[str, int, str], Dict[str, Any]],
    holo: Dict[Tuple[str, int, str], Dict[str, Any]],
    graph_keys: Sequence[Tuple[str, int, str]],
    *,
    mapping_protocol: str = "assembly_geometry_v2",
) -> Tuple[Dict[Tuple[str, int, str], Tuple[str, int, str]], Dict[str, Any]]:
    """Versioned TARGET-only mapper; legacy is explicit for historical replay."""
    baseline, meta = _build_apo_holo_residue_mapping_legacy(apo, holo, graph_keys)
    if mapping_protocol == "legacy_v05":
        return baseline, meta
    if mapping_protocol not in ("assembly_geometry_v1", "assembly_geometry_v2"):
        raise ValueError("UNKNOWN_APO_HOLO_MAPPING_PROTOCOL:" + mapping_protocol)
    from .assembly_mapping import refine_assembly_mapping
    return refine_assembly_mapping(
        apo, holo, list(graph_keys), baseline, meta,
        chain_entries=_chain_entries_from_keys, aligner=_align_residue_sequences,
        direct_target_sequence=mapping_protocol=="assembly_geometry_v2",
    )


def build_apo_holo_residue_mapping_for_audit(
    apo: Dict[Tuple[str, int, str], Dict[str, Any]],
    holo: Dict[Tuple[str, int, str], Dict[str, Any]],
    graph_keys: Sequence[Tuple[str, int, str]] | None = None,
) -> Tuple[Dict[Tuple[str, int, str], Tuple[str, int, str]], Dict[str, Any]]:
    """Public read-only wrapper for the project apo->holo residue mapper.

    This does not define a new mapping algorithm.  It exposes the same mapping
    primitive used by PT target construction so lightweight preflight audits
    can measure mapping coverage/injectivity without copying the implementation.
    """

    if graph_keys is None:
        graph_keys = [
            key
            for key, residue in apo.items()
            if bool(residue.get("has_ca", False))
        ]
    return _build_apo_holo_residue_mapping(apo, holo, list(graph_keys))


def residue_chi_angles_for_audit(
    residue: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """Expose the project K<=4 chi measurement for read-only feasibility audit."""

    return _chi_all_deg(residue)


def residue_backbone_frame_for_audit(
    residue: Dict[str, Any],
) -> Tuple[np.ndarray, bool]:
    """Expose the project N-CA-C frame feasibility convention for audits."""

    return _residue_backbone_frame(residue)

def _mapped_pocket_keys_to_apo(
    apo_pocket_keys: set[Tuple[str, int, str]],
    holo_pocket_keys: set[Tuple[str, int, str]],
    apo_to_holo: Dict[Tuple[str, int, str], Tuple[str, int, str]],
) -> set[Tuple[str, int, str]]:
    out = set(apo_pocket_keys)
    holo_to_apo: Dict[Tuple[str, int, str], Tuple[str, int, str]] = {hk: ak for ak, hk in apo_to_holo.items()}
    for hk in holo_pocket_keys:
        ak = holo_to_apo.get(hk)
        if ak is not None:
            out.add(ak)
    return out


def _kabsch_mobile_to_target(mobile: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return R,t for ``mobile @ R.T + t ~= target`` and RMSD."""
    mobile = np.asarray(mobile, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if mobile.shape != target.shape or mobile.ndim != 2 or mobile.shape[1] != 3 or mobile.shape[0] < 3:
        R = np.eye(3, dtype=np.float32)
        t = np.zeros((3,), dtype=np.float32)
        return R, t, float("inf")
    cm = mobile.mean(axis=0)
    ct = target.mean(axis=0)
    X = mobile - cm
    Y = target - ct
    H = X.T @ Y
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = ct - cm @ R.T
    aligned = mobile @ R.T + t
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=1))))
    return R.astype(np.float32), t.astype(np.float32), rmsd


def apply_transform(x: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return (x @ np.asarray(R, dtype=np.float32).T + np.asarray(t, dtype=np.float32)).astype(np.float32)


_SYMMETRIC_ATOM_RENAME_GROUPS: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "ASP": (("OD1", "OD2"),),
    "GLU": (("OE1", "OE2"),),
    "PHE": (("CD1", "CD2"), ("CE1", "CE2")),
    "TYR": (("CD1", "CD2"), ("CE1", "CE2")),
}


def _resolve_symmetric_holo_atom_names(
    apo_res: Dict[str, Any], holo_res_aligned: Dict[str, Any]
) -> Tuple[Dict[str, Any], bool]:
    """Choose the symmetry-equivalent holo naming closest to apo coordinates.

    This is target canonicalization only.  It does not change chemistry or the
    model action set; it prevents equivalent PDB atom labels from creating a
    false chi/all-atom displacement target.
    """

    residue_name = str(apo_res.get("resname", "UNK")).upper()
    swaps = _SYMMETRIC_ATOM_RENAME_GROUPS.get(residue_name, ())
    if not swaps:
        return holo_res_aligned, False
    apo_atoms = apo_res.get("atoms", {})
    holo_atoms = holo_res_aligned.get("atoms", {})
    if not all(
        left in apo_atoms
        and right in apo_atoms
        and left in holo_atoms
        and right in holo_atoms
        for left, right in swaps
    ):
        return holo_res_aligned, False

    direct_cost = 0.0
    swapped_cost = 0.0
    for left, right in swaps:
        direct_cost += float(np.sum((apo_atoms[left] - holo_atoms[left]) ** 2))
        direct_cost += float(np.sum((apo_atoms[right] - holo_atoms[right]) ** 2))
        swapped_cost += float(np.sum((apo_atoms[left] - holo_atoms[right]) ** 2))
        swapped_cost += float(np.sum((apo_atoms[right] - holo_atoms[left]) ** 2))
    if swapped_cost >= direct_cost:
        return holo_res_aligned, False
    out = dict(holo_res_aligned)
    out_atoms = dict(holo_atoms)
    out_elements = dict(holo_res_aligned.get("elements", {}))
    for left, right in swaps:
        out_atoms[left], out_atoms[right] = out_atoms[right], out_atoms[left]
        if left in out_elements and right in out_elements:
            out_elements[left], out_elements[right] = (
                out_elements[right],
                out_elements[left],
            )
    out["atoms"] = out_atoms
    out["elements"] = out_elements
    out["symmetric_atom_renaming_applied"] = True
    return out, True


def transform_rdkit_mol(mol: "Chem.Mol", R: np.ndarray, t: np.ndarray) -> "Chem.Mol":
    if Chem is None:
        raise RuntimeError("RDKit is required to transform ligand coordinates")
    m = Chem.Mol(mol)
    if m.GetNumConformers() == 0:
        return m
    conf = m.GetConformer()
    for i in range(m.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        q = apply_transform(np.asarray([[p.x, p.y, p.z]], dtype=np.float32), R, t)[0]
        conf.SetAtomPosition(i, (float(q[0]), float(q[1]), float(q[2])))
    return m


def _ligand_coords(mol: "Chem.Mol") -> np.ndarray:
    conf = mol.GetConformer()
    xyz = np.zeros((mol.GetNumAtoms(), 3), dtype=np.float32)
    for i in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        xyz[i] = [float(p.x), float(p.y), float(p.z)]
    return xyz


def _dihedral_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> float:
    # Stable signed dihedral in degrees in (-180, 180].
    b0 = a - b
    b1 = c - b
    b2 = d - c
    b1n = b1 / (np.linalg.norm(b1) + 1e-8)
    v = b0 - np.dot(b0, b1n) * b1n
    w = b2 - np.dot(b2, b1n) * b1n
    x = np.dot(v, w)
    y = np.dot(np.cross(b1n, v), w)
    return float(np.degrees(np.arctan2(y, x)))


def _wrap_deg(x: np.ndarray | float) -> np.ndarray | float:
    return ((np.asarray(x) + 180.0) % 360.0) - 180.0


def _chi1_deg(res: Dict[str, Any]) -> Tuple[float, bool]:
    resname = str(res.get("resname", "UNK"))
    if resname not in CHI1_FOUR_ATOMS:
        return 0.0, False
    atoms = res.get("atoms", {})
    names = CHI1_FOUR_ATOMS[resname]
    if not all(a in atoms for a in names):
        return 0.0, False
    return _dihedral_deg(*(atoms[a] for a in names)), True


def _chi_all_deg(res: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Return chi1-chi4 angles and valid mask for one residue."""
    angles = np.zeros((4,), dtype=np.float32)
    valid = np.zeros((4,), dtype=np.uint8)
    resname = str(res.get("resname", "UNK"))
    atoms = res.get("atoms", {})
    for i, names in enumerate(CHI_TEMPLATES_FULL.get(resname, [])[:4]):
        if all(a in atoms for a in names):
            angles[i] = float(_dihedral_deg(*(atoms[a] for a in names)))
            valid[i] = 1
    return angles, valid


def _unit(v: np.ndarray, eps: float = 1e-8) -> Tuple[np.ndarray, bool]:
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    if n < eps:
        return np.zeros_like(v, dtype=np.float32), False
    return (v / n).astype(np.float32), True


def _residue_backbone_frame(res: Dict[str, Any]) -> Tuple[np.ndarray, bool]:
    """Build a local residue frame from N-CA-C atoms.

    Columns of the returned matrix are global x/y/z axes of the residue local
    frame.  The frame is stable enough for supervised local rotation targets but
    remains a sidecar target only; it is not used as model input.
    """
    atoms = res.get("atoms", {})
    if not all(a in atoms for a in ("N", "CA", "C")):
        return np.eye(3, dtype=np.float32), False
    ca = atoms["CA"].astype(np.float32)
    x_axis, okx = _unit(atoms["C"].astype(np.float32) - ca)
    n_vec = atoms["N"].astype(np.float32) - ca
    y_raw = n_vec - float(np.dot(n_vec, x_axis)) * x_axis
    y_axis, oky = _unit(y_raw)
    if not (okx and oky):
        return np.eye(3, dtype=np.float32), False
    z_axis, okz = _unit(np.cross(x_axis, y_axis))
    if not okz:
        return np.eye(3, dtype=np.float32), False
    # Re-orthogonalize y to reduce numeric drift.
    y_axis = np.cross(z_axis, x_axis).astype(np.float32)
    R = np.stack([x_axis, y_axis, z_axis], axis=1).astype(np.float32)
    return R, True


def _rotmat_to_rotvec(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = float(np.trace(R))
    cos = max(-1.0, min(1.0, (tr - 1.0) * 0.5))
    angle = math.acos(cos)
    if angle < 1e-7:
        return np.zeros((3,), dtype=np.float32)
    axis = np.asarray([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1],
    ], dtype=np.float64)
    denom = 2.0 * math.sin(angle)
    if abs(denom) < 1e-8:
        # Near pi: fall back to diagonal extraction.
        axis = np.sqrt(np.maximum(np.diag(R) + 1.0, 0.0))
        if np.linalg.norm(axis) < 1e-8:
            axis = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        axis = axis / denom
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    return (axis * angle).astype(np.float32)


def _expand_mask_by_sequence(graph_keys: Sequence[Tuple[str, int, str]], mask: np.ndarray, radius: int = 2) -> np.ndarray:
    """Expand a residue mask to nearby sequence-neighbor residues in the same chain."""
    out = np.asarray(mask, dtype=np.uint8).copy()
    active = np.nonzero(np.asarray(mask).astype(bool))[0].tolist()
    for i in active:
        ci, ri, _ = graph_keys[i]
        for j, (cj, rj, _) in enumerate(graph_keys):
            if ci == cj and abs(int(rj) - int(ri)) <= int(radius):
                out[j] = 1
    return out.astype(np.uint8)


def _segments_from_mask(graph_keys: Sequence[Tuple[str, int, str]], mask: np.ndarray, min_len: int = 3) -> List[Dict[str, Any]]:
    """Return consecutive same-chain residue segments for loop/block supervision."""
    idxs = [int(i) for i in np.nonzero(np.asarray(mask).astype(bool))[0].tolist()]
    segs: List[Dict[str, Any]] = []
    cur: List[int] = []
    prev_key = None
    for i in idxs:
        key = graph_keys[i]
        if prev_key is not None and key[0] == prev_key[0] and int(key[1]) == int(prev_key[1]) + 1:
            cur.append(i)
        else:
            if len(cur) >= int(min_len):
                segs.append({"chain": graph_keys[cur[0]][0], "start_resseq": int(graph_keys[cur[0]][1]), "end_resseq": int(graph_keys[cur[-1]][1]), "indices": cur})
            cur = [i]
        prev_key = key
    if len(cur) >= int(min_len):
        segs.append({"chain": graph_keys[cur[0]][0], "start_resseq": int(graph_keys[cur[0]][1]), "end_resseq": int(graph_keys[cur[-1]][1]), "indices": cur})
    return segs


def _torsions_from_quads(coords: np.ndarray, quads: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    coords = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    q = np.asarray(quads, dtype=np.int64).reshape(-1, 4) if np.asarray(quads).size else np.zeros((0, 4), dtype=np.int64)
    if q.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.uint8)

    n_atom = int(coords.shape[0])
    index_valid = np.all((q >= 0) & (q < n_atom), axis=-1)
    safe = np.clip(q, 0, max(0, n_atom - 1))
    points = coords[safe]
    b0 = points[:, 0] - points[:, 1]
    b1 = points[:, 2] - points[:, 1]
    b2 = points[:, 3] - points[:, 2]
    eps = 1e-12
    b1_norm = np.linalg.norm(b1, axis=-1, keepdims=True)
    b1_unit = b1 / np.maximum(b1_norm, eps)
    v = b0 - np.sum(b0 * b1_unit, axis=-1, keepdims=True) * b1_unit
    w = b2 - np.sum(b2 * b1_unit, axis=-1, keepdims=True) * b1_unit
    v_norm = np.linalg.norm(v, axis=-1)
    w_norm = np.linalg.norm(w, axis=-1)
    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1_unit, v) * w, axis=-1)
    values_rad = np.arctan2(y, x)
    valid = (
        index_valid
        & np.isfinite(points).all(axis=-1).all(axis=-1)
        & (b1_norm[:, 0] > eps)
        & (v_norm > eps)
        & (w_norm > eps)
        & np.isfinite(values_rad)
    )
    values_deg = np.rad2deg(values_rad).astype(np.float32)
    values_deg[~valid] = 0.0
    return values_deg, valid.astype(np.uint8)


def _unwrap_angle_pair_deg(start: np.ndarray, end: np.ndarray, valid: np.ndarray | None = None, *, flip_threshold_deg: float = 30.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Choose an unwrapped torsion endpoint and direction class.

    Cold-inbetweening emphasizes that a torsion endpoint is not fully specified
    by a wrapped angle: a bond can move through the short arc, or through an
    alternative +/-360-degree route when the local geometry requires it.  This
    helper stores the default low-energy short-arc target and a flip class that
    downstream code can override/refine with clash-aware path search.

    Returns
    -------
    end_unwrapped:
        Endpoint angle in the same unwrapped branch as ``start``.
    delta_unwrapped:
        ``end_unwrapped - start`` in degrees.
    direction:
        -1/0/+1 according to the chosen signed direction.
    flip_class:
        0 = short arc (<= threshold), +1 = positive long/ambiguous candidate,
        -1 = negative long/ambiguous candidate.  The current v0.3 default keeps
        the short arc but records the ambiguity for TorsionFlow/ChiFlow losses.
    """
    st = np.asarray(start, dtype=np.float32)
    en = np.asarray(end, dtype=np.float32)
    delta_short = np.asarray(_wrap_deg(en - st), dtype=np.float32)
    end_unwrapped = (st + delta_short).astype(np.float32)
    direction = np.sign(delta_short).astype(np.int8)
    if valid is None:
        vv = np.ones_like(delta_short, dtype=bool)
    else:
        vv = np.asarray(valid).astype(bool)
    flip_class = np.zeros_like(delta_short, dtype=np.int8)
    amb = np.logical_and(vv, np.abs(delta_short) > float(flip_threshold_deg))
    flip_class[amb] = direction[amb]
    direction[np.logical_not(vv)] = 0
    flip_class[np.logical_not(vv)] = 0
    return end_unwrapped.astype(np.float32), delta_short.astype(np.float32), direction.astype(np.int8), flip_class.astype(np.int8)


def _coldbridge_p_grid(n_steps: int = 11) -> np.ndarray:
    return np.linspace(0.0, 1.0, int(max(2, n_steps)), dtype=np.float32)


def _interp_schedule(p_grid: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Interpolate a B0-B5 schedule onto a dense p-grid."""
    p_grid = np.asarray(p_grid, dtype=np.float32).reshape(-1)
    knots = np.asarray(knots, dtype=np.float32)
    x = np.linspace(0.0, 1.0, knots.shape[0], dtype=np.float32)
    if knots.ndim == 1:
        return np.interp(p_grid, x, knots).astype(np.float32)
    flat = knots.reshape(knots.shape[0], -1)
    out = np.stack([np.interp(p_grid, x, flat[:, i]) for i in range(flat.shape[1])], axis=1)
    return out.reshape((p_grid.shape[0],) + tuple(knots.shape[1:])).astype(np.float32)


def _harmonic_basis(p_grid: np.ndarray, order: int = 3) -> np.ndarray:
    p_grid = np.asarray(p_grid, dtype=np.float32).reshape(-1)
    order = int(max(0, order))
    if order <= 0:
        return np.zeros((p_grid.shape[0], 0), dtype=np.float32)
    return np.stack([np.sin((j + 1) * np.pi * p_grid) for j in range(order)], axis=1).astype(np.float32)


def _fit_harmonic_coeff_to_path(
    start: np.ndarray,
    delta: np.ndarray,
    p_grid: np.ndarray,
    target_path: np.ndarray,
    *,
    order: int = 3,
    ridge: float = 1.0e-6,
) -> np.ndarray:
    """Least-squares fit endpoint-fixed harmonic coefficients to a target path."""
    start_a = np.asarray(start, dtype=np.float32)
    delta_a = np.asarray(delta, dtype=np.float32)
    p = np.asarray(p_grid, dtype=np.float32).reshape(-1)
    target = np.asarray(target_path, dtype=np.float32)
    order = int(max(0, order))
    if order == 0 or p.shape[0] == 0 or target.shape[:1] != (p.shape[0],) or target.shape[1:] != start_a.shape:
        return np.zeros((*start_a.shape, order), dtype=np.float32)
    base = start_a[None, ...] + p.reshape(-1, *([1] * start_a.ndim)) * delta_a[None, ...]
    residual = (target - base).reshape(p.shape[0], -1).astype(np.float64)
    basis = _harmonic_basis(p, order).astype(np.float64)
    if basis.shape[1] == 0 or residual.shape[1] == 0:
        return np.zeros((*start_a.shape, order), dtype=np.float32)
    lhs = basis.T @ basis + float(ridge) * np.eye(basis.shape[1], dtype=np.float64)
    rhs = basis.T @ residual
    try:
        coeff = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        coeff = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    return coeff.T.reshape(*start_a.shape, order).astype(np.float32)


def _linear_harmonic_path_deg(start_deg: np.ndarray, delta_deg: np.ndarray, p_grid: np.ndarray, coeff: np.ndarray | None = None) -> np.ndarray:
    """Endpoint-fixed torsion path: linear term plus optional sin harmonics."""
    start = np.asarray(start_deg, dtype=np.float32)
    delta = np.asarray(delta_deg, dtype=np.float32)
    p_grid = np.asarray(p_grid, dtype=np.float32).reshape(-1)
    path = start[None, ...] + p_grid.reshape(-1, *([1] * start.ndim)) * delta[None, ...]
    if coeff is not None:
        coeff = np.asarray(coeff, dtype=np.float32)
        if coeff.size:
            B = _harmonic_basis(p_grid, coeff.shape[-1])
            # coeff shape [..., order]
            harm = np.tensordot(B, coeff, axes=([1], [-1]))
            path = path + harm
    return np.asarray(_wrap_deg(path), dtype=np.float32)


def _linear_harmonic_path_unwrapped_deg(start_deg: np.ndarray, delta_deg: np.ndarray, p_grid: np.ndarray, coeff: np.ndarray | None = None) -> np.ndarray:
    """Endpoint-fixed harmonic path without wrapping, for torsion application."""
    start = np.asarray(start_deg, dtype=np.float32)
    delta = np.asarray(delta_deg, dtype=np.float32)
    p_grid = np.asarray(p_grid, dtype=np.float32).reshape(-1)
    path = start[None, ...] + p_grid.reshape(-1, *([1] * start.ndim)) * delta[None, ...]
    if coeff is not None:
        coeff = np.asarray(coeff, dtype=np.float32)
        if coeff.size:
            B = _harmonic_basis(p_grid, coeff.shape[-1])
            path = path + np.tensordot(B, coeff, axes=([1], [-1]))
    return path.astype(np.float32)


def _ligand_coords_from_torsion_harmonic_path(
    *,
    seed_coords: np.ndarray,
    centers_path: np.ndarray,
    torsion_groups: Sequence[Any],
    torsion_bonds: np.ndarray,
    seed_torsion_deg: np.ndarray,
    delta_unwrapped_deg: np.ndarray,
    p_grid: np.ndarray,
    coeff: np.ndarray,
    torsion_v2_topology: TorsionTopology | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build ligand atom path from endpoint-fixed torsion harmonics.

    Coordinates stay in the seed internal frame and are translated along the
    bridge centers. The harmonic basis is zero at p=0 and p=1, so endpoints stay
    fixed in torsion space.
    """
    seed = np.asarray(seed_coords, dtype=np.float32).reshape(-1, 3)
    centers = np.asarray(centers_path, dtype=np.float32).reshape(-1, 3)
    p_grid = np.asarray(p_grid, dtype=np.float32).reshape(-1)
    seed_t = np.asarray(seed_torsion_deg, dtype=np.float32).reshape(-1)
    delta = np.asarray(delta_unwrapped_deg, dtype=np.float32).reshape(-1)
    bonds = np.asarray(torsion_bonds, dtype=np.int64).reshape(-1, 2)
    coeff = np.asarray(coeff, dtype=np.float32)
    path_unwrapped = _linear_harmonic_path_unwrapped_deg(seed_t, delta, p_grid, coeff)
    if seed.shape[0] == 0:
        return np.zeros((p_grid.shape[0], 0, 3), dtype=np.float32), path_unwrapped
    seed_centered = (seed - seed.mean(axis=0, keepdims=True)).astype(np.float32)
    out = np.zeros((p_grid.shape[0], seed.shape[0], 3), dtype=np.float32)
    for pi in range(p_grid.shape[0]):
        if torsion_v2_topology is not None:
            # Keep legacy/data-audit imports lightweight.  The strict V2
            # updater has a Torch parity implementation, but this NumPy path
            # is imported only when a V2 topology is actually requested.
            from multiflowdock.geometry.torsion_v2 import apply_torsion_v2_numpy

            moved, _report = apply_torsion_v2_numpy(
                seed_centered,
                torsion_v2_topology,
                np.deg2rad(path_unwrapped[pi] - seed_t),
                centroid_policy="none",
                strict=True,
            )
            moved = moved.astype(np.float32)
        else:
            # Legacy sidecar builds retain their historical best-effort
            # behavior.  PT V2 always supplies ``torsion_v2_topology`` and is
            # therefore fail-closed with one signed-angle convention.
            try:
                moved = apply_torsions(
                    seed_centered,
                    torsion_groups,
                    path_unwrapped[pi] - seed_t,
                    torsion_bonds=bonds,
                ).astype(np.float32)
            except Exception:
                moved = seed_centered.copy()
        out[pi] = moved + centers[pi].reshape(1, 3)
    return out.astype(np.float32), path_unwrapped.astype(np.float32)


def _protein_atom_linear_path(pa0: np.ndarray, pa1: np.ndarray, valid: np.ndarray, p_grid: np.ndarray) -> np.ndarray:
    pa0 = np.asarray(pa0, dtype=np.float32).reshape(-1, 3)
    pa1 = np.asarray(pa1, dtype=np.float32).reshape(-1, 3)
    valid = np.asarray(valid, dtype=np.uint8).reshape(-1).astype(bool)
    if pa1.shape != pa0.shape:
        pa1 = pa0.copy()
    if valid.shape[0] != pa0.shape[0]:
        valid = np.zeros((pa0.shape[0],), dtype=bool)
    pa1_eff = pa1.copy()
    pa1_eff[~valid] = pa0[~valid]
    p = np.asarray(p_grid, dtype=np.float32).reshape(-1)
    return (pa0[None, :, :] + p[:, None, None] * (pa1_eff - pa0)[None, :, :]).astype(np.float32)


def _pair_distance_path_from_local_pairs(protein_path: np.ndarray, ligand_path: np.ndarray, pair_index: np.ndarray) -> np.ndarray:
    pair = np.asarray(pair_index, dtype=np.int64).reshape(-1, 2)
    P = int(np.asarray(ligand_path).shape[0])
    M = int(pair.shape[0])
    if M == 0:
        return np.zeros((P, 0), dtype=np.float32)
    protein_path = np.asarray(protein_path, dtype=np.float32)
    ligand_path = np.asarray(ligand_path, dtype=np.float32)
    n_p = int(protein_path.shape[1]) if protein_path.ndim == 3 else 0
    n_l = int(ligand_path.shape[1]) if ligand_path.ndim == 3 else 0
    out = np.zeros((P, M), dtype=np.float32)
    valid = np.logical_and(pair >= 0, pair < (n_p + n_l)).all(axis=1)
    if not bool(valid.any()):
        return out
    for pi in range(P):
        combined = np.concatenate([protein_path[pi], ligand_path[pi]], axis=0)
        a = pair[valid, 0]
        b = pair[valid, 1]
        out[pi, valid] = np.linalg.norm(combined[a] - combined[b], axis=1).astype(np.float32)
    return out


def _weighted_pair_path_objective(
    pred: np.ndarray,
    target: np.ndarray,
    weight: np.ndarray,
    coeff: np.ndarray,
    path_unwrapped: np.ndarray,
    *,
    coeff_l2: float = 2.5e-4,
    smooth_l2: float = 1.0e-5,
) -> float:
    pred = np.asarray(pred, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    if pred.shape != target.shape or pred.size == 0:
        return 0.0
    w = np.asarray(weight, dtype=np.float32).reshape(-1)
    if w.shape[0] != pred.shape[1] or float(w.sum()) <= 0.0:
        w = np.ones((pred.shape[1],), dtype=np.float32)
    diff = pred - target
    data = float(((diff * diff) * w[None, :]).sum() / (float(w.sum()) * float(pred.shape[0]) + 1e-8))
    reg = float(coeff_l2) * float(np.mean(np.square(np.asarray(coeff, dtype=np.float32)))) if coeff.size else 0.0
    if np.asarray(path_unwrapped).ndim >= 2 and path_unwrapped.shape[0] >= 3:
        d2 = path_unwrapped[2:] - 2.0 * path_unwrapped[1:-1] + path_unwrapped[:-2]
        smooth = float(smooth_l2) * float(np.mean(np.square(d2)))
    else:
        smooth = 0.0
    return data + reg + smooth


def _optimize_ligand_torsion_harmonics(
    *,
    seed_coords: np.ndarray,
    centers_path: np.ndarray,
    torsion_groups: Sequence[Any],
    torsion_bonds: np.ndarray,
    seed_torsion_deg: np.ndarray,
    delta_unwrapped_deg: np.ndarray,
    torsion_valid: np.ndarray,
    protein_atom_pos_apo: np.ndarray,
    protein_atom_pos_holo: np.ndarray,
    protein_atom_valid: np.ndarray,
    p_grid: np.ndarray,
    cold_pairs: Dict[str, np.ndarray],
    order: int = 3,
    max_active_torsions: int = 10,
    max_pairs: int = 1024,
    n_passes: int = 3,
    initial_step_deg: float = 18.0,
    max_coeff_abs_deg: float = 45.0,
    torsion_v2_topology: TorsionTopology | None = None,
) -> Dict[str, Any]:
    """Coordinate-descent harmonic optimization for ligand torsion paths.

    This is a cache-build-time approximation of cold-inbetweening refinement:
    endpoints remain fixed, and only sin(j*pi*p) coefficients are adjusted.
    """
    p_grid = np.asarray(p_grid, dtype=np.float32).reshape(-1)
    bonds = np.asarray(torsion_bonds, dtype=np.int64).reshape(-1, 2)
    seed_t = np.asarray(seed_torsion_deg, dtype=np.float32).reshape(-1)
    delta = np.asarray(delta_unwrapped_deg, dtype=np.float32).reshape(-1)
    valid = np.asarray(torsion_valid, dtype=np.uint8).reshape(-1).astype(bool)
    T = int(seed_t.shape[0])
    order = int(max(0, order))
    coeff = np.zeros((T, order), dtype=np.float32)
    meta: Dict[str, Any] = {
        "enabled": False,
        "n_active_torsions": 0,
        "n_pairs_used": 0,
        "n_evals": 0,
        "objective_before": 0.0,
        "objective_after": 0.0,
        "improvement": 0.0,
    }
    if T == 0 or order == 0 or not bool(valid.any()):
        ligand_path, path_unwrapped = _ligand_coords_from_torsion_harmonic_path(
            seed_coords=seed_coords,
            centers_path=centers_path,
            torsion_groups=torsion_groups,
            torsion_bonds=bonds,
            seed_torsion_deg=seed_t,
            delta_unwrapped_deg=delta,
            p_grid=p_grid,
            coeff=coeff,
            torsion_v2_topology=torsion_v2_topology,
        )
        return {"coeff": coeff, "ligand_path": ligand_path, "torsion_path_unwrapped": path_unwrapped, "meta": meta}

    pair_index = np.asarray(cold_pairs.get("cold_pair_index", np.zeros((0, 2), dtype=np.int64)), dtype=np.int64).reshape(-1, 2)
    target = np.asarray(cold_pairs.get("cold_pair_d_target_path", np.zeros((p_grid.shape[0], 0), dtype=np.float32)), dtype=np.float32)
    weight = np.asarray(cold_pairs.get("cold_pair_weight", np.zeros((0,), dtype=np.float32)), dtype=np.float32).reshape(-1)
    if pair_index.shape[0] == 0 or target.ndim != 2 or target.shape[1] != pair_index.shape[0]:
        ligand_path, path_unwrapped = _ligand_coords_from_torsion_harmonic_path(
            seed_coords=seed_coords,
            centers_path=centers_path,
            torsion_groups=torsion_groups,
            torsion_bonds=bonds,
            seed_torsion_deg=seed_t,
            delta_unwrapped_deg=delta,
            p_grid=p_grid,
            coeff=coeff,
            torsion_v2_topology=torsion_v2_topology,
        )
        return {"coeff": coeff, "ligand_path": ligand_path, "torsion_path_unwrapped": path_unwrapped, "meta": meta}

    if pair_index.shape[0] > int(max_pairs):
        if weight.shape[0] == pair_index.shape[0]:
            sel = np.argsort(-weight)[: int(max_pairs)]
        else:
            sel = np.arange(int(max_pairs), dtype=np.int64)
        pair_index = pair_index[sel]
        target = target[:, sel]
        weight = weight[sel] if weight.shape[0] >= int(sel.max()) + 1 else np.ones((sel.shape[0],), dtype=np.float32)

    protein_path = _protein_atom_linear_path(protein_atom_pos_apo, protein_atom_pos_holo, protein_atom_valid, p_grid)
    active = np.nonzero(np.logical_and(valid, np.abs(delta) >= 2.0))[0]
    if active.shape[0] > int(max_active_torsions):
        order_idx = np.argsort(-np.abs(delta[active]))[: int(max_active_torsions)]
        active = active[order_idx]
    active = active.astype(np.int64)

    def eval_obj(c: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        lig_path, path_unwrapped = _ligand_coords_from_torsion_harmonic_path(
            seed_coords=seed_coords,
            centers_path=centers_path,
            torsion_groups=torsion_groups,
            torsion_bonds=bonds,
            seed_torsion_deg=seed_t,
            delta_unwrapped_deg=delta,
            p_grid=p_grid,
            coeff=c,
            torsion_v2_topology=torsion_v2_topology,
        )
        pred = _pair_distance_path_from_local_pairs(protein_path, lig_path, pair_index)
        obj = _weighted_pair_path_objective(pred, target, weight, c, path_unwrapped)
        return obj, lig_path, path_unwrapped

    best, best_path, best_torsion_path = eval_obj(coeff)
    before = float(best)
    n_evals = 1
    step = float(initial_step_deg)
    for _pass in range(int(max(0, n_passes))):
        improved = False
        for tid in active.tolist():
            for oi in range(order):
                cur_val = float(coeff[tid, oi])
                best_local = best
                best_val = cur_val
                best_local_path = best_path
                best_local_torsion_path = best_torsion_path
                for sign in (1.0, -1.0):
                    trial = coeff.copy()
                    trial[tid, oi] = float(np.clip(cur_val + sign * step, -float(max_coeff_abs_deg), float(max_coeff_abs_deg)))
                    obj, lig_path, torsion_path = eval_obj(trial)
                    n_evals += 1
                    if obj + 1e-7 < best_local:
                        best_local = obj
                        best_val = float(trial[tid, oi])
                        best_local_path = lig_path
                        best_local_torsion_path = torsion_path
                if best_local + 1e-7 < best:
                    coeff[tid, oi] = best_val
                    best = best_local
                    best_path = best_local_path
                    best_torsion_path = best_local_torsion_path
                    improved = True
        step *= 0.5
        if not improved and step < 2.5:
            break
    meta.update({
        "enabled": True,
        "n_active_torsions": int(active.shape[0]),
        "n_pairs_used": int(pair_index.shape[0]),
        "n_evals": int(n_evals),
        "objective_before": before,
        "objective_after": float(best),
        "improvement": float(before - best),
        "max_abs_coeff_deg": float(np.max(np.abs(coeff))) if coeff.size else 0.0,
    })
    return {"coeff": coeff.astype(np.float32), "ligand_path": best_path.astype(np.float32), "torsion_path_unwrapped": best_torsion_path.astype(np.float32), "meta": meta}


def _residue_atom_mask_from_res_mask(atom_res_index: np.ndarray, res_mask: np.ndarray) -> np.ndarray:
    if atom_res_index.size == 0:
        return np.zeros((0,), dtype=bool)
    rm = np.asarray(res_mask).astype(bool)
    idx = np.asarray(atom_res_index, dtype=np.int64)
    ok = np.logical_and(idx >= 0, idx < rm.shape[0])
    out = np.zeros((idx.shape[0],), dtype=bool)
    out[ok] = rm[idx[ok]]
    return out


def _select_top_pairs(dist: np.ndarray, mask: np.ndarray, max_pairs: int) -> np.ndarray:
    idx = np.argwhere(mask)
    if idx.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.int64)
    vals = dist[idx[:, 0], idx[:, 1]]
    order = np.argsort(vals)[: int(max_pairs)]
    return idx[order].astype(np.int64)


def _build_coldbridge_distance_pairs(
    *,
    protein_atom_pos_apo: np.ndarray,
    protein_atom_pos_holo: np.ndarray,
    protein_atom_valid: np.ndarray,
    protein_atom_res_index: np.ndarray,
    pocket_mask: np.ndarray,
    gate_mask: np.ndarray,
    ligand_seed_pos: np.ndarray,
    ligand_holo_pos: np.ndarray,
    p_grid: np.ndarray,
    max_pp_pairs: int = 2048,
    max_pl_pairs: int = 4096,
    max_ll_pairs: int = 256,
) -> Dict[str, np.ndarray]:
    """Build atom-pair distance glidepath targets inspired by cold-inbetweening.

    Pair indices are in a combined atom index space where protein atoms occupy
    ``[0, n_protein)`` and ligand atoms occupy ``[n_protein, n_protein+n_lig)``.
    Pair types: 0=protein-protein, 1=protein-ligand, 2=ligand-ligand.
    """
    pa0 = np.asarray(protein_atom_pos_apo, dtype=np.float32).reshape(-1, 3)
    pa1 = np.asarray(protein_atom_pos_holo, dtype=np.float32).reshape(-1, 3)
    pv = np.asarray(protein_atom_valid, dtype=np.uint8).reshape(-1).astype(bool)
    la0 = np.asarray(ligand_seed_pos, dtype=np.float32).reshape(-1, 3)
    la1 = np.asarray(ligand_holo_pos, dtype=np.float32).reshape(-1, 3)
    n_p = pa0.shape[0]
    n_l = la1.shape[0]
    if la0.shape[0] != n_l:
        la0 = la1.copy()

    pair_idx: List[np.ndarray] = []
    pair_type: List[np.ndarray] = []
    d0_list: List[np.ndarray] = []
    d1_list: List[np.ndarray] = []
    w_list: List[np.ndarray] = []

    # Protein-protein pairs are restricted to pocket/gate atoms and are selected
    # by start/end close contacts. This mimics the paper's use of local close atom
    # pairs rather than all O(N^2) distances.
    if n_p > 1:
        atom_focus = _residue_atom_mask_from_res_mask(np.asarray(protein_atom_res_index, dtype=np.int64), np.maximum(pocket_mask, gate_mask))
        atom_focus = np.logical_and(atom_focus, pv)
        ids = np.nonzero(atom_focus)[0]
        if ids.shape[0] >= 2:
            A0 = pa0[ids]
            A1 = pa1[ids]
            d0 = np.linalg.norm(A0[:, None, :] - A0[None, :, :], axis=-1)
            d1 = np.linalg.norm(A1[:, None, :] - A1[None, :, :], axis=-1)
            tri = np.triu(np.ones_like(d0, dtype=bool), k=1)
            close = np.logical_or(d0 < 8.0, d1 < 8.0)
            pp_local = _select_top_pairs(np.minimum(d0, d1), np.logical_and(tri, close), max_pp_pairs)
            if pp_local.shape[0] > 0:
                pp = ids[pp_local]
                pair_idx.append(pp.astype(np.int64))
                pair_type.append(np.zeros((pp.shape[0],), dtype=np.int64))
                dd0 = d0[pp_local[:, 0], pp_local[:, 1]].astype(np.float32)
                dd1 = d1[pp_local[:, 0], pp_local[:, 1]].astype(np.float32)
                d0_list.append(dd0)
                d1_list.append(dd1)
                w_list.append((1.0 / (1.0 + np.minimum(dd0, dd1))).astype(np.float32))

    # Protein-ligand pairs: use apo protein atoms but compare early seed/outside
    # ligand and holo endpoint ligand. End contacts/clashes receive high weight.
    if n_p > 0 and n_l > 0:
        atom_focus = _residue_atom_mask_from_res_mask(np.asarray(protein_atom_res_index, dtype=np.int64), np.maximum(pocket_mask, gate_mask))
        atom_focus = np.logical_and(atom_focus, pv)
        ids = np.nonzero(atom_focus)[0]
        if ids.shape[0] > 0:
            A0 = pa0[ids]
            A1 = pa1[ids]
            # start uses apo protein and seed ligand; end uses holo-aligned protein and holo ligand
            d0 = np.linalg.norm(A0[:, None, :] - la0[None, :, :], axis=-1)
            d1 = np.linalg.norm(A1[:, None, :] - la1[None, :, :], axis=-1)
            close = np.logical_or(d0 < 8.0, d1 < 6.0)
            pl_local = _select_top_pairs(np.minimum(d0, d1), close, max_pl_pairs)
            if pl_local.shape[0] > 0:
                pp = ids[pl_local[:, 0]]
                ll = pl_local[:, 1] + n_p
                pairs = np.stack([pp, ll], axis=1).astype(np.int64)
                pair_idx.append(pairs)
                pair_type.append(np.ones((pairs.shape[0],), dtype=np.int64))
                dd0 = d0[pl_local[:, 0], pl_local[:, 1]].astype(np.float32)
                dd1 = d1[pl_local[:, 0], pl_local[:, 1]].astype(np.float32)
                d0_list.append(dd0)
                d1_list.append(dd1)
                # ligand-protein contacts are the most important for recognition
                w_list.append((2.0 / (1.0 + np.minimum(dd0, dd1))).astype(np.float32))

    # Ligand-ligand distances preserve internal shape around rotatable bonds.
    if n_l >= 2:
        d0 = np.linalg.norm(la0[:, None, :] - la0[None, :, :], axis=-1)
        d1 = np.linalg.norm(la1[:, None, :] - la1[None, :, :], axis=-1)
        tri = np.triu(np.ones_like(d0, dtype=bool), k=1)
        ll_local = _select_top_pairs(np.minimum(d0, d1), tri, max_ll_pairs)
        if ll_local.shape[0] > 0:
            pairs = ll_local + n_p
            pair_idx.append(pairs.astype(np.int64))
            pair_type.append(np.full((pairs.shape[0],), 2, dtype=np.int64))
            dd0 = d0[ll_local[:, 0], ll_local[:, 1]].astype(np.float32)
            dd1 = d1[ll_local[:, 0], ll_local[:, 1]].astype(np.float32)
            d0_list.append(dd0)
            d1_list.append(dd1)
            w_list.append((0.5 / (1.0 + np.minimum(dd0, dd1))).astype(np.float32))

    if not pair_idx:
        return {
            "cold_pair_index": np.zeros((0, 2), dtype=np.int64),
            "cold_pair_type": np.zeros((0,), dtype=np.int64),
            "cold_pair_d_start": np.zeros((0,), dtype=np.float32),
            "cold_pair_d_end": np.zeros((0,), dtype=np.float32),
            "cold_pair_d_target_path": np.zeros((p_grid.shape[0], 0), dtype=np.float32),
            "cold_pair_weight": np.zeros((0,), dtype=np.float32),
        }
    pairs = np.concatenate(pair_idx, axis=0).astype(np.int64)
    types = np.concatenate(pair_type, axis=0).astype(np.int64)
    d0 = np.concatenate(d0_list, axis=0).astype(np.float32)
    d1 = np.concatenate(d1_list, axis=0).astype(np.float32)
    w = np.concatenate(w_list, axis=0).astype(np.float32)
    target = d0[None, :] + p_grid[:, None] * (d1 - d0)[None, :]
    return {
        "cold_pair_index": pairs,
        "cold_pair_type": types,
        "cold_pair_d_start": d0,
        "cold_pair_d_end": d1,
        "cold_pair_d_target_path": target.astype(np.float32),
        "cold_pair_weight": w.astype(np.float32),
    }


def _coldbridge_path_quality_from_pairs(pair_targets: np.ndarray, pair_weight: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute lightweight early/late diagnostics from distance glide targets."""
    dt = np.asarray(pair_targets, dtype=np.float32)
    w = np.asarray(pair_weight, dtype=np.float32).reshape(-1)
    if dt.ndim != 2 or dt.shape[1] == 0:
        z = np.zeros((dt.shape[0] if dt.ndim == 2 else 0,), dtype=np.float32)
        return {"J_early_path": z, "J_late_path": z, "vdw_excess_path": z, "torsion_energy_path": z}
    # In a precomputed sidecar we only know target distances; use target-distance
    # compactness as a path difficulty/diagnostic proxy. The actual training loss
    # compares predicted distances to cold_pair_d_target_path.
    close = np.clip(2.0 - dt, 0.0, None)
    vdw = ((close ** 2) * w[None, :]).sum(axis=1) / (w.sum() + 1e-8)
    smooth = np.zeros((dt.shape[0],), dtype=np.float32)
    if dt.shape[0] > 1:
        smooth[1:] = np.mean(np.abs(dt[1:] - dt[:-1]), axis=1).astype(np.float32)
    return {
        "J_early_path": smooth.astype(np.float32),
        "J_late_path": vdw.astype(np.float32),
        "vdw_excess_path": vdw.astype(np.float32),
        "torsion_energy_path": np.zeros((dt.shape[0],), dtype=np.float32),
    }


def _weighted_pair_mse_path(pred: np.ndarray, target: np.ndarray, weight: np.ndarray) -> np.ndarray:
    pred = np.asarray(pred, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    if pred.shape != target.shape or pred.ndim != 2:
        return np.zeros((pred.shape[0] if pred.ndim == 2 else 0,), dtype=np.float32)
    if pred.shape[1] == 0:
        return np.zeros((pred.shape[0],), dtype=np.float32)
    w = np.asarray(weight, dtype=np.float32).reshape(-1)
    if w.shape[0] != pred.shape[1] or float(w.sum()) <= 0.0:
        w = np.ones((pred.shape[1],), dtype=np.float32)
    return (((pred - target) ** 2) * w[None, :]).sum(axis=1).astype(np.float32) / (float(w.sum()) + 1e-8)


def enrich_bridge_sidecar_with_ligand_dof(
    bridge_sidecar: Dict[str, Any],
    lig_graph: Dict[str, Any],
    *,
    seed_pos: np.ndarray | None = None,
    torsion_v2_topology: TorsionTopology | None = None,
) -> Dict[str, Any]:
    """Add ColdBridge ligand DOF anchors and dense torsion path targets.

    v0.3 upgrades the v0.2 B0-B5 anchors with ideas from cold-inbetweening:
    endpoint-fixed internal-coordinate paths, unwrapped torsion directions, and
    dense p-grid targets.  These are sidecar supervision targets only; the model
    must not see them during inference.
    """
    out = dict(bridge_sidecar)
    centers = np.asarray(out.get("ligand_center_B0_to_B5", np.zeros((6, 3), dtype=np.float32)), dtype=np.float32).reshape(6, 3)
    holo = np.asarray(out.get("ligand_holo_pos_apo", lig_graph.get("lig_atom_pos_crystal", np.zeros((0, 3), dtype=np.float32))), dtype=np.float32).reshape(-1, 3)
    p_grid = np.asarray(out.get("coldbridge_p_grid", _coldbridge_p_grid(11)), dtype=np.float32).reshape(-1)
    if holo.size == 0:
        out.update({
            "ligand_atom_pos_B0_to_B5": np.zeros((6, 0, 3), dtype=np.float32),
            "ligand_atom_pos_path": np.zeros((p_grid.shape[0], 0, 3), dtype=np.float32),
            "ligand_torsion_B0_to_B5": np.zeros((6, 0), dtype=np.float32),
            "ligand_torsion_path": np.zeros((p_grid.shape[0], 0), dtype=np.float32),
            "ligand_torsion_valid": np.zeros((0,), dtype=np.uint8),
        })
        return out
    n = holo.shape[0]
    holo_center = holo.mean(axis=0).astype(np.float32)
    holo_centered = (holo - holo_center).astype(np.float32)
    if seed_pos is not None:
        seed = np.asarray(seed_pos, dtype=np.float32).reshape(-1, 3)
        if seed.shape[0] != n:
            seed = holo.copy()
    else:
        seed = holo.copy()
    seed_centered = (seed - seed.mean(axis=0)).astype(np.float32)

    # B0-B5 anchors keep the semantic entrance->pocket->holo center schedule.
    # Dense p-grid is used for ColdBridge distance/energy losses.
    alpha_B = np.asarray([0.0, 0.15, 0.35, 0.65, 0.90, 1.0], dtype=np.float32)
    p_grid_B = np.linspace(0.0, 1.0, 6, dtype=np.float32)
    centers_dense = _interp_schedule(p_grid, centers)
    alpha_dense = _interp_schedule(p_grid, alpha_B)
    atom_path_dense_linear = np.zeros((p_grid.shape[0], n, 3), dtype=np.float32)
    for pi, a in enumerate(alpha_dense):
        internal = (1.0 - float(a)) * seed_centered + float(a) * holo_centered
        atom_path_dense_linear[pi] = internal + centers_dense[pi].reshape(1, 3)

    quads = np.asarray(lig_graph.get("torsion_dihedral_quads", np.zeros((0, 4), dtype=np.int64)), dtype=np.int64).reshape(-1, 4)
    seed_torsion, seed_valid = _torsions_from_quads(seed, quads)
    holo_torsion, holo_valid = _torsions_from_quads(holo, quads)
    topology_valid = (
        np.asarray(torsion_v2_topology.action_valid_mask, dtype=np.uint8)
        if torsion_v2_topology is not None
        else np.ones((quads.shape[0],), dtype=np.uint8)
    )
    if topology_valid.shape[0] != quads.shape[0]:
        raise ValueError("TORSION_VALIDITY_ACTION_COUNT_MISMATCH")
    torsion_valid = np.minimum.reduce(
        [topology_valid, seed_valid, holo_valid]
    ).astype(np.uint8)
    torsion_holo_unwrapped, torsion_delta_unwrapped, torsion_direction, torsion_flip_class = _unwrap_angle_pair_deg(
        seed_torsion, holo_torsion, torsion_valid, flip_threshold_deg=30.0
    )
    torsion_bonds = np.asarray(lig_graph.get("rotatable_bonds", np.zeros((0, 2), dtype=np.int64)), dtype=np.int64).reshape(-1, 2)
    torsion_groups = lig_graph.get("torsion_groups", [])
    cold_pairs: Dict[str, np.ndarray] = {}
    cold_quality: Dict[str, np.ndarray] = {}
    cold_harmonic_diag: Dict[str, np.ndarray] = {}
    if "cold_protein_atom_pos_apo" in out and "cold_protein_atom_pos_holo_aligned" in out:
        cold_pairs = _build_coldbridge_distance_pairs(
            protein_atom_pos_apo=np.asarray(out.get("cold_protein_atom_pos_apo"), dtype=np.float32),
            protein_atom_pos_holo=np.asarray(out.get("cold_protein_atom_pos_holo_aligned"), dtype=np.float32),
            protein_atom_valid=np.asarray(out.get("cold_protein_atom_valid", np.zeros((0,), dtype=np.uint8)), dtype=np.uint8),
            protein_atom_res_index=np.asarray(out.get("cold_protein_atom_res_index", np.zeros((0,), dtype=np.int64)), dtype=np.int64),
            pocket_mask=np.asarray(out.get("cold_pocket_mask", np.zeros((0,), dtype=np.uint8)), dtype=np.uint8),
            gate_mask=np.asarray(out.get("cold_gate_mask", np.zeros((0,), dtype=np.uint8)), dtype=np.uint8),
            ligand_seed_pos=atom_path_dense_linear[0],
            ligand_holo_pos=holo,
            p_grid=p_grid,
        )
        cold_quality = _coldbridge_path_quality_from_pairs(
            cold_pairs.get("cold_pair_d_target_path", np.zeros((p_grid.shape[0], 0), dtype=np.float32)),
            cold_pairs.get("cold_pair_weight", np.zeros((0,), dtype=np.float32)),
        )

    opt = _optimize_ligand_torsion_harmonics(
        seed_coords=seed,
        centers_path=centers_dense,
        torsion_groups=torsion_groups,
        torsion_bonds=torsion_bonds,
        seed_torsion_deg=seed_torsion,
        delta_unwrapped_deg=torsion_delta_unwrapped,
        torsion_valid=torsion_valid,
        protein_atom_pos_apo=np.asarray(out.get("cold_protein_atom_pos_apo", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32),
        protein_atom_pos_holo=np.asarray(out.get("cold_protein_atom_pos_holo_aligned", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32),
        protein_atom_valid=np.asarray(out.get("cold_protein_atom_valid", np.zeros((0,), dtype=np.uint8)), dtype=np.uint8),
        p_grid=p_grid,
        cold_pairs=cold_pairs,
        order=3,
        torsion_v2_topology=torsion_v2_topology,
    )
    harmonic_meta = dict(opt.get("meta", {}))
    torsion_harmonic_coeff = np.asarray(opt.get("coeff", np.zeros((quads.shape[0], 3), dtype=np.float32)), dtype=np.float32).reshape(quads.shape[0], 3)
    atom_path_dense = np.asarray(opt.get("ligand_path", atom_path_dense_linear), dtype=np.float32).reshape(p_grid.shape[0], n, 3)
    torsion_path_unwrapped = np.asarray(
        opt.get("torsion_path_unwrapped", seed_torsion[None, :] + p_grid[:, None] * torsion_delta_unwrapped[None, :]),
        dtype=np.float32,
    ).reshape(p_grid.shape[0], quads.shape[0])
    torsion_path = _wrap_deg(torsion_path_unwrapped).astype(np.float32)
    atom_path_B, torsion_B_unwrapped = _ligand_coords_from_torsion_harmonic_path(
        seed_coords=seed,
        centers_path=centers,
        torsion_groups=torsion_groups,
        torsion_bonds=torsion_bonds,
        seed_torsion_deg=seed_torsion,
        delta_unwrapped_deg=torsion_delta_unwrapped,
        p_grid=p_grid_B,
        coeff=torsion_harmonic_coeff,
        torsion_v2_topology=torsion_v2_topology,
    )
    torsion_B_from_unwrapped = _wrap_deg(torsion_B_unwrapped).astype(np.float32)

    torsion_B_geom = np.zeros((6, quads.shape[0]), dtype=np.float32)
    torsion_dense_geom = np.zeros((p_grid.shape[0], quads.shape[0]), dtype=np.float32)
    path_geometry_valid = np.ones((quads.shape[0],), dtype=np.uint8)
    for b in range(6):
        torsion_B_geom[b], v = _torsions_from_quads(atom_path_B[b], quads)
        path_geometry_valid = np.minimum(path_geometry_valid, v)
    for pi in range(p_grid.shape[0]):
        torsion_dense_geom[pi], v = _torsions_from_quads(atom_path_dense[pi], quads)
        path_geometry_valid = np.minimum(path_geometry_valid, v)
    torsion_valid = np.minimum(torsion_valid, path_geometry_valid).astype(np.uint8)

    cold_harmonic_diag = {
        "coldbridge_harmonic_enabled": np.asarray([1 if bool(harmonic_meta.get("enabled", False)) else 0], dtype=np.uint8),
        "coldbridge_harmonic_objective_before": np.asarray([float(harmonic_meta.get("objective_before", 0.0))], dtype=np.float32),
        "coldbridge_harmonic_objective_after": np.asarray([float(harmonic_meta.get("objective_after", 0.0))], dtype=np.float32),
        "coldbridge_harmonic_objective_improvement": np.asarray([float(harmonic_meta.get("improvement", 0.0))], dtype=np.float32),
        "coldbridge_harmonic_n_active_torsions": np.asarray([int(harmonic_meta.get("n_active_torsions", 0))], dtype=np.int64),
        "coldbridge_harmonic_n_pairs_used": np.asarray([int(harmonic_meta.get("n_pairs_used", 0))], dtype=np.int64),
        "coldbridge_harmonic_n_evals": np.asarray([int(harmonic_meta.get("n_evals", 0))], dtype=np.int64),
        "coldbridge_harmonic_max_abs_coeff_deg": np.asarray([float(harmonic_meta.get("max_abs_coeff_deg", 0.0))], dtype=np.float32),
    }
    if cold_pairs:
        pair_index = cold_pairs.get("cold_pair_index", np.zeros((0, 2), dtype=np.int64))
        pair_target = cold_pairs.get("cold_pair_d_target_path", np.zeros((p_grid.shape[0], 0), dtype=np.float32))
        pair_weight = cold_pairs.get("cold_pair_weight", np.zeros((0,), dtype=np.float32))
        protein_path = _protein_atom_linear_path(
            np.asarray(out.get("cold_protein_atom_pos_apo", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32),
            np.asarray(out.get("cold_protein_atom_pos_holo_aligned", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32),
            np.asarray(out.get("cold_protein_atom_valid", np.zeros((0,), dtype=np.uint8)), dtype=np.uint8),
            p_grid,
        )
        pred_linear = _pair_distance_path_from_local_pairs(protein_path, atom_path_dense_linear, pair_index)
        pred_harmonic = _pair_distance_path_from_local_pairs(protein_path, atom_path_dense, pair_index)
        mse_linear = _weighted_pair_mse_path(pred_linear, pair_target, pair_weight)
        mse_harmonic = _weighted_pair_mse_path(pred_harmonic, pair_target, pair_weight)
        cold_harmonic_diag.update({
            "coldbridge_pair_mse_linear_path": mse_linear.astype(np.float32),
            "coldbridge_pair_mse_harmonic_path": mse_harmonic.astype(np.float32),
            "coldbridge_pair_mse_improvement_path": (mse_linear - mse_harmonic).astype(np.float32),
        })
    if torsion_path_unwrapped.size and bool(torsion_valid.astype(bool).any()):
        linear_unwrapped = seed_torsion[None, :] + p_grid[:, None] * torsion_delta_unwrapped[None, :]
        active = torsion_valid.astype(bool)
        cold_quality["torsion_energy_path"] = np.mean(np.square((torsion_path_unwrapped[:, active] - linear_unwrapped[:, active]) / 180.0), axis=1).astype(np.float32)

    def _safe_rmsd(a: np.ndarray, b: np.ndarray) -> float:
        aa = np.asarray(a, dtype=np.float32).reshape(-1, 3)
        bb = np.asarray(b, dtype=np.float32).reshape(-1, 3)
        if aa.shape != bb.shape or aa.size == 0:
            return float("inf")
        return float(np.sqrt(np.mean(np.sum((aa - bb) ** 2, axis=-1))))

    ligand_path_endpoint_rmsd = _safe_rmsd(atom_path_dense[-1], holo)
    ligand_B5_endpoint_rmsd = _safe_rmsd(atom_path_B[-1], holo)
    ligand_linear_endpoint_rmsd = _safe_rmsd(atom_path_dense_linear[-1], holo)
    # Trust score is for loss weighting only.  Hard atom-path supervision stays
    # disabled by default because RDKit/reachable internal geometry may not match
    # crystal ligand atom coordinates even at p=1.
    if math.isfinite(ligand_path_endpoint_rmsd):
        ligand_path_trust_score = float(np.exp(-((ligand_path_endpoint_rmsd / 2.0) ** 2)))
    else:
        ligand_path_trust_score = 0.0
    ligand_atom_path_hard_label_ok = 1 if ligand_path_endpoint_rmsd <= 1.0 else 0

    out.update({
        "schema": "coflow_bridge_sidecar_v0.3_coldbridge" if str(out.get("schema", "")).startswith("coflow_bridge") else out.get("schema", "coflow_bridge_sidecar_v0.3_coldbridge"),
        "coldbridge_p_grid": p_grid.astype(np.float32),
        "coldbridge_harmonic_order": np.asarray([3], dtype=np.int64),
        "coldbridge_harmonic_basis": _harmonic_basis(p_grid, 3).astype(np.float32),
        "ligand_atom_pos_B0_to_B5": atom_path_B.astype(np.float32),
        "ligand_atom_pos_path": atom_path_dense.astype(np.float32),
        "ligand_R_B0_to_B5": np.tile(np.eye(3, dtype=np.float32)[None, :, :], (6, 1, 1)),
        "ligand_R_path": np.tile(np.eye(3, dtype=np.float32)[None, :, :], (p_grid.shape[0], 1, 1)),
        "ligand_torsion_B0_to_B5": torsion_B_from_unwrapped.astype(np.float32),
        "ligand_torsion_path": torsion_path.astype(np.float32),
        "ligand_torsion_path_unwrapped_deg": torsion_path_unwrapped.astype(np.float32),
        "ligand_torsion_B0_to_B5_geom_audit": torsion_B_geom.astype(np.float32),
        "ligand_torsion_path_geom_audit": torsion_dense_geom.astype(np.float32),
        "ligand_torsion_seed_deg": seed_torsion.astype(np.float32),
        "ligand_torsion_holo_deg": holo_torsion.astype(np.float32),
        "ligand_torsion_holo_unwrapped_deg": torsion_holo_unwrapped.astype(np.float32),
        "ligand_torsion_delta_deg": _wrap_deg(holo_torsion - seed_torsion).astype(np.float32),
        "ligand_torsion_delta_unwrapped_deg": torsion_delta_unwrapped.astype(np.float32),
        "ligand_torsion_direction": torsion_direction.astype(np.int8),
        "ligand_torsion_flip_class": torsion_flip_class.astype(np.int8),
        "ligand_torsion_harmonic_coeff": torsion_harmonic_coeff.astype(np.float32),
        "ligand_torsion_valid": torsion_valid.astype(np.uint8),
        "ligand_torsion_topology_valid": topology_valid.astype(np.uint8),
        "ligand_torsion_seed_geometry_valid": seed_valid.astype(np.uint8),
        "ligand_torsion_holo_geometry_valid": holo_valid.astype(np.uint8),
        "ligand_torsion_path_geometry_valid": path_geometry_valid.astype(np.uint8),
        "ligand_torsion_valid_semantics": (
            "TOPOLOGY_AND_SEED_AND_HOLO_AND_ALL_PATH_GEOMETRY"
        ),
        "ligand_internal_repair_alpha_B0_to_B5": alpha_B.astype(np.float32),
        "ligand_internal_repair_alpha_path": alpha_dense.astype(np.float32),
        "ligand_path_endpoint_rmsd": np.asarray([ligand_path_endpoint_rmsd], dtype=np.float32),
        "ligand_B5_endpoint_rmsd": np.asarray([ligand_B5_endpoint_rmsd], dtype=np.float32),
        "ligand_linear_endpoint_rmsd": np.asarray([ligand_linear_endpoint_rmsd], dtype=np.float32),
        "ligand_path_trust_score": np.asarray([ligand_path_trust_score], dtype=np.float32),
        "ligand_atom_path_hard_label_ok": np.asarray([ligand_atom_path_hard_label_ok], dtype=np.uint8),
        "ligand_atom_path_usage": "soft_template_only_endpoint_holo_is_hard_target",
        **cold_pairs,
        **cold_quality,
        **cold_harmonic_diag,
    })
    return out


def _pocket_keys_from_pdb(pdb_path: Path | None) -> set[Tuple[str, int, str]]:
    if pdb_path is None or not pdb_path.exists():
        return set()
    return set(read_residue_atom_table(pdb_path).keys())


def _min_res_lig_dist(res: Dict[str, Any], lig_xyz: np.ndarray) -> float:
    atoms = res.get("atoms", {})
    if not atoms or lig_xyz.size == 0:
        return float("inf")
    xyz = np.stack(list(atoms.values()), axis=0).astype(np.float32)
    # Chunk-free small matrix; acceptable for sidecar build.
    d2 = np.sum((xyz[:, None, :] - lig_xyz[None, :, :]) ** 2, axis=-1)
    return float(np.sqrt(np.min(d2)))


def _classify_case(pocket_rmsd: float, gate_count: int, max_res_disp: float, n_common: int) -> Tuple[int, str]:
    if n_common < 20:
        return 7, "unsupported"
    if pocket_rmsd < 1.0 and gate_count <= 1:
        return 0, "rigid_like"
    if gate_count > 0 and pocket_rmsd >= 2.5:
        return 3, "gate_loop_or_cryptic"
    if pocket_rmsd >= 2.0:
        return 2, "local_pocket_breathing"
    if max_res_disp >= 4.0:
        return 6, "domain_or_hinge_candidate"
    return 1, "side_chain_induced_fit"


def build_apo_holo_sidecars(
    *,
    files: Apo2MolFiles,
    apo_graph_res_ids: Iterable[str],
    ligand_mol_holo: "Chem.Mol",
    stable_disp_cutoff: float = 2.0,
    pocket_radius: float = 10.0,
    gate_clash_cutoff: float = 2.4,
    protein_atom_scope: str = "all",
    provisional_mapping: tuple | None = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], "Chem.Mol"]:
    """Build CoFlowDock sidecars and return transformed ligand mol.

    Returns ``(alignment_sidecar, bridge_sidecar, qc, ligand_mol_in_apo_frame)``.
    """
    if protein_atom_scope not in {"all", "heavy"}:
        raise ValueError(f"unsupported protein_atom_scope={protein_atom_scope!r}")
    apo = read_residue_atom_table(files.apo_prot)
    holo = read_residue_atom_table(files.holo_prot)
    graph_keys = _residue_order_from_graph_like_ids(apo_graph_res_ids)

    if provisional_mapping is None:
        apo_to_holo, mapping_meta = _build_apo_holo_residue_mapping(apo, holo, graph_keys)
    else:
        from .assembly_mapping import validate_provisional_mapping
        apo_to_holo,mapping_meta=validate_provisional_mapping(
            apo,holo,graph_keys,*provisional_mapping)
    from .assembly_mapping import require_resolved_mapping
    require_resolved_mapping(mapping_meta)
    holo_by_graph: Dict[Tuple[str, int, str], Dict[str, Any]] = {ak: holo[hk] for ak, hk in apo_to_holo.items() if hk in holo}
    common = [k for k in graph_keys if k in apo and k in holo_by_graph and apo[k].get("has_ca") and holo_by_graph[k].get("has_ca")]

    apo_pocket_keys = _pocket_keys_from_pdb(files.apo_pocket10)
    holo_pocket_keys = _pocket_keys_from_pdb(files.holo_pocket10)
    pocket_keys = _mapped_pocket_keys_to_apo(apo_pocket_keys, holo_pocket_keys, apo_to_holo)
    if len(pocket_keys) == 0 and ligand_mol_holo.GetNumConformers() > 0:
        # Fallback: pocket residues by mapped holo residue CA distance to ligand before alignment.
        lig0 = _ligand_coords(ligand_mol_holo)
        for k in common:
            if np.linalg.norm(holo_by_graph[k]["ca"] - lig0.mean(axis=0)) <= float(pocket_radius):
                pocket_keys.add(k)

    A_all = np.stack([apo[k]["ca"] for k in common], axis=0) if common else np.zeros((0, 3), dtype=np.float32)
    H_all = np.stack([holo_by_graph[k]["ca"] for k in common], axis=0) if common else np.zeros((0, 3), dtype=np.float32)
    R0, t0, rmsd0 = _kabsch_mobile_to_target(H_all, A_all)
    disp0: Dict[Tuple[str, int, str], float] = {}
    if common:
        H0 = apply_transform(H_all, R0, t0)
        for k, d in zip(common, np.linalg.norm(H0 - A_all, axis=1).tolist()):
            disp0[k] = float(d)

    stable_core_selection_mode = "THRESHOLD_NONPOCKET"
    stable = [k for k in common if k not in pocket_keys and disp0.get(k, 999.0) <= float(stable_disp_cutoff)]
    if len(stable) < max(20, min(50, len(common) // 8)):
        stable = [k for k in common if k not in pocket_keys]
        stable_core_selection_mode = "ALL_NONPOCKET_FALLBACK"
    if len(stable) < 3:
        stable = common
        stable_core_selection_mode = "ALL_COMMON_FALLBACK"
    stable_core_valid = int(
        stable_core_selection_mode == "THRESHOLD_NONPOCKET" and len(stable) >= 3
    )

    A_st = np.stack([apo[k]["ca"] for k in stable], axis=0) if stable else A_all
    H_st = np.stack([holo_by_graph[k]["ca"] for k in stable], axis=0) if stable else H_all
    R, t, stable_rmsd = _kabsch_mobile_to_target(H_st, A_st)

    holo_aligned_by_graph: Dict[Tuple[str, int, str], Dict[str, Any]] = {}
    symmetric_rename_count = 0
    for key, residue in holo_by_graph.items():
        aligned = dict(residue)
        aligned["atoms"] = {
            name: apply_transform(pos.reshape(1, 3), R, t)[0]
            for name, pos in residue.get("atoms", {}).items()
        }
        aligned["ca"] = apply_transform(
            residue["ca"].reshape(1, 3), R, t
        )[0]
        aligned["centroid"] = apply_transform(
            residue["centroid"].reshape(1, 3), R, t
        )[0]
        if key in apo:
            aligned, renamed = _resolve_symmetric_holo_atom_names(
                apo[key], aligned
            )
            symmetric_rename_count += int(renamed)
        holo_aligned_by_graph[key] = aligned

    lig_apo_mol = transform_rdkit_mol(ligand_mol_holo, R, t)
    lig_xyz_apo = _ligand_coords(lig_apo_mol)
    lig_center = lig_xyz_apo.mean(axis=0).astype(np.float32) if lig_xyz_apo.size else np.zeros((3,), dtype=np.float32)

    n_res = len(graph_keys)
    holo_res_pos = np.zeros((n_res, 3), dtype=np.float32)
    holo_res_valid = np.zeros((n_res,), dtype=np.uint8)
    res_delta = np.zeros((n_res, 3), dtype=np.float32)
    res_disp = np.zeros((n_res,), dtype=np.float32)
    stable_mask = np.zeros((n_res,), dtype=np.uint8)
    pocket_mask = np.zeros((n_res,), dtype=np.uint8)
    gate_mask = np.zeros((n_res,), dtype=np.uint8)
    moving_mask = np.zeros((n_res,), dtype=np.uint8)
    apo_res_pos = np.zeros((n_res, 3), dtype=np.float32)
    chi1_apo = np.zeros((n_res,), dtype=np.float32)
    chi1_holo = np.zeros((n_res,), dtype=np.float32)
    chi1_delta = np.zeros((n_res,), dtype=np.float32)
    chi1_valid = np.zeros((n_res,), dtype=np.uint8)
    chi_apo = np.zeros((n_res, 4), dtype=np.float32)
    chi_holo = np.zeros((n_res, 4), dtype=np.float32)
    chi_delta = np.zeros((n_res, 4), dtype=np.float32)
    chi_valid = np.zeros((n_res, 4), dtype=np.uint8)
    apo_res_frame_R = np.tile(np.eye(3, dtype=np.float32)[None, :, :], (n_res, 1, 1))
    holo_res_frame_R = np.tile(np.eye(3, dtype=np.float32)[None, :, :], (n_res, 1, 1))
    res_frame_rotvec_delta = np.zeros((n_res, 3), dtype=np.float32)
    res_frame_rot_angle_deg = np.zeros((n_res,), dtype=np.float32)
    res_frame_valid = np.zeros((n_res,), dtype=np.uint8)
    clash_gate_mask = np.zeros((n_res,), dtype=np.uint8)
    chi_gate_mask = np.zeros((n_res,), dtype=np.uint8)
    moving_gate_mask = np.zeros((n_res,), dtype=np.uint8)
    entrance_gate_mask = np.zeros((n_res,), dtype=np.uint8)
    apo_ligand_min_dist = np.full((n_res,), 1e6, dtype=np.float32)
    holo_ligand_min_dist = np.full((n_res,), 1e6, dtype=np.float32)
    common_mask = np.zeros((n_res,), dtype=np.uint8)

    atom_keys: List[str] = []
    atom_res_index: List[int] = []
    atom_is_backbone: List[int] = []
    atom_is_sidechain: List[int] = []
    atom_feat_rows: List[np.ndarray] = []
    atom_is_donor: List[int] = []
    atom_is_acceptor: List[int] = []
    atom_charge: List[float] = []
    atom_vdw_r: List[float] = []
    atom_vdw_eps: List[float] = []
    apo_atom_pos_list: List[np.ndarray] = []
    holo_atom_pos_list: List[np.ndarray] = []
    holo_atom_valid_list: List[int] = []

    pocket_disp_values: List[float] = []
    max_disp = 0.0
    gate_count = 0
    for i, k in enumerate(graph_keys):
        if k in stable:
            stable_mask[i] = 1
        if k in pocket_keys:
            pocket_mask[i] = 1
        if k in apo:
            apo_res_pos[i] = apo[k]["ca"].astype(np.float32)
            apo_ligand_min_dist[i] = float(_min_res_lig_dist(apo[k], lig_xyz_apo))
            # Store apo atom table and aligned holo atom targets for full-atom endpoint audit/losses.
            for atom_name in sorted(apo[k].get("atoms", {}).keys()):
                elem = str(
                    apo[k].get("elements", {}).get(
                        atom_name, _atom_element_from_pdb_line("", atom_name)
                    )
                ).upper()
                if protein_atom_scope == "heavy" and elem == "H":
                    continue
                atom_keys.append(f"{k[0]}:{k[1]}:{k[2]}:{atom_name}")
                atom_res_index.append(int(i))
                bb = bool(is_backbone_atom(atom_name))
                sc = not bb
                atom_is_backbone.append(1 if bb else 0)
                atom_is_sidechain.append(1 if sc else 0)
                feat, donor, acceptor, charge, vdw_r, vdw_eps = protein_atom_feature(
                    str(apo[k].get("resname", "UNK")),
                    str(atom_name),
                    elem,
                    bb,
                    sc,
                )
                atom_feat_rows.append(feat)
                atom_is_donor.append(int(donor))
                atom_is_acceptor.append(int(acceptor))
                atom_charge.append(float(charge))
                atom_vdw_r.append(float(vdw_r))
                atom_vdw_eps.append(float(vdw_eps))
                apos_atom = apo[k]["atoms"][atom_name].astype(np.float32)
                apo_atom_pos_list.append(apos_atom)
                if k in holo_aligned_by_graph and atom_name in holo_aligned_by_graph[k].get("atoms", {}):
                    h_atom = holo_aligned_by_graph[k]["atoms"][atom_name]
                    holo_atom_pos_list.append(h_atom.astype(np.float32))
                    holo_atom_valid_list.append(1)
                else:
                    holo_atom_pos_list.append(np.zeros((3,), dtype=np.float32))
                    holo_atom_valid_list.append(0)
        if k in apo and k in holo_by_graph:
            common_mask[i] = 1
            hpos = holo_aligned_by_graph[k]["ca"]
            apos = apo[k]["ca"].astype(np.float32)
            holo_res_pos[i] = hpos
            holo_res_valid[i] = 1
            delta = hpos - apos
            res_delta[i] = delta
            d = float(np.linalg.norm(delta))
            res_disp[i] = d
            max_disp = max(max_disp, d)
            if k in pocket_keys:
                pocket_disp_values.append(d)
            if d >= 1.2:
                moving_mask[i] = 1
                if k in pocket_keys:
                    moving_gate_mask[i] = 1
            # Transform holo atoms on the fly for chi/frame/full-atom calculations.
            ha = holo_aligned_by_graph[k]
            holo_ligand_min_dist[i] = float(_min_res_lig_dist(ha, lig_xyz_apo))

            ca, va = _chi1_deg(apo[k])
            ch, vh = _chi1_deg(ha)
            if va and vh:
                chi1_apo[i] = ca
                chi1_holo[i] = ch
                chi1_delta[i] = float(_wrap_deg(ch - ca))
                chi1_valid[i] = 1
            ca_all, va_all = _chi_all_deg(apo[k])
            ch_all, vh_all = _chi_all_deg(ha)
            both_valid = np.minimum(va_all, vh_all).astype(np.uint8)
            chi_apo[i] = ca_all
            chi_holo[i] = ch_all
            chi_delta[i] = _wrap_deg(ch_all - ca_all).astype(np.float32)
            chi_valid[i] = both_valid
            if bool((both_valid.astype(bool) & (np.abs(chi_delta[i]) >= 35.0)).any()) and k in pocket_keys:
                chi_gate_mask[i] = 1

            R_apo, ok_apo_frame = _residue_backbone_frame(apo[k])
            R_holo, ok_holo_frame = _residue_backbone_frame(ha)
            if ok_apo_frame and ok_holo_frame:
                apo_res_frame_R[i] = R_apo
                holo_res_frame_R[i] = R_holo
                R_delta = (R_holo @ R_apo.T).astype(np.float32)
                rv = _rotmat_to_rotvec(R_delta)
                res_frame_rotvec_delta[i] = rv
                res_frame_rot_angle_deg[i] = float(np.linalg.norm(rv) * 180.0 / math.pi)
                res_frame_valid[i] = 1

            # Gate/blocking: apo residue clashes with aligned holo ligand or is a pocket mover/rotamer mover.
            if k in pocket_keys and apo_ligand_min_dist[i] <= float(gate_clash_cutoff):
                clash_gate_mask[i] = 1
                gate_mask[i] = 1
            if moving_gate_mask[i] or chi_gate_mask[i]:
                gate_mask[i] = 1
            if gate_mask[i]:
                gate_count += 1

    # Add bulky/polar pocket movers to gate mask even if min-distance is conservative.
    for i, k in enumerate(graph_keys):
        if pocket_mask[i] and moving_mask[i] and chi1_valid[i] and abs(float(chi1_delta[i])) >= 35.0:
            gate_mask[i] = 1
    gate_count = int(gate_mask.sum())

    pocket_rmsd = float(np.sqrt(np.mean(np.square(pocket_disp_values)))) if pocket_disp_values else float("nan")
    case_id, case_name = _classify_case(pocket_rmsd if math.isfinite(pocket_rmsd) else 999.0, gate_count, max_disp, len(common))

    protein_center = A_all.mean(axis=0).astype(np.float32) if A_all.size else np.zeros((3,), dtype=np.float32)
    pocket_center = np.stack([apo[k]["ca"] for k in graph_keys if k in apo and k in pocket_keys], axis=0).mean(axis=0).astype(np.float32) if any(k in pocket_keys for k in graph_keys) else lig_center
    entry_dir = pocket_center - protein_center
    entry_norm = float(np.linalg.norm(entry_dir))
    if entry_norm < 1e-6:
        entry_dir = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        entry_dir = (entry_dir / entry_norm).astype(np.float32)
    entrance_center = (pocket_center + 6.0 * entry_dir).astype(np.float32)

    # Entrance gates are pocket residues facing the entry side. This is an
    # explicit gate subtype, separate from clash/chi/moving gates.
    for i, k in enumerate(graph_keys):
        if pocket_mask[i] and k in apo:
            proj = float(np.dot(apo[k]["ca"].astype(np.float32) - pocket_center, entry_dir))
            if proj > 0.0:
                entrance_gate_mask[i] = 1
    gate_mask = np.maximum.reduce([gate_mask, clash_gate_mask, chi_gate_mask, moving_gate_mask, entrance_gate_mask]).astype(np.uint8)
    gate_count = int(gate_mask.sum())

    loop_gate_mask = _expand_mask_by_sequence(graph_keys, gate_mask, radius=2)
    loop_segments = _segments_from_mask(graph_keys, loop_gate_mask, min_len=3)
    block_candidate_mask = _expand_mask_by_sequence(graph_keys, np.logical_and(moving_mask.astype(bool), pocket_mask.astype(bool)).astype(np.uint8), radius=3)
    block_segments = _segments_from_mask(graph_keys, block_candidate_mask, min_len=4)
    hinge_candidate_mask = np.logical_and(moving_mask.astype(bool), np.logical_not(pocket_mask.astype(bool))).astype(np.uint8)

    # Flattened full-atom apo->holo target aligned in apo frame. This is used only
    # for endpoint audit/losses and is not a model-forward conditioning signal.
    if apo_atom_pos_list:
        protein_atom_pos_apo = np.stack(apo_atom_pos_list, axis=0).astype(np.float32)
        protein_atom_pos_holo_aligned = np.stack(holo_atom_pos_list, axis=0).astype(np.float32)
        protein_atom_holo_valid = np.asarray(holo_atom_valid_list, dtype=np.uint8)
        protein_atom_res_index = np.asarray(atom_res_index, dtype=np.int64)
        protein_atom_is_backbone = np.asarray(atom_is_backbone, dtype=np.uint8)
        protein_atom_is_sidechain = np.asarray(atom_is_sidechain, dtype=np.uint8)
        protein_atom_feat = np.stack(atom_feat_rows, axis=0).astype(np.float32)
        protein_atom_is_donor = np.asarray(atom_is_donor, dtype=np.uint8)
        protein_atom_is_acceptor = np.asarray(atom_is_acceptor, dtype=np.uint8)
        protein_atom_charge = np.asarray(atom_charge, dtype=np.float32)
        protein_atom_vdw_r = np.asarray(atom_vdw_r, dtype=np.float32)
        protein_atom_vdw_eps = np.asarray(atom_vdw_eps, dtype=np.float32)
    else:
        protein_atom_pos_apo = np.zeros((0, 3), dtype=np.float32)
        protein_atom_pos_holo_aligned = np.zeros((0, 3), dtype=np.float32)
        protein_atom_holo_valid = np.zeros((0,), dtype=np.uint8)
        protein_atom_res_index = np.zeros((0,), dtype=np.int64)
        protein_atom_is_backbone = np.zeros((0,), dtype=np.uint8)
        protein_atom_is_sidechain = np.zeros((0,), dtype=np.uint8)
        protein_atom_feat = np.zeros((0, 17), dtype=np.float32)
        protein_atom_is_donor = np.zeros((0,), dtype=np.uint8)
        protein_atom_is_acceptor = np.zeros((0,), dtype=np.uint8)
        protein_atom_charge = np.zeros((0,), dtype=np.float32)
        protein_atom_vdw_r = np.zeros((0,), dtype=np.float32)
        protein_atom_vdw_eps = np.zeros((0,), dtype=np.float32)

    q_B0_to_B5 = np.asarray([
        [0.00, 0.00, 0.00, 0.00],
        [0.20, 0.20, 0.00, 0.00],
        [0.55, 0.65, 0.10, 0.20],
        [0.85, 1.00, 0.40, 0.55],
        [1.00, 1.00, 0.80, 0.85],
        [1.00, 1.00, 1.00, 1.00],
    ], dtype=np.float32)
    q_open = q_B0_to_B5[:, 0]
    protein_res_pos_B0_to_B5 = (apo_res_pos[None, :, :] + q_open[:, None, None] * res_delta[None, :, :]).astype(np.float32)
    res_frame_delta_B0_to_B5 = (q_open[:, None, None] * res_delta[None, :, :]).astype(np.float32)

    chi_holo_unwrapped, chi_delta_unwrapped, chi_direction, chi_flip_class = _unwrap_angle_pair_deg(
        chi_apo, chi_holo, chi_valid, flip_threshold_deg=30.0
    )
    chi_B0_to_B5_unwrapped = chi_apo[None, :, :] + q_open[:, None, None] * chi_delta_unwrapped[None, :, :]
    chi_B0_to_B5 = _wrap_deg(chi_B0_to_B5_unwrapped).astype(np.float32)
    chi1_B0_to_B5 = chi_B0_to_B5[:, :, 0].astype(np.float32)

    coldbridge_p_grid = _coldbridge_p_grid(11)
    q_path = _interp_schedule(coldbridge_p_grid, q_B0_to_B5)
    q_open_path = q_path[:, 0]
    protein_res_pos_path = (apo_res_pos[None, :, :] + q_open_path[:, None, None] * res_delta[None, :, :]).astype(np.float32)
    res_frame_delta_path = (q_open_path[:, None, None] * res_delta[None, :, :]).astype(np.float32)
    chi_path_unwrapped = chi_apo[None, :, :] + q_open_path[:, None, None] * chi_delta_unwrapped[None, :, :]
    chi_path = _wrap_deg(chi_path_unwrapped).astype(np.float32)
    # Encode the non-linear q_open path as endpoint-fixed harmonic coefficients.
    # This is a least-squares coefficient optimization over the existing protein
    # path target; ligand torsion coefficients are additionally optimized against
    # ColdBridge atom-pair distances after the ligand seed is known.
    chi_harmonic_coeff = _fit_harmonic_coeff_to_path(
        chi_apo,
        chi_delta_unwrapped,
        coldbridge_p_grid,
        chi_path_unwrapped,
        order=3,
    )
    chi_harmonic_coeff *= chi_valid[:, :, None].astype(np.float32)
    res_frame_harmonic_coeff = _fit_harmonic_coeff_to_path(
        np.zeros_like(res_delta),
        res_delta,
        coldbridge_p_grid,
        res_frame_delta_path,
        order=3,
    )
    res_frame_harmonic_coeff *= holo_res_valid[:, None, None].astype(np.float32)

    # Simple path diagnostics. The clash proxy uses a rigid holo-ligand internal
    # geometry translated along the bridge centers; it is not used as a raw path
    # morph for training unless a loss explicitly opts in.
    centers_preview = np.stack([
        entrance_center,
        0.75 * entrance_center + 0.25 * pocket_center,
        0.40 * entrance_center + 0.60 * pocket_center,
        0.15 * entrance_center + 0.85 * lig_center,
        0.05 * pocket_center + 0.95 * lig_center,
        lig_center,
    ], axis=0).astype(np.float32)
    holo_centered_preview = lig_xyz_apo - lig_center.reshape(1, 3)
    clash_score_B0_to_B5 = np.zeros((6,), dtype=np.float32)
    for bi in range(6):
        lig_preview = holo_centered_preview + centers_preview[bi].reshape(1, 3)
        close_pairs = 0
        for k in graph_keys:
            if k in apo:
                md = _min_res_lig_dist(apo[k], lig_preview)
                if md < 2.0:
                    close_pairs += 1
        clash_score_B0_to_B5[bi] = float(close_pairs)
    contact_recovery_B0_to_B5 = q_B0_to_B5[:, 2].astype(np.float32)
    pocket_opening_B0_to_B5 = q_B0_to_B5[:, 0].astype(np.float32)
    path_valid_mask_B0_to_B5 = (clash_score_B0_to_B5 <= max(20.0, 0.25 * max(1, int(pocket_mask.sum())))).astype(np.uint8)

    alignment_sidecar = {
        "schema": "coflow_alignment_sidecar_v0.3_coldbridge",
        "apo_to_holo_target_frame": "holo_transformed_into_apo_stable_core_frame",
        "holo_to_apo_R": R.astype(np.float32),
        "holo_to_apo_t": t.astype(np.float32),
        "initial_all_common_ca_rmsd": np.asarray([rmsd0], dtype=np.float32),
        "stable_core_ca_rmsd": np.asarray([stable_rmsd], dtype=np.float32),
        "pocket_ca_rmsd": np.asarray([pocket_rmsd], dtype=np.float32),
        "case_type_id": np.asarray([case_id], dtype=np.int64),
        "case_type_name": case_name,
        "graph_res_keys": [f"{k[0]}:{k[1]}:{k[2]}" for k in graph_keys],
        "mapped_holo_res_keys": [f"{apo_to_holo[k][0]}:{apo_to_holo[k][1]}:{apo_to_holo[k][2]}" if k in apo_to_holo else "" for k in graph_keys],
        "mapping_method": mapping_meta.get("mapping_method", "unknown"),
        "mapping_common_res_ratio": np.asarray([float(mapping_meta.get("common_res_ratio", 0.0))], dtype=np.float32),
        "mapping_n_mapped_res": np.asarray([int(mapping_meta.get("n_mapped_res", 0))], dtype=np.int64),
        "mapping_n_exact_res": np.asarray([int(mapping_meta.get("n_exact_res", 0))], dtype=np.int64),
        "mapping_chain_map_json": json.dumps(mapping_meta.get("chain_map", {}), ensure_ascii=False),
        "mapping_assembly_evidence": mapping_meta.get("assembly_mapping", {}),
        "common_res_mask": common_mask,
        "apo_res_pos": apo_res_pos,
        "holo_res_pos_aligned": holo_res_pos,
        "holo_res_valid": holo_res_valid,
        "res_frame_delta": res_delta,
        "res_frame_trans_delta": res_delta,
        "res_frame_disp": res_disp,
        "apo_res_frame_R": apo_res_frame_R,
        "holo_res_frame_R": holo_res_frame_R,
        "res_frame_rotvec_delta": res_frame_rotvec_delta,
        "res_frame_rot_angle_deg": res_frame_rot_angle_deg,
        "res_frame_valid": res_frame_valid,
        "stable_core_mask": stable_mask,
        "stable_core_selection_mode": stable_core_selection_mode,
        "stable_core_valid": np.asarray([stable_core_valid], dtype=np.uint8),
        "protein_global_motion_valid": np.asarray(
            [stable_core_valid], dtype=np.uint8
        ),
        "pocket_mask": pocket_mask,
        "gate_mask": gate_mask,
        "moving_res_mask": moving_mask,
        "clash_gate_mask": clash_gate_mask,
        "chi_gate_mask": chi_gate_mask,
        "moving_gate_mask": moving_gate_mask,
        "entrance_gate_mask": entrance_gate_mask,
        "loop_gate_mask": loop_gate_mask,
        "block_candidate_mask": block_candidate_mask,
        "hinge_candidate_mask": hinge_candidate_mask,
        "loop_segments": loop_segments,
        "block_segments": block_segments,
        "apo_ligand_min_dist": apo_ligand_min_dist,
        "holo_ligand_min_dist": holo_ligand_min_dist,
        "chi_apo_deg": chi_apo,
        "chi_holo_deg": chi_holo,
        "chi_delta_deg": chi_delta,
        "chi_delta_unwrapped_deg": chi_delta_unwrapped.astype(np.float32),
        "chi_holo_unwrapped_deg": chi_holo_unwrapped.astype(np.float32),
        "chi_direction": chi_direction.astype(np.int8),
        "chi_flip_class": chi_flip_class.astype(np.int8),
        "chi_valid": chi_valid,
        "chi_harmonic_coeff": chi_harmonic_coeff,
        "res_frame_harmonic_coeff": res_frame_harmonic_coeff,
        "chi1_apo_deg": chi1_apo,
        "chi1_holo_deg": chi1_holo,
        "chi1_delta_deg": chi1_delta,
        "chi1_valid": chi1_valid,
        "protein_atom_keys": atom_keys,
        "protein_atom_feat": protein_atom_feat,
        "protein_atom_res_index": protein_atom_res_index,
        "protein_atom_is_backbone": protein_atom_is_backbone,
        "protein_atom_is_sidechain": protein_atom_is_sidechain,
        "protein_atom_is_donor": protein_atom_is_donor,
        "protein_atom_is_acceptor": protein_atom_is_acceptor,
        "protein_atom_charge": protein_atom_charge,
        "protein_atom_vdw_r": protein_atom_vdw_r,
        "protein_atom_vdw_eps": protein_atom_vdw_eps,
        "protein_atom_pos_apo": protein_atom_pos_apo,
        "protein_atom_pos_holo_aligned": protein_atom_pos_holo_aligned,
        "protein_atom_holo_valid": protein_atom_holo_valid,
        "protein_res_pos_B0_to_B5": protein_res_pos_B0_to_B5,
        "res_frame_delta_B0_to_B5": res_frame_delta_B0_to_B5,
        "chi_B0_to_B5": chi_B0_to_B5,
        "chi1_B0_to_B5": chi1_B0_to_B5,
        "coldbridge_p_grid": coldbridge_p_grid,
        "q_path": q_path,
        "protein_res_pos_path": protein_res_pos_path,
        "res_frame_delta_path": res_frame_delta_path,
        "chi_path": chi_path,
        "chi_path_unwrapped_deg": chi_path_unwrapped.astype(np.float32),
        "endpoint_trust_score": np.asarray([max(0.0, min(1.0, 1.0 - float(stable_rmsd) / 4.0))], dtype=np.float32),
        "missing_residue_mask": (1 - common_mask.astype(np.uint8)).astype(np.uint8),
        "poor_geometry_mask": np.logical_and(common_mask.astype(bool), res_frame_valid.astype(bool) == False).astype(np.uint8),
    }

    # Center-only semantic anchors for bridge supervision.  Full ligand endpoint
    # remains graph['lig_atom_pos_crystal'] after transform; we do not store a
    # coordinate morph trajectory as the training path.
    centers = np.stack([
        entrance_center,
        0.75 * entrance_center + 0.25 * pocket_center,
        0.40 * entrance_center + 0.60 * pocket_center,
        0.15 * entrance_center + 0.85 * lig_center,
        0.05 * pocket_center + 0.95 * lig_center,
        lig_center,
    ], axis=0).astype(np.float32)
    bridge_sidecar = {
        "schema": "coflow_bridge_sidecar_v0.3_coldbridge",
        "states": ["B0_apo_entrance", "B1_encounter", "B2_entry", "B3_prebound_repair", "B4_late_repair", "B5_holo_endpoint"],
        "q_names": ["q_open", "q_entry", "q_contact", "q_repair"],
        "q_B0_to_B5": q_B0_to_B5,
        "ligand_center_B0_to_B5": centers,
        "pocket_center_apo": pocket_center.astype(np.float32),
        "entrance_center_apo": entrance_center.astype(np.float32),
        "entry_direction_apo": entry_dir.astype(np.float32),
        "ligand_holo_center_apo": lig_center.astype(np.float32),
        "ligand_holo_pos_apo": lig_xyz_apo.astype(np.float32),
        "protein_res_pos_B0_to_B5": protein_res_pos_B0_to_B5,
        "res_frame_delta_B0_to_B5": res_frame_delta_B0_to_B5,
        "chi_B0_to_B5": chi_B0_to_B5,
        "chi1_B0_to_B5": chi1_B0_to_B5,
        "pocket_opening_B0_to_B5": pocket_opening_B0_to_B5,
        "clash_score_B0_to_B5": clash_score_B0_to_B5,
        "contact_recovery_B0_to_B5": contact_recovery_B0_to_B5,
        "path_valid_mask_B0_to_B5": path_valid_mask_B0_to_B5,
        "coldbridge_p_grid": coldbridge_p_grid,
        "q_path": q_path,
        "protein_res_pos_path": protein_res_pos_path,
        "res_frame_delta_path": res_frame_delta_path,
        "chi_path": chi_path,
        "chi_path_unwrapped_deg": chi_path_unwrapped.astype(np.float32),
        "chi_delta_unwrapped_deg": chi_delta_unwrapped.astype(np.float32),
        "chi_direction": chi_direction.astype(np.int8),
        "chi_flip_class": chi_flip_class.astype(np.int8),
        "cold_protein_atom_pos_apo": protein_atom_pos_apo,
        "cold_protein_atom_pos_holo_aligned": protein_atom_pos_holo_aligned,
        "cold_protein_atom_valid": protein_atom_holo_valid,
        "cold_protein_atom_res_index": protein_atom_res_index,
        "cold_protein_atom_keys": atom_keys,
        "cold_protein_atom_feat": protein_atom_feat,
        "cold_protein_atom_is_backbone": protein_atom_is_backbone,
        "cold_protein_atom_is_sidechain": protein_atom_is_sidechain,
        "cold_protein_atom_is_donor": protein_atom_is_donor,
        "cold_protein_atom_is_acceptor": protein_atom_is_acceptor,
        "cold_protein_atom_charge": protein_atom_charge,
        "cold_protein_atom_vdw_r": protein_atom_vdw_r,
        "cold_protein_atom_vdw_eps": protein_atom_vdw_eps,
        "cold_protein_atom_feat_valid": np.ones((int(protein_atom_feat.shape[0]),), dtype=np.uint8),
        "cold_pocket_mask": pocket_mask,
        "cold_gate_mask": gate_mask,
        "bridge_construction_note": "v0.3 ColdBridge stores B0-B5 plus dense p-grid internal-coordinate path targets, torsion/chi unwrapping, and atom-pair distance glidepath supervision; protein raw-coordinate morph is not used as model input.",
    }

    qc = {
        "ok": True,
        "schema": "coflow_apo2mol_qc_v0.3_coldbridge",
        "complex_id": files.complex_id,
        "n_graph_res": int(n_res),
        "n_common_res": int(len(common)),
        "n_stable_core_res": int(len(stable)),
        "stable_core_selection_mode": stable_core_selection_mode,
        "stable_core_valid": int(stable_core_valid),
        "protein_global_motion_valid": int(stable_core_valid),
        "n_pocket_res": int(pocket_mask.sum()),
        "n_gate_res": int(gate_mask.sum()),
        "n_moving_res": int(moving_mask.sum()),
        "n_chi1_valid": int(chi1_valid.sum()),
        "n_chi_valid_total": int(chi_valid.sum()),
        "n_res_frame_valid": int(res_frame_valid.sum()),
        "n_loop_segments": int(len(loop_segments)),
        "n_block_segments": int(len(block_segments)),
        "n_protein_atom_targets": int(protein_atom_holo_valid.sum()),
        "n_clash_gate_res": int(clash_gate_mask.sum()),
        "n_chi_gate_res": int(chi_gate_mask.sum()),
        "n_moving_gate_res": int(moving_gate_mask.sum()),
        "n_entrance_gate_res": int(entrance_gate_mask.sum()),
        "coldbridge_n_p_grid": int(coldbridge_p_grid.shape[0]),
        "coldbridge_harmonic_order": 3,
        "chi_harmonic_coeff_abs_max": float(np.max(np.abs(chi_harmonic_coeff))) if chi_harmonic_coeff.size else 0.0,
        "res_frame_harmonic_coeff_abs_max": float(np.max(np.abs(res_frame_harmonic_coeff))) if res_frame_harmonic_coeff.size else 0.0,
        "initial_all_common_ca_rmsd": float(rmsd0),
        "stable_core_ca_rmsd": float(stable_rmsd),
        "pocket_ca_rmsd": pocket_rmsd,
        "case_type_id": int(case_id),
        "case_type_name": str(case_name),
        "mapping_method": str(mapping_meta.get("mapping_method", "unknown")),
        "mapping_common_res_ratio": float(mapping_meta.get("common_res_ratio", 0.0)),
        "mapping_n_mapped_res": int(mapping_meta.get("n_mapped_res", 0)),
        "mapping_n_exact_res": int(mapping_meta.get("n_exact_res", 0)),
        "mapping_duplicate_target_res": int(
            mapping_meta.get("mapping_duplicate_target_res", 0)
        ),
        "mapping_is_injective": bool(
            mapping_meta.get("mapping_is_injective", False)
        ),
        "symmetric_atom_renaming_residue_count": int(
            symmetric_rename_count
        ),
    }
    return alignment_sidecar, bridge_sidecar, qc, lig_apo_mol


def json_dumps_safe(obj: Any) -> str:
    def conv(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        if isinstance(x, Path):
            return str(x)
        raise TypeError(type(x).__name__)
    return json.dumps(obj, indent=2, ensure_ascii=False, default=conv)
