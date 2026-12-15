from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

# ==========================
# Residue taxonomy (lightweight)
# ==========================
AA20 = [
    "ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
    "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL",
]
AA_LIST = AA20 + ["UNK"]
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_LIST)}

# Coarse physchem groups (minimal, stable across datasets)
HYDROPHOBIC = {"ALA","VAL","ILE","LEU","MET","PHE","TRP","PRO","TYR"}
POSITIVE = {"LYS","ARG","HIS"}
NEGATIVE = {"ASP","GLU"}
POLAR = {"SER","THR","ASN","GLN","CYS","HIS","TYR"}

# Canonical mapping for common protein-like non-standard residues.
# The goal is NOT chemistry-perfect standardization, but to prevent
# feature collapse (all-zero) for frequent PTMs / variants.
RESNAME_MAP: dict[str, str] = {
    # Selenium / special amino acids
    "MSE": "MET",  # selenomethionine
    "SEC": "CYS",  # selenocysteine
    "PYL": "LYS",  # pyrrolysine

    # Histidine protonation / naming variants (often appear after protonation pipelines)
    "HID": "HIS",
    "HIE": "HIS",
    "HIP": "HIS",

    # Common side-chain state variants
    "CYX": "CYS",
    "ASH": "ASP",
    "GLH": "GLU",
    "LYN": "LYS",

    # Frequent phosphorylation / oxidation etc.
    "SEP": "SER",  # phosphoserine
    "TPO": "THR",  # phosphothreonine
    "PTR": "TYR",  # phosphotyrosine
    "CSO": "CYS",  # cysteine sulfinic acid

    # Pyroglutamate (ambiguous GLU/GLN origin). Use GLU as a stable default.
    "PCA": "GLU",

    # Lysine modifications seen in some PDBBind-like sets
    "LLP": "LYS",
}


def map_resname(resname_raw: str) -> tuple[str, bool]:
    """Map raw residue name (3-letter) to canonical AA20/UNK.

    Returns:
        (resname_canonical, is_modified)
    """
    raw = (resname_raw or "").strip().upper()
    mapped = RESNAME_MAP.get(raw, raw)
    if mapped in AA20:
        return mapped, (mapped != raw)
    return "UNK", (raw != "UNK")


# ==========================
# Chi1 availability (mask for side-chain torsion supervision)
# ==========================
# Standard chi1 definition: N-CA-CB-CG (or equivalent).
# For residues without chi1 (GLY, ALA) => invalid.
CHI1_FOUR_ATOMS: dict[str, tuple[str, str, str, str]] = {
    # canonical: (N, CA, CB, X)
    "ARG": ("N", "CA", "CB", "CG"),
    "ASN": ("N", "CA", "CB", "CG"),
    "ASP": ("N", "CA", "CB", "CG"),
    "CYS": ("N", "CA", "CB", "SG"),
    "GLN": ("N", "CA", "CB", "CG"),
    "GLU": ("N", "CA", "CB", "CG"),
    "HIS": ("N", "CA", "CB", "CG"),
    "ILE": ("N", "CA", "CB", "CG1"),
    "LEU": ("N", "CA", "CB", "CG"),
    "LYS": ("N", "CA", "CB", "CG"),
    "MET": ("N", "CA", "CB", "CG"),
    "PHE": ("N", "CA", "CB", "CG"),
    "PRO": ("N", "CA", "CB", "CG"),
    "SER": ("N", "CA", "CB", "OG"),
    "THR": ("N", "CA", "CB", "OG1"),
    "TRP": ("N", "CA", "CB", "CG"),
    "TYR": ("N", "CA", "CB", "CG"),
    "VAL": ("N", "CA", "CB", "CG1"),
}


def chi1_is_computable(resname_canonical: str, present_atoms: set[str]) -> bool:
    res = (resname_canonical or "UNK").upper()
    if res not in CHI1_FOUR_ATOMS:
        return False
    a1, a2, a3, a4 = CHI1_FOUR_ATOMS[res]
    return (a1 in present_atoms) and (a2 in present_atoms) and (a3 in present_atoms) and (a4 in present_atoms)


@dataclass
class Residue:
    chain: str
    resseq: int
    icode: str
    resname: str          # canonical AA20/UNK
    resname_raw: str      # raw PDB residue name
    is_modified: bool
    ca: np.ndarray        # [3] (CA; if missing uses centroid)
    centroid: np.ndarray  # [3]
    has_ca: bool
    bb_complete: bool
    chi1_valid: bool
    n: np.ndarray | None = None
    c: np.ndarray | None = None
    atoms: list[str] | None = None


def parse_pdb_residues(
    pdb_path: str, *, preserve_observed_order: bool = False
) -> list[Residue]:
    """Parse residues from PDB ATOM records.

    Design goals:
    - Keep residues even if non-standard: map to AA20 or UNK.
    - Prefer CA position; fallback to centroid if CA missing.
    - Record backbone completeness + chi1 validity for masking.
    - Resolve altloc: blank/'A' preferred, then higher occupancy.
    """
    pdb_path = str(pdb_path)
    residues: dict[tuple[str, int, str], dict] = {}

    in_model = False
    for line in Path(pdb_path).read_text(errors="ignore").splitlines():
        # stop at first MODEL/ENDMDL block if present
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
        altloc = line[16].strip()  # '' or 'A' preferred
        resname_raw = line[17:20].strip().upper()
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
        if key not in residues:
            residues[key] = {
                "atom_pos": {},  # atom -> (priority, occ, (x,y,z))
                "atoms": set(),
                "resname_raw": resname_raw,
            }

        # choose best altloc for this atom
        prio = 2 if altloc in ("", "A") else 1
        prev = residues[key]["atom_pos"].get(atom)
        cur = (prio, occ, (x, y, z))
        if prev is None or (cur[0] > prev[0]) or (cur[0] == prev[0] and cur[1] > prev[1]):
            residues[key]["atom_pos"][atom] = cur
        residues[key]["atoms"].add(atom)

    out: list[Residue] = []
    for (chain, resseq, icode), v in residues.items():
        atom_pos = {a: np.asarray(t[2], dtype=np.float32) for a, t in v["atom_pos"].items()}
        if not atom_pos:
            continue
        coords = np.stack(list(atom_pos.values()), axis=0)
        centroid = coords.mean(axis=0)
        has_ca = ("CA" in atom_pos)
        ca = atom_pos.get("CA", centroid)
        n = atom_pos.get("N", None)
        c = atom_pos.get("C", None)

        present_atoms = set(v.get("atoms", set()))
        bb_complete = all(a in present_atoms for a in ["N", "CA", "C", "O"])

        resname_raw = str(v.get("resname_raw", "UNK"))
        resname, is_modified = map_resname(resname_raw)
        chi1_valid = chi1_is_computable(resname, present_atoms)

        out.append(
            Residue(
                chain=str(chain),
                resseq=int(resseq),
                icode=str(icode),
                resname=resname,
                resname_raw=resname_raw,
                is_modified=bool(is_modified),
                ca=ca,
                centroid=centroid,
                has_ca=bool(has_ca),
                bb_complete=bool(bb_complete),
                chi1_valid=bool(chi1_valid),
                n=n,
                c=c,
                atoms=sorted(list(present_atoms)),
            )
        )

    # Python dictionaries preserve first-observed order.  PT V2 opts into that
    # order because PDB insertion codes are not guaranteed to be lexical.  The
    # historical default remains unchanged for legacy graph consumers.
    if not preserve_observed_order:
        out.sort(key=lambda r: (r.chain, r.resseq, r.icode))
    return out


def residue_features(resname: str) -> np.ndarray:
    """Minimal residue features for docking (stable & extensible).

    - 21-dim one-hot for AA20 + UNK
    - 4 coarse physchem flags: hydrophobic, polar, positive, negative

    Notes:
    - Non-standard residues should be mapped to canonical AA20 or UNK before calling.
    - This is intentionally lightweight; richer features can be added later without
      breaking schema by appending new dims.
    """
    x = np.zeros((21 + 4,), dtype=np.float32)
    res = (resname or "UNK").upper()
    idx = AA_TO_IDX.get(res, AA_TO_IDX["UNK"])
    x[idx] = 1.0

    # flags are computed on canonical AA20 only
    x[21 + 0] = 1.0 if res in HYDROPHOBIC else 0.0
    x[21 + 1] = 1.0 if res in POLAR else 0.0
    x[21 + 2] = 1.0 if res in POSITIVE else 0.0
    x[21 + 3] = 1.0 if res in NEGATIVE else 0.0
    return x
