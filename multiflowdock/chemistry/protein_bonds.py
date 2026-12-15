"""Apo-only covalent connectivity for PT V2, not a force-field parameterizer.

Standard residue templates own intra-residue connectivity.  Sequence/TER-aware
peptides, explicit PDB CONECT/LINK/SSBOND and CYS-specific disulfide detection
own inter-residue connectivity. Generic proximity bonds are never authority.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np


PROTEIN_BOND_PROTOCOL = "coflowdock-protein-bonds-v1-template-explicit-apo"

# Shared with the legacy atom builder; its defaults and template contents stay
# unchanged. These are connectivity templates, not protonation/FF bond orders.
RES_EXTRA_BONDS = {
    "ALA": [("CA", "CB")],
    "ARG": [("CA", "CB"), ("CB", "CG"), ("CG", "CD"), ("CD", "NE"), ("NE", "CZ"), ("CZ", "NH1"), ("CZ", "NH2")],
    "ASN": [("CA", "CB"), ("CB", "CG"), ("CG", "OD1"), ("CG", "ND2")],
    "ASP": [("CA", "CB"), ("CB", "CG"), ("CG", "OD1"), ("CG", "OD2")],
    "CYS": [("CA", "CB"), ("CB", "SG")],
    "GLN": [("CA", "CB"), ("CB", "CG"), ("CG", "CD"), ("CD", "OE1"), ("CD", "NE2")],
    "GLU": [("CA", "CB"), ("CB", "CG"), ("CG", "CD"), ("CD", "OE1"), ("CD", "OE2")],
    "GLY": [],
    "HIS": [("CA", "CB"), ("CB", "CG"), ("CG", "ND1"), ("ND1", "CE1"), ("CE1", "NE2"), ("NE2", "CD2"), ("CD2", "CG")],
    "ILE": [("CA", "CB"), ("CB", "CG1"), ("CB", "CG2"), ("CG1", "CD1")],
    "LEU": [("CA", "CB"), ("CB", "CG"), ("CG", "CD1"), ("CG", "CD2")],
    "LYS": [("CA", "CB"), ("CB", "CG"), ("CG", "CD"), ("CD", "CE"), ("CE", "NZ")],
    "MET": [("CA", "CB"), ("CB", "CG"), ("CG", "SD"), ("SD", "CE")],
    "PHE": [("CA", "CB"), ("CB", "CG"), ("CG", "CD1"), ("CG", "CD2"), ("CD1", "CE1"), ("CD2", "CE2"), ("CE1", "CZ"), ("CE2", "CZ")],
    "PRO": [("CA", "CB"), ("CB", "CG"), ("CG", "CD"), ("CD", "N")],
    "SER": [("CA", "CB"), ("CB", "OG")],
    "THR": [("CA", "CB"), ("CB", "OG1"), ("CB", "CG2")],
    "TRP": [("CA", "CB"), ("CB", "CG"), ("CG", "CD1"), ("CG", "CD2"), ("CD1", "NE1"), ("NE1", "CE2"), ("CE2", "CD2"), ("CE2", "CZ2"), ("CZ2", "CH2"), ("CH2", "CZ3"), ("CZ3", "CE3"), ("CE3", "CD2")],
    "TYR": [("CA", "CB"), ("CB", "CG"), ("CG", "CD1"), ("CG", "CD2"), ("CD1", "CE1"), ("CD2", "CE2"), ("CE1", "CZ"), ("CE2", "CZ"), ("CZ", "OH")],
    "VAL": [("CA", "CB"), ("CB", "CG1"), ("CB", "CG2")],
    "UNK": [],
}


def parse_observed_segments(pdb_path: Path) -> dict[tuple[str, int, str], int]:
    segment, in_model = 0, False
    result: dict[tuple[str, int, str], int] = {}
    for line in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("MODEL"):
            if in_model:
                break
            in_model = True
            continue
        if in_model and line.startswith("ENDMDL"):
            break
        if line.startswith("TER"):
            segment += 1
            continue
        if not line.startswith("ATOM") or len(line) < 27:
            continue
        try:
            key = (line[21].strip() or "_", int(line[22:26]), line[26].strip() or "_")
        except ValueError:
            continue
        if result.setdefault(key, segment) != segment:
            raise ValueError(f"PT_V2_PROTEIN_RESIDUE_REPEATED_ACROSS_TER:{key}")
    return result


def sequence_adjacent(a: tuple[str, int, str], b: tuple[str, int, str]) -> bool:
    def rank(value: str) -> int | None:
        text = str(value).strip().upper()
        if text in {"", "_", ".", "?"}:
            return 0
        return ord(text) - ord("A") + 1 if len(text) == 1 and "A" <= text <= "Z" else None
    ia, ib = rank(a[2]), rank(b[2])
    return bool(a[0] == b[0] and ia is not None and ib is not None and
                ((a[1] == b[1] and ib == ia + 1) or (b[1] == a[1] + 1 and ib == 0)))


def build_apo_protein_bonds(payload: Mapping[str, Any], *, apo_pdb: Path) -> dict[str, Any]:
    """Replace proximity connectivity without changing atom order/coordinates.

    PDB explicit connections are restricted to retained atoms and the identity
    symmetry operator. Unknown/modified residues retain explicit connections;
    no arbitrary near-neighbor fallback fills their unknown chemistry.
    """
    xyz = np.asarray(payload["prot_atom_pos"], dtype=np.float64)
    names = [str(x).strip() for x in payload["prot_atom_name"]]
    rid = np.asarray(payload["prot_atom_res_index"], dtype=np.int64)
    keys = [(str(c), int(r), str(i).strip() or "_") for c, r, i in zip(
        payload["prot_atom_chain"], payload["prot_atom_resseq"], payload["prot_atom_icode"])]
    tables: dict[int, dict[str, int]] = {}
    for index, (res, name) in enumerate(zip(rid.tolist(), names)):
        tables.setdefault(res, {})[name] = index
    segments = parse_observed_segments(apo_pdb)
    bonds: dict[tuple[int, int], str] = {}

    def add(a: int, b: int, source: str) -> None:
        if a == b:
            raise ValueError("PT_V2_PROTEIN_SELF_BOND")
        bonds.setdefault(tuple(sorted((a, b))), source)

    backbone = [("N", "CA"), ("CA", "C"), ("C", "O"), ("C", "OXT")]
    for table in tables.values():
        resname = str(payload["prot_atom_resname"][next(iter(table.values()))])
        for a, b in backbone + RES_EXTRA_BONDS.get(resname, []):
            if a in table and b in table:
                add(table[a], table[b], "residue_template")
    for left in range(len(payload["prot_res_ids"]) - 1):
        ta, tb = tables.get(left, {}), tables.get(left + 1, {})
        if "C" not in ta or "N" not in tb:
            continue
        a, b = ta["C"], tb["N"]
        if (sequence_adjacent(keys[a], keys[b]) and segments[keys[a]] == segments[keys[b]]
                and float(np.linalg.norm(xyz[a] - xyz[b])) <= 1.95):
            add(a, b, "peptide_sequence")

    # Selected atom serials preserve the producer's altloc resolution. Never
    # attach a CONECT for an unselected altloc to a different atom of that name.
    serials = list(payload.get("prot_atom_serial", []))
    serial_map = {int(serial): i for i, serial in enumerate(serials)}
    if len(serial_map) != len(serials):
        raise ValueError("PT_V2_PROTEIN_ATOM_SERIAL_NOT_UNIQUE")
    atom_by_key = {(*key, name): i for i, (key, name) in enumerate(zip(keys, names))}
    altloc = [str(x).strip() for x in payload.get("prot_atom_altloc", [""] * len(names))]
    for line in apo_pdb.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("CONECT"):
            # Only the four covalent-neighbor columns, not legacy H-bond/salt links.
            fields = [line[i:i + 5].strip() for i in range(6, min(len(line), 31), 5)]
            if not fields or not fields[0]:
                continue
            try:
                center, *neighbors = [int(x) for x in fields if x]
            except ValueError as exc:
                raise ValueError("PT_V2_PROTEIN_CONECT_PARSE") from exc
            for neighbor in neighbors:
                if center in serial_map and neighbor in serial_map:
                    add(serial_map[center], serial_map[neighbor], "pdb_conect")
        elif line.startswith(("LINK  ", "SSBOND")):
            line = line.ljust(80)
            # A crystallographic mate is not an atom in the current joint state.
            if any(line[a:b].strip() not in {"", "1555"} for a, b in ((59, 65), (66, 72))):
                continue
            try:
                if line.startswith("SSBOND"):
                    ka = (line[15].strip() or "_", int(line[17:21]), line[21].strip() or "_", "SG")
                    kb = (line[29].strip() or "_", int(line[31:35]), line[35].strip() or "_", "SG")
                else:
                    ka = (line[21].strip() or "_", int(line[22:26]), line[26].strip() or "_", line[12:16].strip())
                    kb = (line[51].strip() or "_", int(line[52:56]), line[56].strip() or "_", line[42:46].strip())
            except ValueError as exc:
                raise ValueError("PT_V2_PROTEIN_EXPLICIT_LINK_PARSE") from exc
            if ka not in atom_by_key or kb not in atom_by_key:
                continue
            a, b = atom_by_key[ka], atom_by_key[kb]
            if line.startswith("LINK") and any(
                wanted and wanted != altloc[index]
                for wanted, index in ((line[16].strip(), a), (line[46].strip(), b))
            ):
                continue
            add(a, b, "pdb_ssbond" if line.startswith("SSBOND") else "pdb_link")

    # OpenMM-style CYS SG/no-HG nearest unpaired detection (<3 A), not generic
    # proximity bonding. Explicit disulfides always take priority.
    sulfurs = [table["SG"] for table in tables.values() if "SG" in table and "HG" not in table
               and str(payload["prot_atom_resname"][table["SG"]]) == "CYS"]
    sulfur_set = set(sulfurs)
    paired = {i for edge in bonds if set(edge) <= sulfur_set for i in edge}
    candidates = sorted((float(np.linalg.norm(xyz[a] - xyz[b])), a, b)
                        for i, a in enumerate(sulfurs) for b in sulfurs[:i])
    for distance, a, b in candidates:
        if 0.0 < distance < 3.0 and a not in paired and b not in paired:
            add(a, b, "disulfide_geometry")
            paired.update((a, b))

    edges = sorted(bonds)
    # Retain old order hints only on admitted edges. They remain coarse input
    # features, not a promise of force-field/protonation-ready bond orders.
    old_edges = np.asarray(payload["prot_atom_bond_index"], dtype=np.int64)
    if old_edges.ndim != 2 or old_edges.shape[0] != 2:
        raise ValueError("PT_V2_PROTEIN_BOND_INDEX_SHAPE")
    old_order = np.asarray(payload.get("prot_atom_bond_order", np.ones(old_edges.shape[1])))
    old_aromatic = np.asarray(payload.get("prot_atom_bond_is_aromatic", np.zeros(old_edges.shape[1])))
    if old_order.shape != (old_edges.shape[1],) or old_aromatic.shape != old_order.shape:
        raise ValueError("PT_V2_PROTEIN_BOND_HINT_SHAPE")
    hints = {tuple(sorted((int(a), int(b)))): (float(o), int(ar))
             for (a, b), o, ar in zip(old_edges.T, old_order, old_aromatic)}
    return {
        "prot_atom_bond_protocol": PROTEIN_BOND_PROTOCOL,
        "prot_atom_bond_index": np.asarray(edges, dtype=np.int64).reshape(-1, 2).T,
        "prot_atom_bond_source": [bonds[edge] for edge in edges],
        "prot_atom_bond_order": np.asarray([hints.get(e, (1., 0))[0] for e in edges], dtype=np.float32),
        "prot_atom_bond_is_aromatic": np.asarray([hints.get(e, (1., 0))[1] for e in edges], dtype=np.uint8),
    }
