"""Shared lightweight protein atom chemistry features.

These features are intentionally identical in width and semantics to the
``protein_atom_static.pt`` atom feature rows, so cold holo-aligned atom lists can
carry their own same-order features instead of borrowing a separate atom table.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}
ELEMENT_BUCKETS = ["C", "N", "O", "S", "P", "F", "CL", "BR", "I", "SE", "OTHER"]
ELEMENT_TO_IDX = {e: i for i, e in enumerate(ELEMENT_BUCKETS)}
ATOMIC_NUM = {
    "H": 1,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "P": 15,
    "S": 16,
    "CL": 17,
    "BR": 35,
    "I": 53,
    "SE": 34,
    "ZN": 30,
    "MG": 12,
    "CA": 20,
    "NA": 11,
}

PROT_ACCEPTOR = {
    ("*", "O"),
    ("ASP", "OD1"),
    ("ASP", "OD2"),
    ("GLU", "OE1"),
    ("GLU", "OE2"),
    ("ASN", "OD1"),
    ("GLN", "OE1"),
    ("SER", "OG"),
    ("THR", "OG1"),
    ("TYR", "OH"),
    ("CYS", "SG"),
    ("HIS", "ND1"),
    ("HIS", "NE2"),
}

PROT_DONOR = {
    ("*", "N"),
    ("LYS", "NZ"),
    ("ARG", "NE"),
    ("ARG", "NH1"),
    ("ARG", "NH2"),
    ("ASN", "ND2"),
    ("GLN", "NE2"),
    ("SER", "OG"),
    ("THR", "OG1"),
    ("TYR", "OH"),
    ("CYS", "SG"),
    ("HIS", "ND1"),
    ("HIS", "NE2"),
    ("TRP", "NE1"),
}

PROT_CHARGE = {
    ("ASP", "OD1"): -0.5,
    ("ASP", "OD2"): -0.5,
    ("GLU", "OE1"): -0.5,
    ("GLU", "OE2"): -0.5,
    ("LYS", "NZ"): +1.0,
    ("ARG", "NH1"): +0.5,
    ("ARG", "NH2"): +0.5,
}


def norm_element(element: str) -> str:
    elem = (element or "").strip().upper()
    if not elem:
        return "X"
    if len(elem) == 2:
        return elem[0] + elem[1]
    return elem


def vdw_radius(element: str) -> float:
    table = {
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
    return float(table.get(norm_element(element), 1.80))


def vdw_epsilon(element: str) -> float:
    table = {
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
    return float(table.get(norm_element(element), 0.10))


def protein_atom_feature(
    resname: str,
    atom_name: str,
    element: str,
    is_backbone: bool,
    is_sidechain: bool,
) -> Tuple[np.ndarray, int, int, float, float, float]:
    resn = str(resname or "UNK").upper()
    atom = str(atom_name or "").strip().upper()
    elem = norm_element(element)
    x = np.zeros((len(ELEMENT_BUCKETS) + 6,), dtype=np.float32)
    x[ELEMENT_TO_IDX.get(elem, ELEMENT_TO_IDX["OTHER"])] = 1.0
    z = int(ATOMIC_NUM.get(elem, 0))
    donor = 1 if ((resn, atom) in PROT_DONOR or ("*", atom) in PROT_DONOR) else 0
    acceptor = 1 if ((resn, atom) in PROT_ACCEPTOR or ("*", atom) in PROT_ACCEPTOR) else 0
    charge = float(PROT_CHARGE.get((resn, atom), 0.0))
    base = len(ELEMENT_BUCKETS)
    x[base + 0] = float(z) / 30.0
    x[base + 1] = float(bool(is_backbone))
    x[base + 2] = float(bool(is_sidechain))
    x[base + 3] = float(donor)
    x[base + 4] = float(acceptor)
    x[base + 5] = float(charge)
    return x, donor, acceptor, charge, vdw_radius(elem), vdw_epsilon(elem)


def is_backbone_atom(atom_name: str) -> bool:
    return str(atom_name or "").strip().upper() in BACKBONE_ATOMS
