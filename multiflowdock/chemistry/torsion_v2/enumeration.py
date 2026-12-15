from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Iterable, Sequence

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from multiflowdock.chemistry.ligand import ROTATABLE_BOND_SMARTS, rotatable_bonds as legacy_rotatable_bonds
from .schema import ROTOR_GRAPH_SEPARATION_POLICY



# Exact Strict SMARTS in official RDKit Release_2025_09_4 before PR #9096.
RDKIT_STRICT_PRE_9096_SMARTS = (
    "[!$(*#*)&!D1&!$(C(F)(F)F)&!$(C(Cl)(Cl)Cl)&!$(C(Br)(Br)Br)"
    "&!$(C([CH3])([CH3])[CH3])"
    "&!$([CD3](=[N,O,S])-!@[#7,O,S!D1])"
    "&!$([#7,O,S!D1]-!@[CD3]=[N,O,S])"
    "&!$([CD3](=[N+])-!@[#7!D1])"
    "&!$([#7!D1]-!@[CD3]=[N+])]"
    "-,:;!@"
    "[!$(*#*)&!D1&!$(C(F)(F)F)&!$(C(Cl)(Cl)Cl)&!$(C(Br)(Br)Br)"
    "&!$(C([CH3])([CH3])[CH3])]"
)

# Exact Strict SMARTS in RDKit master after PR #9096, copied from the official
# Code/GraphMol/Descriptors/Lipinski.cpp source. This is an explicit candidate,
# not a claim that the public count API returns an ordered bond list.
RDKIT_STRICT_POST_9096_SMARTS = (
    "[!$(*#*)&!D1&!$(C(F)(F)F)&!$(C(Cl)(Cl)Cl)&!$(C(Br)(Br)Br)"
    "&!$(C([CH3])([CH3])[CH3])&!$([CH3])"
    "&!$([CD3](=[N,O,S])-!@[#7,O,S!D1])"
    "&!$([#7,O,S!D1]-!@[CD3]=[N,O,S])"
    "&!$([CD3](=[N+])-!@[#7!D1])"
    "&!$([#7!D1]-!@[CD3]=[N+])]"
    "-,:;!@"
    "[!$(*#*)&!D1&!$(C(F)(F)F)&!$(C(Cl)(Cl)Cl)&!$(C(Br)(Br)Br)"
    "&!$(C([CH3])([CH3])[CH3])&!$([CH3])]"
)

RDKIT_NONSTRICT_SOURCE_SMARTS = "[!$(*#*)&!D1]-,:;!@[!$(*#*)&!D1]"
RDKIT_STRICT_LINKAGES_BASE_SMARTS = "[!$([D1&!#1])]-,:;!@[!$([D1&!#1])]"
RDKIT_STRICT_LINKAGES_SYMMETRIC_RING_SMARTS = (
    "[a;r6;$(a(-,:;!@[a;r6])(a[!#1])a[!#1])]-,:;!@"
    "[a;r6;$(a(-,:;!@[a;r6])(a[!#1])a)]"
)
RDKIT_STRICT_LINKAGES_NONRING_AMIDE_SMARTS = "[C&!R](=O)NC"
RDKIT_STRICT_LINKAGES_TERMINAL_TRIPLE_SMARTS = "C#[#6,#7]"


@dataclass(frozen=True)
class BondEnumeration:
    name: str
    bonds: tuple[tuple[int, int], ...]
    count: int
    ordered_action_list_available: bool
    basis: str
    notes: str = ""

    def payload(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "bonds": [list(x) for x in self.bonds],
            "count": int(self.count),
            "ordered_action_list_available": bool(self.ordered_action_list_available),
            "basis": self.basis,
            "notes": self.notes,
        }


def _unique_undirected(matches: Iterable[Sequence[int]]) -> tuple[tuple[int, int], ...]:
    result: set[tuple[int, int]] = set()
    for match in matches:
        if len(match) < 2:
            continue
        a, b = int(match[0]), int(match[1])
        if a == b:
            continue
        result.add((min(a, b), max(a, b)))
    return tuple(sorted(result))


def enumerate_smarts_bonds(mol: Chem.Mol, smarts: str) -> tuple[tuple[int, int], ...]:
    patt = Chem.MolFromSmarts(str(smarts))
    if patt is None:
        raise ValueError(f"invalid rotatable-bond SMARTS: {smarts}")
    return _unique_undirected(mol.GetSubstructMatches(patt, uniquify=True))


def enumerate_legacy(mol: Chem.Mol) -> BondEnumeration:
    bonds = _unique_undirected(legacy_rotatable_bonds(mol))
    private_available = bool(getattr(rdMolDescriptors, "_CalcNumRotatableBonds_smarts", None))
    return BondEnumeration(
        name="multiflowdock_legacy_private_or_fallback",
        bonds=bonds,
        count=len(bonds),
        ordered_action_list_available=True,
        basis="current MultiFlowDock chemistry/ligand.py",
        notes=("RDKit private SMARTS" if private_available else f"fallback SMARTS {ROTATABLE_BOND_SMARTS}"),
    )


def enumerate_strict_pre_9096_source(mol: Chem.Mol) -> BondEnumeration:
    bonds = enumerate_smarts_bonds(mol, RDKIT_STRICT_PRE_9096_SMARTS)
    return BondEnumeration(
        name="rdkit_strict_pre_9096_official_source",
        bonds=bonds,
        count=len(bonds),
        ordered_action_list_available=True,
        basis="RDKit official Release_2025_09_4 Lipinski.cpp Strict SMARTS",
        notes="source-derived bond list before explicit-H CH3 fix",
    )


def enumerate_strict_source_candidate(mol: Chem.Mol) -> BondEnumeration:
    bonds = enumerate_smarts_bonds(mol, RDKIT_STRICT_POST_9096_SMARTS)
    return BondEnumeration(
        name="rdkit_strict_post_9096_official_source_candidate",
        bonds=bonds,
        count=len(bonds),
        ordered_action_list_available=True,
        basis="RDKit official Lipinski.cpp Strict SMARTS after PR #9096",
        notes="source-derived bond list; public CalcNumRotatableBonds is count-only",
    )




ORDERED_ROTOR_CANDIDATES = (
    "rdkit_strict_post_9096_source_smarts",
    "rdkit_strict_pre_9096_source_smarts",
    "multiflowdock_legacy_private_or_fallback",
)
COUNT_ONLY_UNRESOLVED_CANDIDATES = (
    "public_rdkit_strict_count_only",
    "public_rdkit_strict_linkages_count_only",
)




def rotor_candidate_rule_signature(
    candidate_name: str,
    graph_separation_policy: str = ROTOR_GRAPH_SEPARATION_POLICY,
) -> str:
    """Hash the exact ordered-bond rule basis selected by the candidate name."""
    name = str(candidate_name)
    if name == "rdkit_strict_post_9096_source_smarts":
        basis = {"name": name, "smarts": RDKIT_STRICT_POST_9096_SMARTS, "source": "RDKit Release_2025_09_6 Lipinski.cpp / PR #9096"}
    elif name == "rdkit_strict_pre_9096_source_smarts":
        basis = {"name": name, "smarts": RDKIT_STRICT_PRE_9096_SMARTS, "source": "RDKit Release_2025_09_4 Lipinski.cpp"}
    elif name == "multiflowdock_legacy_private_or_fallback":
        basis = {
            "name": name,
            "smarts": str(ROTATABLE_BOND_SMARTS),
            "private_available": bool(getattr(rdMolDescriptors, "_CalcNumRotatableBonds_smarts", None)),
            "source": "current MultiFlowDock chemistry/ligand.py runtime resolution",
        }
    elif name in COUNT_ONLY_UNRESOLVED_CANDIDATES:
        raise NotImplementedError(f"{name} has no ordered bond rule to fingerprint")
    else:
        raise ValueError(f"unsupported rotor candidate {name!r}")
    basis["graph_separation_policy"] = str(graph_separation_policy)
    import json
    payload = json.dumps(basis, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def enumerate_ordered_rotor_candidate(mol: Chem.Mol, candidate_name: str) -> BondEnumeration:
    """Dispatch an explicit ordered action-bond candidate.

    Public ``CalcNumRotatableBonds`` options are intentionally rejected here
    because they return counts, not ordered bond identities.
    """
    name = str(candidate_name)
    if name == "rdkit_strict_post_9096_source_smarts":
        return enumerate_strict_source_candidate(mol)
    if name == "rdkit_strict_pre_9096_source_smarts":
        return enumerate_strict_pre_9096_source(mol)
    if name == "multiflowdock_legacy_private_or_fallback":
        return enumerate_legacy(mol)
    if name in COUNT_ONLY_UNRESOLVED_CANDIDATES:
        raise NotImplementedError(
            f"{name} is a public count/option contract, not an ordered bond enumerator; "
            "an official source-derived bond implementation must be supplied before use"
        )
    raise ValueError(
        f"unsupported rotor candidate {name!r}; supported ordered candidates={ORDERED_ROTOR_CANDIDATES}"
    )


def public_rdkit_counts(mol: Chem.Mol) -> tuple[BondEnumeration, BondEnumeration]:
    strict = int(
        rdMolDescriptors.CalcNumRotatableBonds(
            mol, rdMolDescriptors.NumRotatableBondsOptions.Strict
        )
    )
    strict_linkages = int(
        rdMolDescriptors.CalcNumRotatableBonds(
            mol, rdMolDescriptors.NumRotatableBondsOptions.StrictLinkages
        )
    )
    return (
        BondEnumeration(
            name="public_rdkit_strict_count",
            bonds=tuple(),
            count=strict,
            ordered_action_list_available=False,
            basis="rdMolDescriptors.CalcNumRotatableBonds(..., Strict)",
            notes="count/option contract only; not an ordered action-bond enumerator",
        ),
        BondEnumeration(
            name="public_rdkit_strict_linkages_count",
            bonds=tuple(),
            count=strict_linkages,
            ordered_action_list_available=False,
            basis="rdMolDescriptors.CalcNumRotatableBonds(..., StrictLinkages)",
            notes="count/option contract only; not an ordered action-bond enumerator",
        ),
    )


def classify_bond_chemistry(mol: Chem.Mol, bond_pair: Sequence[int]) -> tuple[str, ...]:
    a, b = (int(bond_pair[0]), int(bond_pair[1]))
    bond = mol.GetBondBetweenAtoms(a, b)
    if bond is None:
        return ("NO_BOND",)
    labels: list[str] = []
    if bond.IsInRing():
        labels.append("RING_BOND")
    if bond.GetIsAromatic():
        labels.append("AROMATIC_BOND")
    if str(bond.GetBondType()) != "SINGLE":
        labels.append(f"BOND_{str(bond.GetBondType()).upper()}")
    aa, ab = mol.GetAtomWithIdx(a), mol.GetAtomWithIdx(b)
    if aa.GetDegree() <= 1 or ab.GetDegree() <= 1:
        labels.append("TERMINAL_HEAVY_DEGREE")
    if aa.GetAtomicNum() == 1 or ab.GetAtomicNum() == 1:
        labels.append("HYDROGEN_BOND")

    def carbonyl_c(idx: int) -> bool:
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetAtomicNum() != 6:
            return False
        for bb in atom.GetBonds():
            other = bb.GetOtherAtom(atom)
            if bb.GetBondType() == Chem.BondType.DOUBLE and other.GetAtomicNum() in (7, 8, 16):
                return True
        return False

    if (carbonyl_c(a) and ab.GetAtomicNum() == 7) or (carbonyl_c(b) and aa.GetAtomicNum() == 7):
        labels.append("AMIDE_LIKE_C_N")
    if (carbonyl_c(a) and ab.GetAtomicNum() == 8) or (carbonyl_c(b) and aa.GetAtomicNum() == 8):
        labels.append("ESTER_ACID_LIKE_C_O")
    if bond.GetIsConjugated():
        labels.append("CONJUGATED")
    if aa.GetIsAromatic() and ab.GetIsAromatic():
        labels.append("BIARYL_LINKAGE")
    return tuple(labels or ["ORDINARY_SINGLE_CANDIDATE"])


def comparison_payload(mol: Chem.Mol) -> dict[str, Any]:
    legacy = enumerate_legacy(mol)
    strict_count, link_count = public_rdkit_counts(mol)
    pre_9096 = enumerate_strict_pre_9096_source(mol)
    source = enumerate_strict_source_candidate(mol)
    legacy_set = set(legacy.bonds)
    source_set = set(source.bonds)
    union = sorted(legacy_set | source_set)
    disagreements = []
    for bond in union:
        if (bond in legacy_set) == (bond in source_set):
            continue
        disagreements.append(
            {
                "bond": list(bond),
                "legacy": bond in legacy_set,
                "v2_candidate": bond in source_set,
                "chemistry_class": list(classify_bond_chemistry(mol, bond)),
            }
        )
    return {
        "legacy": legacy.payload(),
        "public_strict": strict_count.payload(),
        "public_strict_linkages": link_count.payload(),
        "official_source_strict_pre_9096": pre_9096.payload(),
        "official_source_strict_candidate": source.payload(),
        "official_9096_bond_level_removed": [list(x) for x in sorted(set(pre_9096.bonds) - set(source.bonds))],
        "official_9096_bond_level_added": [list(x) for x in sorted(set(source.bonds) - set(pre_9096.bonds))],
        "bond_level_disagreements": disagreements,
        "candidate_matches_public_strict_count": source.count == strict_count.count,
    }
