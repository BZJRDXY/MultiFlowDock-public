from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from rdkit import Chem, rdBase

from .schema import HeavyIdentity, sha256_json


def _ordered_graph_payload(mol: Chem.Mol) -> dict:
    atoms = []
    for atom in mol.GetAtoms():
        atoms.append(
            {
                "z": int(atom.GetAtomicNum()),
                "isotope": int(atom.GetIsotope()),
                "formal_charge": int(atom.GetFormalCharge()),
                "chiral_tag": int(atom.GetChiralTag()),
                "aromatic": bool(atom.GetIsAromatic()),
            }
        )
    bonds = []
    for bond in mol.GetBonds():
        bonds.append(
            {
                "a": int(bond.GetBeginAtomIdx()),
                "b": int(bond.GetEndAtomIdx()),
                "type": str(bond.GetBondType()),
                "aromatic": bool(bond.GetIsAromatic()),
                "conjugated": bool(bond.GetIsConjugated()),
                "stereo": int(bond.GetStereo()),
            }
        )
    bonds.sort(key=lambda x: (min(x["a"], x["b"]), max(x["a"], x["b"]), x["type"], x["stereo"]))
    return {"atoms": atoms, "bonds": bonds}


def ordered_graph_uid(mol: Chem.Mol) -> str:
    """Hash chemistry in the molecule's current physical atom order."""

    return sha256_json(_ordered_graph_payload(mol))


@dataclass(frozen=True)
class SourceOrderedHeavyIdentity:
    graph_identity: HeavyIdentity
    artifact_atom_order_uid: str
    artifact_to_source_atom: tuple[int, ...]
    source_to_artifact_atom: tuple[int, ...]


def heavy_identity_in_source_order(
    mol: Chem.Mol,
    *,
    fragment_policy: str = "single_heavy_fragment_required",
) -> tuple[Chem.Mol, SourceOrderedHeavyIdentity]:
    """Remove explicit H while retaining the RAW coordinate-index order.

    The graph-invariant identity is still computed by the established
    canonical path, but the returned molecule is not renumbered.  This gives
    AIDocking a reversible RAW-index contract without changing the default
    canonical topology behavior used by existing callers.
    """

    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("identity molecule is empty")
    source = Chem.Mol(mol)
    source_atom_count = int(source.GetNumAtoms())
    source_index_property = "_data_v2_source_atom_index"
    for atom in source.GetAtoms():
        atom.SetIntProp(source_index_property, int(atom.GetIdx()))
    # ``RemoveHs`` intentionally preserves several classes of explicit H
    # (including mapped/stereo-significant H).  Data V2 is a heavy-atom
    # contract, so retaining those atoms makes the artifact-to-RAW map claim
    # that hydrogen indices are heavy atoms.  ``RemoveAllHs`` is required here;
    # the original RAW index remains carried by the private atom property.
    heavy = Chem.RemoveAllHs(source, sanitize=True)
    if any(int(atom.GetAtomicNum()) == 1 for atom in heavy.GetAtoms()):
        raise ValueError("heavy identity retained an explicit hydrogen")
    if not all(atom.HasProp(source_index_property) for atom in heavy.GetAtoms()):
        raise ValueError("RemoveHs did not preserve the private RAW atom index")
    artifact_to_source = tuple(
        int(atom.GetIntProp(source_index_property)) for atom in heavy.GetAtoms()
    )
    for atom in heavy.GetAtoms():
        atom.ClearProp(source_index_property)
    source_to_artifact = [-1] * source_atom_count
    for artifact_index, source_index in enumerate(artifact_to_source):
        source_to_artifact[source_index] = artifact_index
    _canonical, graph_identity = canonical_heavy_identity(
        mol,
        fragment_policy=fragment_policy,
    )
    return heavy, SourceOrderedHeavyIdentity(
        graph_identity=graph_identity,
        artifact_atom_order_uid=ordered_graph_uid(heavy),
        artifact_to_source_atom=artifact_to_source,
        source_to_artifact_atom=tuple(int(value) for value in source_to_artifact),
    )


def canonical_heavy_identity(
    mol: Chem.Mol,
    *,
    fragment_policy: str = "single_heavy_fragment_required",
) -> tuple[Chem.Mol, HeavyIdentity]:
    """Create a canonical heavy-atom copy without requiring atom-map properties.

    The input molecule is not modified. Heavy-to-source mapping is found by a
    chirality-aware substructure match and canonical atom order is derived from
    RDKit canonical ranks. Symmetry ambiguity is recorded in the mapping UID,
    not resolved by mutating atom-map properties.
    """
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("identity molecule is empty")
    source = Chem.Mol(mol)
    source_atom_count = int(source.GetNumAtoms())
    explicit_h_count = sum(1 for a in source.GetAtoms() if int(a.GetAtomicNum()) == 1)

    # Carry source indices through RemoveHs on a private molecule copy. This is
    # not an SDF atom-map requirement and does not mutate the caller's molecule
    # or its chemical identity. Fall back to a chirality-aware graph match only
    # when the RDKit operation does not preserve the private atom property.
    source_index_property = "_torsion_v2_source_atom_index"
    for atom in source.GetAtoms():
        atom.SetIntProp(source_index_property, int(atom.GetIdx()))
    heavy = Chem.RemoveAllHs(source, sanitize=True)
    if any(int(atom.GetAtomicNum()) == 1 for atom in heavy.GetAtoms()):
        raise ValueError("canonical heavy identity retained an explicit hydrogen")
    if all(atom.HasProp(source_index_property) for atom in heavy.GetAtoms()):
        heavy_source_order = [int(atom.GetIntProp(source_index_property)) for atom in heavy.GetAtoms()]
    else:
        matches = source.GetSubstructMatches(heavy, useChirality=True, uniquify=True, maxMatches=4096)
        matches = [
            tuple(int(x) for x in match)
            for match in matches
            if all(source.GetAtomWithIdx(int(x)).GetAtomicNum() != 1 for x in match)
        ]
        if not matches:
            raise ValueError("cannot map heavy identity back to source atom order")
        heavy_source_order = list(min(matches))
    for atom in heavy.GetAtoms():
        if atom.HasProp(source_index_property):
            atom.ClearProp(source_index_property)

    ranks = list(Chem.CanonicalRankAtoms(heavy, breakTies=True, includeChirality=True, includeIsotopes=True))
    canonical_old_order = sorted(range(heavy.GetNumAtoms()), key=lambda i: (int(ranks[i]), int(i)))
    canonical = Chem.RenumberAtoms(heavy, canonical_old_order)
    canonical_to_source = tuple(int(heavy_source_order[old_i]) for old_i in canonical_old_order)
    source_to_canonical = [-1] * source_atom_count
    for canonical_i, source_i in enumerate(canonical_to_source):
        source_to_canonical[source_i] = canonical_i

    fragments = [tuple(sorted(int(x) for x in frag)) for frag in Chem.GetMolFrags(canonical, asMols=False, sanitizeFrags=False)]
    fragments.sort(key=lambda f: (-len(f), f))
    if not fragments:
        raise ValueError("identity has no heavy-atom fragment")
    if fragment_policy == "single_heavy_fragment_required":
        if len(fragments) != 1:
            raise ValueError(
                "MULTI_FRAGMENT_LIGAND_REQUIRES_EXPLICIT_COMPONENT_POLICY:"
                f"fragment_count={len(fragments)}"
            )
        selected = fragments[0]
    elif fragment_policy == "largest_heavy_fragment_candidate":
        selected = fragments[0]
    elif fragment_policy == "all_fragments_audit_only":
        selected = tuple(sorted(x for frag in fragments for x in frag))
    else:
        raise ValueError(f"unsupported fragment_policy={fragment_policy!r}")

    smiles = Chem.MolToSmiles(canonical, canonical=True, isomericSmiles=True)
    unordered_identity_payload = {
        "canonical_isomeric_smiles": smiles,
        "formal_charge": int(Chem.GetFormalCharge(canonical)),
        "heavy_atom_count": int(canonical.GetNumAtoms()),
        "fragment_count": len(fragments),
    }
    identity_uid = sha256_json(unordered_identity_payload)
    atom_order_uid = ordered_graph_uid(canonical)
    mapping_uid = sha256_json(
        {
            "identity_uid": identity_uid,
            "atom_order_uid": atom_order_uid,
            "canonical_to_source": list(canonical_to_source),
            "source_atom_count": source_atom_count,
        }
    )
    # Stereo diagnostics may clear bond stereo; keep the returned graph equal
    # to the chemistry whose identity/order were computed above.
    potential_stereo = list(Chem.FindPotentialStereo(Chem.Mol(canonical), cleanIt=True, flagPossible=True))
    unspecified_stereo = [info for info in potential_stereo if str(info.specified).endswith("Unspecified")]
    stereo_status = "UNSPECIFIED_PRESENT" if unspecified_stereo else "NO_UNSPECIFIED_STEREO"
    identity = HeavyIdentity(
        identity_uid=identity_uid,
        mapping_uid=mapping_uid,
        canonical_smiles=smiles,
        atom_order_uid=atom_order_uid,
        source_atom_count=source_atom_count,
        heavy_atom_count=int(canonical.GetNumAtoms()),
        explicit_h_count=int(explicit_h_count),
        canonical_to_source=canonical_to_source,
        source_to_canonical_heavy=tuple(int(x) for x in source_to_canonical),
        fragment_count=len(fragments),
        selected_fragment_canonical_atoms=tuple(int(x) for x in selected),
        formal_charge=int(Chem.GetFormalCharge(canonical)),
        stereo_status=stereo_status,
        rdkit_version=str(rdBase.rdkitVersion),
    )
    return canonical, identity
