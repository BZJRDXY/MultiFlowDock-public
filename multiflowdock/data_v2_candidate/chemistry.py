from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

try:
    from rdkit import Chem
except Exception:  # pragma: no cover - reported at runtime
    Chem = None


@dataclass(frozen=True)
class LigandParseResult:
    status: str
    record_count: int
    strict_ok: bool
    lax_ok: bool
    atom_count: int
    heavy_atom_count: int
    bond_count: int
    fragment_count: int
    net_formal_charge: int
    has_conformer: bool
    error: str

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _require_rdkit() -> None:
    if Chem is None:
        raise RuntimeError("RDKit is required for ligand audit")


def _bounded_error(value: str, limit: int = 500) -> str:
    text = str(value).replace("\r", " ").replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "...[TRUNCATED]"


def _sdf_mol_blocks(path: str | Path) -> list[str]:
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    records: list[str] = []
    current: list[str] = []
    for line in text.splitlines(keepends=True):
        if line.strip() == "$$$$":
            if "".join(current).strip():
                records.append("".join(current))
            current = []
        else:
            current.append(line)
    if "".join(current).strip():
        records.append("".join(current))
    return records


def _single_sdf_mol_block(path: str | Path) -> tuple[str, int]:
    records = _sdf_mol_blocks(path)
    if len(records) != 1:
        raise ValueError(f"SDF_RECORD_COUNT_NOT_ONE:{len(records)}:{path}")
    return records[0], len(records)


def read_sdf_single(path: str | Path, *, sanitize: bool, remove_hs: bool = False):
    _require_rdkit()
    block, _record_count = _single_sdf_mol_block(path)
    return Chem.MolFromMolBlock(
        block,
        sanitize=bool(sanitize),
        removeHs=bool(remove_hs),
        strictParsing=True,
    )


# Compatibility name retained for callers; semantics are intentionally strict.
read_sdf_first = read_sdf_single


def parse_ligand_identity(path: str | Path) -> tuple[LigandParseResult, Any | None]:
    """Parse chemistry without requiring or using target coordinates."""
    p = Path(path)
    if not p.is_file():
        return (
            LigandParseResult(
                status="MISSING",
                record_count=0,
                strict_ok=False,
                lax_ok=False,
                atom_count=0,
                heavy_atom_count=0,
                bond_count=0,
                fragment_count=0,
                net_formal_charge=0,
                has_conformer=False,
                error="file missing",
            ),
            None,
        )
    strict_mol = None
    strict_error = ""
    record_count = 0
    try:
        records = _sdf_mol_blocks(p)
        record_count = len(records)
    except Exception as e:
        return (
            LigandParseResult(
                status="RECORD_COUNT_INVALID",
                record_count=0,
                strict_ok=False,
                lax_ok=False,
                atom_count=0,
                heavy_atom_count=0,
                bond_count=0,
                fragment_count=0,
                net_formal_charge=0,
                has_conformer=False,
                error=_bounded_error(f"{type(e).__name__}:{e}"),
            ),
            None,
        )
    if record_count != 1:
        return (
            LigandParseResult(
                status="RECORD_COUNT_INVALID",
                record_count=int(record_count),
                strict_ok=False,
                lax_ok=False,
                atom_count=0,
                heavy_atom_count=0,
                bond_count=0,
                fragment_count=0,
                net_formal_charge=0,
                has_conformer=False,
                error=f"SDF_RECORD_COUNT_NOT_ONE:{record_count}:{p}",
            ),
            None,
        )
    try:
        strict_mol = read_sdf_single(p, sanitize=True, remove_hs=False)
    except Exception as e:
        strict_error = _bounded_error(f"{type(e).__name__}:{e}")
    lax_mol = strict_mol
    lax_error = ""
    if lax_mol is None:
        try:
            lax_mol = read_sdf_single(p, sanitize=False, remove_hs=False)
        except Exception as e:
            lax_error = _bounded_error(f"{type(e).__name__}:{e}")
    mol = strict_mol if strict_mol is not None else lax_mol
    if mol is None:
        return (
            LigandParseResult(
                status="PARSE_FAIL",
                record_count=int(record_count),
                strict_ok=False,
                lax_ok=False,
                atom_count=0,
                heavy_atom_count=0,
                bond_count=0,
                fragment_count=0,
                net_formal_charge=0,
                has_conformer=False,
                error=";".join(x for x in (strict_error, lax_error) if x),
            ),
            None,
        )
    # Work on a copy and discard conformers so identity graph feasibility does
    # not depend on target coordinates even if the source SDF contains them.
    identity_mol = Chem.Mol(mol)
    identity_mol.RemoveAllConformers()
    atom_count = int(identity_mol.GetNumAtoms())
    heavy_count = sum(1 for a in identity_mol.GetAtoms() if a.GetAtomicNum() > 1)
    try:
        fragments = len(Chem.GetMolFrags(identity_mol, asMols=False, sanitizeFrags=False))
    except Exception:
        fragments = 0
    result = LigandParseResult(
        status="STRICT_OK" if strict_mol is not None else "LAX_ONLY",
        record_count=int(record_count),
        strict_ok=strict_mol is not None,
        lax_ok=lax_mol is not None,
        atom_count=atom_count,
        heavy_atom_count=int(heavy_count),
        bond_count=int(identity_mol.GetNumBonds()),
        fragment_count=int(fragments),
        net_formal_charge=int(sum(a.GetFormalCharge() for a in identity_mol.GetAtoms())),
        has_conformer=False,
        error="" if strict_mol is not None else strict_error,
    )
    return result, identity_mol


def identity_graph_from_mol(mol: Any) -> dict[str, Any]:
    _require_rdkit()
    if mol is None:
        raise ValueError("mol is None")
    m = Chem.Mol(mol)
    m.RemoveAllConformers()
    atoms = [a for a in m.GetAtoms() if a.GetAtomicNum() > 1]
    old_to_new = {a.GetIdx(): i for i, a in enumerate(atoms)}
    edge_pairs: list[list[int]] = []
    orders: list[float] = []
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i not in old_to_new or j not in old_to_new:
            continue
        ni, nj = old_to_new[i], old_to_new[j]
        edge_pairs.extend([[ni, nj], [nj, ni]])
        order = float(b.GetBondTypeAsDouble())
        orders.extend([order, order])
    return {
        "lig_atom_atomic_num": [int(a.GetAtomicNum()) for a in atoms],
        "lig_atom_formal_charge": [int(a.GetFormalCharge()) for a in atoms],
        "lig_bond_edge_index": edge_pairs,
        "lig_bond_order": orders,
        "identity_graph_status": "IDENTITY_ONLY_NO_CONFORMER_REQUIRED",
    }


def _atom_signature(atom: Any) -> tuple[int, int, str, str, int, bool]:
    cip = atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else ""
    return (
        int(atom.GetAtomicNum()),
        int(atom.GetFormalCharge()),
        str(atom.GetChiralTag()),
        str(cip),
        int(atom.GetIsotope()),
        bool(atom.GetIsAromatic()),
    )


def _bond_signature(bond: Any, mapping: Mapping[int, int] | None = None) -> tuple[Any, ...]:
    i = int(bond.GetBeginAtomIdx())
    j = int(bond.GetEndAtomIdx())
    if mapping is not None:
        i, j = int(mapping[i]), int(mapping[j])
    a, b = sorted((i, j))
    return (
        a,
        b,
        str(bond.GetBondType()),
        bool(bond.GetIsAromatic()),
        str(bond.GetStereo()),
    )



def _connectivity_normalized_mol(mol: Any):
    rw = Chem.RWMol(Chem.Mol(mol))
    for atom in rw.GetAtoms():
        atom.SetIsAromatic(False)
    for bond in rw.GetBonds():
        bond.SetIsAromatic(False)
        bond.SetBondType(Chem.BondType.SINGLE)
        bond.SetStereo(Chem.BondStereo.STEREONONE)
    out = rw.GetMol()
    out.RemoveAllConformers()
    out.UpdatePropertyCache(strict=False)
    return out


def compare_ligand_chemistry(source_path: str | Path, legacy_path: str | Path) -> dict[str, Any]:
    src_result, src = parse_ligand_identity(source_path)
    leg_result, leg = parse_ligand_identity(legacy_path)
    out: dict[str, Any] = {
        "source_parser_status": src_result.status,
        "legacy_parser_status": leg_result.status,
        "source_strict_ok": src_result.strict_ok,
        "legacy_strict_ok": leg_result.strict_ok,
        "source_atom_count": src_result.atom_count,
        "legacy_atom_count": leg_result.atom_count,
        "source_fragment_count": src_result.fragment_count,
        "legacy_fragment_count": leg_result.fragment_count,
        "source_net_charge": src_result.net_formal_charge,
        "legacy_net_charge": leg_result.net_formal_charge,
        "atom_map_status": "NOT_EVALUATED_PARSE_FAIL",
        "atom_map_count": 0,
        "atom_state_changed": None,
        "bond_connectivity_changed": None,
        "bond_order_changed": None,
        "stereo_changed": None,
        "fragment_changed": src_result.fragment_count != leg_result.fragment_count,
        "charge_changed": src_result.net_formal_charge != leg_result.net_formal_charge,
    }
    if src is None or leg is None:
        return out
    Chem.AssignStereochemistry(src, cleanIt=True, force=True)
    Chem.AssignStereochemistry(leg, cleanIt=True, force=True)
    if src.GetNumAtoms() != leg.GetNumAtoms():
        out["atom_map_status"] = "ATOM_COUNT_MISMATCH"
        return out
    # RDKit returns target atom indices in query atom order.  Querying the
    # legacy molecule with the source molecule therefore gives exactly the
    # source-index -> legacy-index mapping required below.
    matches = leg.GetSubstructMatches(
        src, uniquify=True, useChirality=False, maxMatches=4096
    )
    mapping_status = "UNIQUE_OR_CANONICAL_CHEMISTRY_ISOMORPHISM"
    if not matches:
        reverse_matches = src.GetSubstructMatches(
            leg, uniquify=True, useChirality=False, maxMatches=4096
        )
        if reverse_matches:
            converted = []
            for reverse in reverse_matches:
                inv = [0] * len(reverse)
                for legacy_idx, source_idx in enumerate(reverse):
                    inv[int(source_idx)] = int(legacy_idx)
                converted.append(tuple(inv))
            matches = tuple(converted)
    if not matches:
        src_conn = _connectivity_normalized_mol(src)
        leg_conn = _connectivity_normalized_mol(leg)
        matches = leg_conn.GetSubstructMatches(
            src_conn, uniquify=True, useChirality=False, maxMatches=4096
        )
        if not matches:
            reverse_matches = src_conn.GetSubstructMatches(
                leg_conn, uniquify=True, useChirality=False, maxMatches=4096
            )
            if reverse_matches:
                converted = []
                for reverse in reverse_matches:
                    inv = [0] * len(reverse)
                    for legacy_idx, source_idx in enumerate(reverse):
                        inv[int(source_idx)] = int(legacy_idx)
                    converted.append(tuple(inv))
                matches = tuple(converted)
        if matches:
            mapping_status = "CONNECTIVITY_ISOMORPHISM_BOND_ORDER_IGNORED"
    if not matches:
        src_elements = sorted(int(a.GetAtomicNum()) for a in src.GetAtoms())
        leg_elements = sorted(int(a.GetAtomicNum()) for a in leg.GetAtoms())
        out["atom_map_status"] = (
            "ELEMENT_MULTISET_MATCH_NO_CONNECTIVITY_ISOMORPHISM"
            if src_elements == leg_elements
            else "ELEMENT_MULTISET_MISMATCH"
        )
        out["bond_connectivity_changed"] = src_elements == leg_elements
        return out
    mapping_tuple = min(matches)
    mapping = {src_idx: int(leg_idx) for src_idx, leg_idx in enumerate(mapping_tuple)}
    out["atom_map_status"] = mapping_status
    out["atom_map_count"] = len(matches)
    atom_changed = False
    stereo_changed = False
    for si, li in mapping.items():
        sa, la = src.GetAtomWithIdx(si), leg.GetAtomWithIdx(li)
        ss, ls = _atom_signature(sa), _atom_signature(la)
        if ss[:2] != ls[:2] or ss[4:] != ls[4:]:
            atom_changed = True
        if ss[2:4] != ls[2:4]:
            stereo_changed = True
    src_bonds = {_bond_signature(b, mapping) for b in src.GetBonds()}
    leg_bonds = {_bond_signature(b, None) for b in leg.GetBonds()}
    src_connectivity = {(x[0], x[1]) for x in src_bonds}
    leg_connectivity = {(x[0], x[1]) for x in leg_bonds}
    connectivity_changed = src_connectivity != leg_connectivity
    order_changed = False
    bond_stereo_changed = False
    if not connectivity_changed:
        src_by_pair = {(x[0], x[1]): x[2:] for x in src_bonds}
        leg_by_pair = {(x[0], x[1]): x[2:] for x in leg_bonds}
        for pair in src_connectivity:
            if src_by_pair[pair][:2] != leg_by_pair[pair][:2]:
                order_changed = True
            if src_by_pair[pair][2] != leg_by_pair[pair][2]:
                bond_stereo_changed = True
    out.update(
        {
            "atom_state_changed": atom_changed,
            "bond_connectivity_changed": connectivity_changed,
            "bond_order_changed": order_changed,
            "stereo_changed": bool(stereo_changed or bond_stereo_changed),
        }
    )
    return out
