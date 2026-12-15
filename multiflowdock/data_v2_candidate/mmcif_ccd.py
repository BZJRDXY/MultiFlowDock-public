from __future__ import annotations

import gzip
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

try:
    import gemmi
except Exception:  # pragma: no cover
    gemmi = None

try:
    from rdkit import Chem
except Exception:  # pragma: no cover
    Chem = None

from .chemistry import read_sdf_first


@dataclass(frozen=True)
class NonPolymerInstance:
    entity_id: str
    asym_id: str
    comp_id: str
    atom_ids: tuple[str, ...]
    elements: tuple[str, ...]
    coordinates: tuple[tuple[float, float, float], ...]
    status: str = "OK"
    duplicate_atom_ids: tuple[str, ...] = ()

    @property
    def instance_uid_payload(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "asym_id": self.asym_id,
            "comp_id": self.comp_id,
            "atom_ids": list(self.atom_ids),
            "status": self.status,
            "duplicate_atom_ids": list(self.duplicate_atom_ids),
        }


def _require() -> None:
    if gemmi is None:
        raise RuntimeError("gemmi is required for PDBx/mmCIF audit")
    if Chem is None:
        raise RuntimeError("RDKit is required for CCD chemistry audit")


def _clean_cif_value(value: str) -> str:
    text = str(value).strip()
    return "" if text in ("", ".", "?") else text


def _table_rows(block: Any, prefix: str, columns: list[str]) -> list[dict[str, str]]:
    table = block.find(prefix, columns)
    rows: list[dict[str, str]] = []
    for row in table:
        rows.append({col: str(row[i]) for i, col in enumerate(columns)})
    return rows


def enumerate_nonpolymer_instances(mmcif_path: str | Path) -> list[NonPolymerInstance]:
    """Enumerate non-polymer instances from authoritative PDBx/mmCIF categories.

    Identity is derived from _entity.type, _pdbx_entity_nonpoly,
    _struct_asym and _atom_site label identifiers. No legacy protein-PDB HETATM
    assumption is used.
    """
    _require()
    doc = gemmi.cif.read(str(mmcif_path))
    block = doc.sole_block()
    entity_type = {
        row["id"]: row["type"].lower()
        for row in _table_rows(block, "_entity.", ["id", "type"])
    }
    entity_comp = {
        row["entity_id"]: row["comp_id"]
        for row in _table_rows(
            block, "_pdbx_entity_nonpoly.", ["entity_id", "comp_id"]
        )
    }
    asym_entity = {
        row["id"]: row["entity_id"]
        for row in _table_rows(block, "_struct_asym.", ["id", "entity_id"])
    }
    atom_rows = _table_rows(
        block,
        "_atom_site.",
        [
            "label_asym_id",
            "label_entity_id",
            "label_comp_id",
            "label_atom_id",
            "type_symbol",
            "Cartn_x",
            "Cartn_y",
            "Cartn_z",
        ],
    )
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    for row in atom_rows:
        asym = _clean_cif_value(row["label_asym_id"])
        entity_id = _clean_cif_value(row["label_entity_id"]) or _clean_cif_value(
            asym_entity.get(asym, "")
        )
        if entity_type.get(entity_id, "") != "non-polymer":
            continue
        expected_comp = _clean_cif_value(entity_comp.get(entity_id, ""))
        comp = _clean_cif_value(row["label_comp_id"]) or expected_comp
        if not asym or not entity_id or not comp:
            continue
        if expected_comp and comp != expected_comp:
            continue
        grouped.setdefault((entity_id, asym, comp), []).append(row)
    out: list[NonPolymerInstance] = []
    for (entity_id, asym, comp), rows in sorted(grouped.items()):
        atom_ids: list[str] = []
        elements: list[str] = []
        coords: list[tuple[float, float, float]] = []
        valid = True
        for row in rows:
            try:
                xyz = (
                    float(row["Cartn_x"]),
                    float(row["Cartn_y"]),
                    float(row["Cartn_z"]),
                )
            except Exception:
                valid = False
                break
            if not all(math.isfinite(x) for x in xyz):
                valid = False
                break
            atom_ids.append(row["label_atom_id"])
            elements.append(row["type_symbol"].upper())
            coords.append(xyz)
        duplicates = tuple(
            sorted({atom_id for atom_id in atom_ids if atom_ids.count(atom_id) > 1})
        )
        if atom_ids:
            status = (
                "COORDINATE_INVALID"
                if not valid
                else "ATOM_ID_AMBIGUITY"
                if duplicates
                else "OK"
            )
            out.append(
                NonPolymerInstance(
                    entity_id=entity_id,
                    asym_id=asym,
                    comp_id=comp,
                    atom_ids=tuple(atom_ids),
                    elements=tuple(elements),
                    coordinates=tuple(coords),
                    status=status,
                    duplicate_atom_ids=duplicates,
                )
            )
    return out


def resolve_ccd_component_path(ccd_root: str | Path, comp_id: str) -> Path | None:
    root = Path(ccd_root)
    if root.is_file():
        return root
    cid = comp_id.upper()
    candidates = [
        root / f"{cid}.cif",
        root / f"{cid}.cif.gz",
        root / f"{cid.lower()}.cif",
        root / f"{cid.lower()}.cif.gz",
        root / cid[0].lower() / f"{cid}.cif",
        root / cid[0].lower() / f"{cid}.cif.gz",
    ]
    hits = []
    seen: set[str] = set()
    for candidate in candidates:
        if not candidate.is_file():
            continue
        # Case-insensitive filesystems can make the upper/lowercase probes
        # resolve to the same physical file. That is one authoritative source,
        # not an ambiguity.
        key = os.path.normcase(str(candidate.resolve()))
        if key not in seen:
            seen.add(key)
            hits.append(candidate)
    return hits[0] if len(hits) == 1 else None


def _ccd_block(path: Path, comp_id: str):
    doc = gemmi.cif.read(str(path))
    if len(doc) == 1:
        return doc.sole_block()
    block = doc.find_block(comp_id)
    if block is None:
        block = doc.find_block(comp_id.upper())
    if block is None:
        raise KeyError(f"CCD block not found comp_id={comp_id} path={path}")
    return block


def ccd_heavy_mol_and_atom_ids(ccd_path: str | Path, comp_id: str):
    _require()
    block = _ccd_block(Path(ccd_path), comp_id)
    atom_rows = _table_rows(
        block,
        "_chem_comp_atom.",
        ["atom_id", "type_symbol", "charge", "pdbx_stereo_config"],
    )
    bond_rows = _table_rows(
        block,
        "_chem_comp_bond.",
        ["atom_id_1", "atom_id_2", "value_order", "pdbx_aromatic_flag", "pdbx_stereo_config"],
    )
    rw = Chem.RWMol()
    atom_index: dict[str, int] = {}
    heavy_atom_ids: list[str] = []
    ccd_atom_stereo: dict[str, str] = {}
    unsupported: list[str] = []
    pt = Chem.GetPeriodicTable()
    for row in atom_rows:
        symbol = row["type_symbol"].strip().title()
        if symbol.upper() == "H":
            continue
        try:
            atomic_num = int(pt.GetAtomicNumber(symbol))
        except Exception:
            atomic_num = 0
        if atomic_num <= 0:
            unsupported.append(f"UNKNOWN_ELEMENT:{symbol}")
            continue
        atom = Chem.Atom(atomic_num)
        try:
            atom.SetFormalCharge(int(row["charge"]))
        except Exception:
            atom.SetFormalCharge(0)
        # Preserve CCD stereo annotation as audit metadata only.  Converting
        # CCD R/S labels into RDKit CW/CCW tags requires a frozen neighbour-
        # ordering contract and belongs to the ligand-chemistry workstream.
        # This data-workflow candidate must not invent that contract.
        atom_id = row["atom_id"]
        stereo_annotation = row["pdbx_stereo_config"].upper()
        if stereo_annotation not in ("", ".", "?", "N"):
            ccd_atom_stereo[atom_id] = stereo_annotation
        idx = rw.AddAtom(atom)
        atom_index[atom_id] = idx
        heavy_atom_ids.append(atom_id)
    order_map = {
        "SING": Chem.BondType.SINGLE,
        "DOUB": Chem.BondType.DOUBLE,
        "TRIP": Chem.BondType.TRIPLE,
        "AROM": Chem.BondType.AROMATIC,
    }
    for row in bond_rows:
        a1, a2 = row["atom_id_1"], row["atom_id_2"]
        if a1 not in atom_index or a2 not in atom_index:
            continue
        code = row["value_order"].upper()
        btype = order_map.get(code)
        if btype is None:
            unsupported.append(f"UNSUPPORTED_BOND_ORDER:{code}")
            btype = Chem.BondType.UNSPECIFIED
        rw.AddBond(atom_index[a1], atom_index[a2], btype)
        b = rw.GetBondBetweenAtoms(atom_index[a1], atom_index[a2])
        if b is not None and row["pdbx_aromatic_flag"].upper() == "Y":
            b.SetIsAromatic(True)
            rw.GetAtomWithIdx(atom_index[a1]).SetIsAromatic(True)
            rw.GetAtomWithIdx(atom_index[a2]).SetIsAromatic(True)
    mol = rw.GetMol()
    strict_ok = True
    error = ""
    try:
        Chem.SanitizeMol(mol)
    except Exception as e:
        strict_ok = False
        error = f"{type(e).__name__}:{e}"
    return mol, heavy_atom_ids, {
        "strict_ok": strict_ok,
        "unsupported": unsupported,
        "error": error,
        "ccd_atom_stereo_annotations": ccd_atom_stereo,
        "stereo_interpretation_status": "UNRESOLVED_OWNED_BY_LIGAND_CHEMISTRY_WORKSTREAM",
    }


def _kabsch_rmsd(mobile: np.ndarray, target: np.ndarray) -> float:
    if mobile.shape != target.shape or mobile.ndim != 2 or mobile.shape[0] < 1:
        return float("inf")
    cm, ct = mobile.mean(axis=0), target.mean(axis=0)
    x, y = mobile - cm, target - ct
    h = x.T @ y
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1
        r = vt.T @ u.T
    aligned = x @ r.T + ct
    return float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=1))))


def audit_ccd_recovery_feasibility(
    *,
    raw_ligand_sdf: str | Path,
    entry_mmcif: str | Path | None,
    ccd_root: str | Path | None,
) -> dict[str, Any]:
    missing_sources: list[str] = []
    raw_path = Path(raw_ligand_sdf) if str(raw_ligand_sdf) else None
    if raw_path is None or not raw_path.is_file():
        missing_sources.append("RAW_LIGAND_SDF")
    if entry_mmcif is None or not Path(entry_mmcif).is_file():
        missing_sources.append("AUTHORITATIVE_ENTRY_MMCIF")
    if ccd_root is None or not Path(ccd_root).exists():
        missing_sources.append("AUTHORITATIVE_CCD_MMCIF")
    if missing_sources:
        return {
            "status": "NOT_EVALUATED_MISSING_SOURCE",
            "missing_source": ";".join(missing_sources),
            "missing_sources": missing_sources,
            "candidate_count": 0,
            "examples": [],
        }
    source = None
    for sanitize in (True, False):
        try:
            source = read_sdf_first(raw_ligand_sdf, sanitize=sanitize, remove_hs=False)
        except Exception:
            source = None
        if source is not None:
            break
    if source is None or source.GetNumConformers() == 0:
        return {
            "status": "RAW_LIGAND_PARSE_OR_COORDINATE_FAIL",
            "missing_source": "",
            "missing_sources": [],
            "candidate_count": 0,
            "examples": [],
            "error": "",
        }
    try:
        instances = enumerate_nonpolymer_instances(entry_mmcif)
    except Exception as exc:
        return {
            "status": "AUTHORITATIVE_ENTRY_MMCIF_PARSE_FAIL",
            "missing_source": "",
            "missing_sources": [],
            "candidate_count": 0,
            "examples": [],
            "error": (f"{type(exc).__name__}:{exc}")[:500],
        }
    if not instances:
        return {
            "status": "NO_AUTHORITATIVE_NONPOLYMER_INSTANCE",
            "missing_source": "",
            "missing_sources": [],
            "candidate_count": 0,
            "examples": [],
            "error": "",
        }
    source_conf = source.GetConformer()
    candidates: list[dict[str, Any]] = []
    for inst in instances:
        if inst.status != "OK":
            candidates.append(
                {
                    "comp_id": inst.comp_id,
                    "entity_id": inst.entity_id,
                    "asym_id": inst.asym_id,
                    "status": f"AUTHORITATIVE_INSTANCE_{inst.status}",
                    "duplicate_atom_ids": list(inst.duplicate_atom_ids),
                }
            )
            continue
        ccd_path = resolve_ccd_component_path(ccd_root, inst.comp_id)
        if ccd_path is None:
            candidates.append(
                {
                    "comp_id": inst.comp_id,
                    "asym_id": inst.asym_id,
                    "status": "CCD_COMPONENT_MISSING_OR_AMBIGUOUS",
                }
            )
            continue
        try:
            ccd_mol, atom_ids, ccd_meta = ccd_heavy_mol_and_atom_ids(ccd_path, inst.comp_id)
        except Exception as e:
            candidates.append(
                {
                    "comp_id": inst.comp_id,
                    "asym_id": inst.asym_id,
                    "status": "CCD_PARSE_FAIL",
                    "error": (f"{type(e).__name__}:{e}")[:500],
                }
            )
            continue
        coord_by_name = {
            aid: np.asarray(xyz, dtype=np.float64)
            for aid, elem, xyz in zip(inst.atom_ids, inst.elements, inst.coordinates)
            if str(elem).upper() != "H"
        }
        if any(aid not in coord_by_name for aid in atom_ids):
            candidates.append(
                {
                    "comp_id": inst.comp_id,
                    "asym_id": inst.asym_id,
                    "status": "MMCIF_INSTANCE_ATOM_NAME_MISMATCH",
                }
            )
            continue
        matches = source.GetSubstructMatches(
            ccd_mol, uniquify=True, useChirality=False, maxMatches=4096
        )
        if not matches:
            candidates.append(
                {
                    "comp_id": inst.comp_id,
                    "asym_id": inst.asym_id,
                    "status": "NO_CHEMISTRY_ISOMORPHISM",
                    "ccd_strict_ok": ccd_meta["strict_ok"],
                }
            )
            continue
        target_xyz = np.stack([coord_by_name[aid] for aid in atom_ids], axis=0)
        best = float("inf")
        for match in matches:
            mobile = np.stack(
                [
                    np.asarray(source_conf.GetAtomPosition(int(src_idx)), dtype=np.float64)
                    for src_idx in match
                ],
                axis=0,
            )
            best = min(best, _kabsch_rmsd(mobile, target_xyz))
        candidates.append(
            {
                "comp_id": inst.comp_id,
                "entity_id": inst.entity_id,
                "asym_id": inst.asym_id,
                "status": "CHEMISTRY_AND_COORDINATE_CANDIDATE",
                "best_rmsd": best,
                "atom_map_count": len(matches),
                "ccd_strict_ok": ccd_meta["strict_ok"],
                "ccd_unsupported": ccd_meta["unsupported"],
            }
        )
    successful = [
        x
        for x in candidates
        if x.get("status") == "CHEMISTRY_AND_COORDINATE_CANDIDATE"
        and math.isfinite(float(x.get("best_rmsd", float("inf"))))
    ]
    if len(successful) == 1:
        status = "RECOVERABLE_CANDIDATE_UNIQUE"
    elif len(successful) > 1:
        status = "AMBIGUOUS_RECOVERY_CANDIDATES"
    else:
        status = "NO_RECOVERY_CANDIDATE"
    return {
        "status": status,
        "missing_source": "",
        "missing_sources": [],
        "candidate_count": len(successful),
        "examples": candidates[:5],
        "error": "",
    }

