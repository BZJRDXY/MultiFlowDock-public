from __future__ import annotations

import csv
import json
import math
import os
import platform
import sys
import uuid
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import gemmi
except Exception:  # pragma: no cover - exercised by the server dependency check
    gemmi = None

from rdkit import Chem, rdBase
from rdkit.Chem import rdCIPLabeler

from multiflowdock.data_v2_candidate.apobind_authority_sources import (
    AUTHORITY_SOURCE_MANIFEST_CONTRACT,
)
from multiflowdock.data_v2_candidate.discovery import (
    DiscoveryReason,
    get_dataset_adapter,
)
from multiflowdock.data_v2_candidate.identity import (
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
)
from multiflowdock.data_v2_candidate.selection import load_fixed_sample_manifest

from .aidocking import (
    AuthorityRecord,
    LigandDecisionStatus,
    _artifact_to_raw_mapping_uid,
    _expected_authority_evidence_uid,
    _read_single_sdf_molecule,
    load_authority_manifest,
)


APOBIND_AUTHORITY_COMPILER_CONTRACT = (
    "coflowdock-apobind-official-ccd-authority-compiler-v5-stable-identity"
)
RAW_TO_OFFICIAL_CCD_MAPPING_PROTOCOL = (
    "apobind-raw-heavy-to-official-ccd-atom-map-v3-accurate-cip"
)

STEREO_VALIDATION_PROTOCOL = "official-ccd-vs-raw-3d-accurate-cip-v1"
P05_STEREO_RECOVERY_ACCEPTED_STATUS = "CCD_AND_3D_AGREE_RAW_TAG_UNTRUSTED"


def _ligand_decision_for_closure(closure: Mapping[str, Any]) -> str:
    p0_status = str(closure["p0_status"]).strip()
    p05_status = str(closure["p05_status"]).strip()
    if p0_status == "RECOVERABLE_UNIQUE" and not p05_status:
        return LigandDecisionStatus.CCD_RECOVERED_UNIQUE_OFFICIAL_REVALIDATED.value
    if (
        p0_status == "STEREO_CONFLICT"
        and p05_status == P05_STEREO_RECOVERY_ACCEPTED_STATUS
    ):
        return LigandDecisionStatus.CCD_RECOVERED_STEREO_OFFICIAL_REVALIDATED.value
    raise ValueError(
        "UNSUPPORTED_CLOSURE_RECOVERY_DISPOSITION:"
        f"p0={p0_status}:p05={p05_status or 'EMPTY'}"
    )


class _StereoValidationError(ValueError):
    """Fail-closed stereo result with an explicit scientific disposition."""

    def __init__(self, disposition: str, reason: str) -> None:
        super().__init__(reason)
        if disposition not in {"CONFLICT", "UNRESOLVED"}:
            raise ValueError(f"INVALID_STEREO_DISPOSITION:{disposition}")
        self.disposition = disposition


def _validate_stereo_observation(
    *,
    kind: str,
    identifier: str,
    expected: str,
    observed: str,
) -> None:
    """Classify an expected CCD descriptor against a perceived 3D descriptor.

    Missing perception is not evidence of an opposite configuration.  Both
    outcomes remain fail-closed for publication, but they must be recorded as
    UNRESOLVED versus CONFLICT respectively.
    """

    expected = str(expected).strip().upper()
    observed = str(observed).strip().upper()
    allowed = {"ATOM": {"R", "S"}, "BOND": {"E", "Z"}}
    if kind not in allowed or expected not in allowed[kind]:
        raise ValueError(
            f"CCD_UNSUPPORTED_{kind}_STEREO_ANNOTATION:{expected or 'EMPTY'}"
        )
    if observed == expected:
        return
    prefix = f"OFFICIAL_CCD_{kind}_STEREO"
    if not observed:
        raise _StereoValidationError(
            "UNRESOLVED",
            f"{prefix}_UNRESOLVED:{kind.lower()}={identifier}:"
            f"expected={expected}:observed=UNASSIGNED",
        )
    if observed in allowed[kind]:
        raise _StereoValidationError(
            "CONFLICT",
            f"{prefix}_CONFLICT:{kind.lower()}={identifier}:"
            f"expected={expected}:observed={observed}",
        )
    raise _StereoValidationError(
        "UNRESOLVED",
        f"{prefix}_UNRESOLVED:{kind.lower()}={identifier}:"
        f"expected={expected}:observed={observed}",
    )


@dataclass(frozen=True)
class _EntryLigandConformer:
    entity_id: str
    asym_id: str
    comp_id: str
    auth_asym_id: str
    auth_seq_id: str
    insertion_code: str
    model_num: str
    alt_id: str
    atom_ids: tuple[str, ...]
    elements: tuple[str, ...]
    coordinates: tuple[tuple[float, float, float], ...]
    status: str = "OK"


def _require_gemmi() -> None:
    if gemmi is None:
        raise RuntimeError("gemmi is required for APObind authority compilation")


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_text(
        path,
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )


def _clean_cif_value(value: Any) -> str:
    text = str(value).strip()
    return "" if text in {"", ".", "?"} else text


def _table_rows(block: Any, prefix: str, columns: Sequence[str]) -> list[dict[str, str]]:
    table = block.find(prefix, list(columns))
    return [
        {column: str(row[index]) for index, column in enumerate(columns)}
        for row in table
    ]


def _historical_component_instance(
    value: str,
) -> tuple[str, str, str, str]:
    """Parse the frozen ``COMP:auth_chain:auth_seq:ins`` identity."""

    parts = str(value).strip().split(":")
    if len(parts) != 4 or not all(parts[:3]):
        raise ValueError(f"COMPONENT_INSTANCE_UID_INVALID:{value!r}")
    comp_id, auth_asym_id, auth_seq_id, insertion_code = parts
    insertion_code = _clean_cif_value(insertion_code)
    if insertion_code == "_":
        insertion_code = ""
    return comp_id.upper(), auth_asym_id, auth_seq_id, insertion_code


def _enumerate_historical_entry_conformers(
    path: Path,
    *,
    component_instance_uid: str,
) -> list[_EntryLigandConformer]:
    """Return model/altloc-coherent candidates for one historical instance.

    A PDBx/mmCIF atom-site loop may contain multiple models and alternate
    conformations for the same component atom.  They are distinct coordinate
    candidates, not duplicate chemistry atoms.  Shared blank-altloc rows are
    combined with exactly one nonblank altloc at a time; different nonblank
    altlocs are never mixed atom by atom.
    """

    _require_gemmi()
    expected_comp, expected_chain, expected_seq, expected_ins = (
        _historical_component_instance(component_instance_uid)
    )
    doc = gemmi.cif.read(str(path))
    if len(doc) != 1:
        raise ValueError(f"ENTRY_MMCIF_BLOCK_COUNT_INVALID:{len(doc)}")
    block = doc.sole_block()
    columns = [
        "label_asym_id",
        "label_entity_id",
        "label_comp_id",
        "label_atom_id",
        "type_symbol",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
        "auth_asym_id",
        "auth_seq_id",
        "pdbx_PDB_ins_code",
        "label_alt_id",
        "occupancy",
        "pdbx_PDB_model_num",
    ]
    rows = _table_rows(block, "_atom_site.", columns)
    matched: list[dict[str, Any]] = []
    for ordinal, row in enumerate(rows):
        comp_id = _clean_cif_value(row["label_comp_id"]).upper()
        auth_asym_id = _clean_cif_value(row["auth_asym_id"])
        auth_seq_id = _clean_cif_value(row["auth_seq_id"])
        insertion_code = _clean_cif_value(row["pdbx_PDB_ins_code"])
        if (
            comp_id != expected_comp
            or auth_asym_id != expected_chain
            or auth_seq_id != expected_seq
            or insertion_code != expected_ins
        ):
            continue
        try:
            xyz = tuple(float(row[name]) for name in ("Cartn_x", "Cartn_y", "Cartn_z"))
        except Exception as exc:
            raise ValueError("ENTRY_INSTANCE_COORDINATE_INVALID") from exc
        if not all(math.isfinite(value) for value in xyz):
            raise ValueError("ENTRY_INSTANCE_COORDINATE_NONFINITE")
        occupancy_text = _clean_cif_value(row["occupancy"])
        try:
            occupancy = float(occupancy_text) if occupancy_text else 0.0
        except Exception as exc:
            raise ValueError(f"ENTRY_INSTANCE_OCCUPANCY_INVALID:{occupancy_text!r}") from exc
        matched.append(
            dict(row)
            | {
                "_ordinal": ordinal,
                "_xyz": xyz,
                "_occupancy": occupancy,
                "_alt_id": _clean_cif_value(row["label_alt_id"]),
                "_model_num": _clean_cif_value(row["pdbx_PDB_model_num"]) or "1",
            }
        )
    if not matched:
        raise ValueError(
            "HISTORICAL_ENTRY_INSTANCE_NOT_FOUND:"
            f"comp={expected_comp}:chain={expected_chain}:seq={expected_seq}:"
            f"ins={expected_ins or '_'}"
        )

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in matched:
        key = (
            _clean_cif_value(row["label_entity_id"]),
            _clean_cif_value(row["label_asym_id"]),
            str(row["_model_num"]),
        )
        grouped.setdefault(key, []).append(row)

    conformers: list[_EntryLigandConformer] = []
    errors: list[str] = []
    for (entity_id, asym_id, model_num), group in sorted(grouped.items()):
        alt_ids = sorted({str(row["_alt_id"]) for row in group if row["_alt_id"]})
        candidate_alt_ids = alt_ids or [""]
        atom_order = list(
            dict.fromkeys(_clean_cif_value(row["label_atom_id"]) for row in group)
        )
        if not atom_order or any(not atom_id for atom_id in atom_order):
            errors.append(f"model={model_num}:ATOM_ID_EMPTY")
            continue
        for alt_id in candidate_alt_ids:
            selected: list[dict[str, Any]] = []
            candidate_error = ""
            for atom_id in atom_order:
                atom_rows = [
                    row
                    for row in group
                    if _clean_cif_value(row["label_atom_id"]) == atom_id
                    and str(row["_alt_id"]) in {"", alt_id}
                ]
                specific = [row for row in atom_rows if str(row["_alt_id"]) == alt_id]
                if alt_id and specific:
                    atom_rows = specific
                else:
                    atom_rows = [row for row in atom_rows if not row["_alt_id"]]
                if not atom_rows:
                    candidate_error = f"MISSING_ATOM:{atom_id}"
                    break
                atom_rows.sort(key=lambda row: (-float(row["_occupancy"]), int(row["_ordinal"])))
                if len(atom_rows) > 1:
                    first = atom_rows[0]
                    second = atom_rows[1]
                    if (
                        float(first["_occupancy"]) == float(second["_occupancy"])
                        and tuple(first["_xyz"]) != tuple(second["_xyz"])
                    ):
                        candidate_error = f"ATOM_ID_AMBIGUITY:{atom_id}"
                        break
                selected.append(atom_rows[0])
            if candidate_error:
                errors.append(
                    f"model={model_num}:alt={alt_id or '_'}:{candidate_error}"
                )
                continue
            conformers.append(
                _EntryLigandConformer(
                    entity_id=entity_id,
                    asym_id=asym_id,
                    comp_id=expected_comp,
                    auth_asym_id=expected_chain,
                    auth_seq_id=expected_seq,
                    insertion_code=expected_ins,
                    model_num=model_num,
                    alt_id=alt_id,
                    atom_ids=tuple(
                        _clean_cif_value(row["label_atom_id"]) for row in selected
                    ),
                    elements=tuple(
                        _clean_cif_value(row["type_symbol"]).upper() for row in selected
                    ),
                    coordinates=tuple(tuple(row["_xyz"]) for row in selected),
                )
            )
    if not conformers:
        raise ValueError(
            "HISTORICAL_ENTRY_INSTANCE_HAS_NO_COHERENT_CONFORMER:"
            + "|".join(errors[:8])
        )
    return conformers


def _ccd_block(path: Path, comp_id: str) -> Any:
    _require_gemmi()
    doc = gemmi.cif.read(str(path))
    if len(doc) == 1:
        block = doc.sole_block()
    else:
        block = doc.find_block(comp_id) or doc.find_block(comp_id.upper())
    if block is None:
        raise ValueError(f"CCD_COMPONENT_BLOCK_MISSING:{comp_id}:{path}")
    declared = _clean_cif_value(block.find_value("_chem_comp.id")).upper()
    if declared and declared != comp_id.upper():
        raise ValueError(
            f"CCD_COMPONENT_ID_MISMATCH:expected={comp_id}:actual={declared}"
        )
    return block


def _parse_ccd_component(path: Path, comp_id: str) -> dict[str, Any]:
    """Build the official heavy-atom graph without using CCD ideal coordinates."""

    block = _ccd_block(path, comp_id)
    atom_rows = _table_rows(
        block,
        "_chem_comp_atom.",
        ["atom_id", "type_symbol", "charge", "pdbx_stereo_config"],
    )
    if not atom_rows:
        raise ValueError("CCD_COMPONENT_HAS_NO_ATOMS")
    periodic = Chem.GetPeriodicTable()
    full_atom_ids: list[str] = []
    full_elements: list[str] = []
    full_stereo: list[str] = []
    full_to_heavy: list[int] = []
    heavy_to_full: list[int] = []
    rw = Chem.RWMol()
    heavy_by_atom_id: dict[str, int] = {}
    seen_atom_ids: set[str] = set()
    for full_index, row in enumerate(atom_rows):
        atom_id = _clean_cif_value(row["atom_id"])
        symbol = _clean_cif_value(row["type_symbol"]).title()
        if not atom_id or atom_id in seen_atom_ids:
            raise ValueError(f"CCD_ATOM_ID_EMPTY_OR_DUPLICATE:{atom_id!r}")
        seen_atom_ids.add(atom_id)
        try:
            atomic_number = int(periodic.GetAtomicNumber(symbol))
        except Exception:
            atomic_number = 0
        if atomic_number <= 0:
            raise ValueError(f"CCD_UNKNOWN_ELEMENT:{symbol!r}")
        full_atom_ids.append(atom_id)
        full_elements.append(symbol.upper())
        full_stereo.append(_clean_cif_value(row["pdbx_stereo_config"]).upper())
        if atomic_number == 1:
            full_to_heavy.append(-1)
            continue
        charge_text = _clean_cif_value(row["charge"])
        if not charge_text:
            raise ValueError(f"CCD_FORMAL_CHARGE_MISSING:{atom_id}")
        try:
            formal_charge = int(charge_text)
        except Exception as exc:
            raise ValueError(
                f"CCD_FORMAL_CHARGE_INVALID:{atom_id}:{charge_text!r}"
            ) from exc
        atom = Chem.Atom(atomic_number)
        atom.SetFormalCharge(formal_charge)
        heavy_index = int(rw.AddAtom(atom))
        heavy_by_atom_id[atom_id] = heavy_index
        full_to_heavy.append(heavy_index)
        heavy_to_full.append(full_index)

    bond_rows = _table_rows(
        block,
        "_chem_comp_bond.",
        [
            "atom_id_1",
            "atom_id_2",
            "value_order",
            "pdbx_aromatic_flag",
            "pdbx_stereo_config",
        ],
    )
    order_map = {
        "SING": Chem.BondType.SINGLE,
        "DOUB": Chem.BondType.DOUBLE,
        "TRIP": Chem.BondType.TRIPLE,
        "AROM": Chem.BondType.AROMATIC,
        "DELO": Chem.BondType.ONEANDAHALF,
    }
    bond_stereo: list[dict[str, str]] = []
    seen_bonds: set[tuple[str, str]] = set()
    for row in bond_rows:
        atom_id_1 = _clean_cif_value(row["atom_id_1"])
        atom_id_2 = _clean_cif_value(row["atom_id_2"])
        if atom_id_1 not in seen_atom_ids or atom_id_2 not in seen_atom_ids:
            raise ValueError(
                f"CCD_BOND_REFERENCES_UNKNOWN_ATOM:{atom_id_1}:{atom_id_2}"
            )
        key = tuple(sorted((atom_id_1, atom_id_2)))
        if key in seen_bonds:
            raise ValueError(f"CCD_DUPLICATE_BOND:{atom_id_1}:{atom_id_2}")
        seen_bonds.add(key)
        if atom_id_1 not in heavy_by_atom_id or atom_id_2 not in heavy_by_atom_id:
            continue
        order = _clean_cif_value(row["value_order"]).upper()
        if order not in order_map:
            raise ValueError(f"CCD_UNSUPPORTED_BOND_ORDER:{order!r}")
        begin = heavy_by_atom_id[atom_id_1]
        end = heavy_by_atom_id[atom_id_2]
        rw.AddBond(begin, end, order_map[order])
        bond = rw.GetBondBetweenAtoms(begin, end)
        aromatic = (
            order == "AROM"
            or _clean_cif_value(row["pdbx_aromatic_flag"]).upper() == "Y"
        )
        if aromatic:
            assert bond is not None
            bond.SetIsAromatic(True)
            rw.GetAtomWithIdx(begin).SetIsAromatic(True)
            rw.GetAtomWithIdx(end).SetIsAromatic(True)
        stereo = _clean_cif_value(row["pdbx_stereo_config"]).upper()
        if stereo not in {"", "N"}:
            bond_stereo.append(
                {"atom_id_1": atom_id_1, "atom_id_2": atom_id_2, "stereo": stereo}
            )
    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:
        raise ValueError(f"OFFICIAL_CCD_STRICT_SANITIZE_FAILED:{type(exc).__name__}:{exc}") from exc
    return {
        "mol": mol,
        "full_atom_ids": tuple(full_atom_ids),
        "full_elements": tuple(full_elements),
        "full_stereo": tuple(full_stereo),
        "full_to_heavy": tuple(full_to_heavy),
        "heavy_to_full": tuple(heavy_to_full),
        "bond_stereo": tuple(bond_stereo),
    }


def _raw_heavy_atoms(raw_mol: Chem.Mol) -> tuple[tuple[int, ...], tuple[str, ...]]:
    indices: list[int] = []
    elements: list[str] = []
    for atom in raw_mol.GetAtoms():
        if int(atom.GetAtomicNum()) == 1:
            continue
        indices.append(int(atom.GetIdx()))
        elements.append(str(atom.GetSymbol()).upper())
    if not indices:
        raise ValueError("RAW_LIGAND_HAS_NO_HEAVY_ATOMS")
    return tuple(indices), tuple(elements)


def _unique_perfect_matching(candidates: Sequence[Sequence[int]]) -> tuple[int, ...]:
    if any(not values for values in candidates):
        raise ValueError("RAW_ENTRY_COORDINATE_MAPPING_INCOMPLETE")
    order = sorted(range(len(candidates)), key=lambda index: (len(candidates[index]), index))
    assignment = [-1] * len(candidates)
    used: set[int] = set()
    solutions: list[tuple[int, ...]] = []

    def visit(depth: int) -> None:
        if len(solutions) >= 2:
            return
        if depth == len(order):
            solutions.append(tuple(assignment))
            return
        source_index = order[depth]
        for target_index in sorted(set(int(x) for x in candidates[source_index])):
            if target_index in used:
                continue
            used.add(target_index)
            assignment[source_index] = target_index
            visit(depth + 1)
            assignment[source_index] = -1
            used.remove(target_index)

    visit(0)
    if not solutions:
        raise ValueError("RAW_ENTRY_COORDINATE_MAPPING_HAS_NO_BIJECTION")
    if len(solutions) != 1:
        raise ValueError("RAW_ENTRY_COORDINATE_MAPPING_IS_AMBIGUOUS")
    return solutions[0]


def _map_raw_to_instance(
    *,
    raw_mol: Chem.Mol,
    raw_heavy_indices: Sequence[int],
    raw_elements: Sequence[str],
    instance: Any,
    ccd: Mapping[str, Any],
    coordinate_tolerance: float,
) -> tuple[tuple[int, ...], float]:
    if str(instance.status) != "OK":
        raise ValueError(f"ENTRY_INSTANCE_NOT_USABLE:{instance.status}")
    coordinate_by_atom_id: dict[str, tuple[str, tuple[float, float, float]]] = {}
    for atom_id, element, xyz in zip(
        instance.atom_ids, instance.elements, instance.coordinates
    ):
        element = str(element).upper()
        if element == "H":
            continue
        if atom_id in coordinate_by_atom_id:
            raise ValueError(f"ENTRY_INSTANCE_DUPLICATE_ATOM_ID:{atom_id}")
        coordinate_by_atom_id[str(atom_id)] = (
            element,
            tuple(float(value) for value in xyz),
        )
    heavy_full_indices = tuple(int(x) for x in ccd["heavy_to_full"])
    if len(raw_heavy_indices) != len(heavy_full_indices):
        raise ValueError(
            "RAW_CCD_HEAVY_ATOM_COUNT_MISMATCH:"
            f"raw={len(raw_heavy_indices)}:ccd={len(heavy_full_indices)}"
        )
    entry_coordinates: list[tuple[float, float, float]] = []
    entry_elements: list[str] = []
    for full_index in heavy_full_indices:
        atom_id = str(ccd["full_atom_ids"][full_index])
        if atom_id not in coordinate_by_atom_id:
            raise ValueError(f"ENTRY_INSTANCE_MISSING_CCD_ATOM_ID:{atom_id}")
        element, xyz = coordinate_by_atom_id[atom_id]
        expected_element = str(ccd["full_elements"][full_index]).upper()
        if element != expected_element:
            raise ValueError(
                f"ENTRY_CCD_ELEMENT_MISMATCH:{atom_id}:{element}:{expected_element}"
            )
        entry_elements.append(element)
        entry_coordinates.append(xyz)
    raw_conf = raw_mol.GetConformer()
    candidate_rows: list[list[int]] = []
    distance_rows: list[list[float]] = []
    for raw_source_index, raw_element in zip(raw_heavy_indices, raw_elements):
        raw_position = raw_conf.GetAtomPosition(int(raw_source_index))
        values: list[int] = []
        distances: list[float] = []
        for ccd_heavy_index, (entry_element, xyz) in enumerate(
            zip(entry_elements, entry_coordinates)
        ):
            if raw_element != entry_element:
                continue
            distance = math.sqrt(
                (float(raw_position.x) - xyz[0]) ** 2
                + (float(raw_position.y) - xyz[1]) ** 2
                + (float(raw_position.z) - xyz[2]) ** 2
            )
            if distance <= coordinate_tolerance:
                values.append(ccd_heavy_index)
                distances.append(distance)
        candidate_rows.append(values)
        distance_rows.append(distances)
    raw_to_ccd_heavy = _unique_perfect_matching(candidate_rows)
    squared = []
    for raw_index, mapped_heavy in enumerate(raw_to_ccd_heavy):
        candidates = candidate_rows[raw_index]
        squared.append(distance_rows[raw_index][candidates.index(mapped_heavy)] ** 2)
    return raw_to_ccd_heavy, math.sqrt(sum(squared) / len(squared))


def _normalize_old_mapping(
    payload: Any,
    *,
    raw_atom_count: int,
    raw_heavy_indices: Sequence[int],
) -> tuple[int, ...]:
    if not isinstance(payload, list):
        raise ValueError("HISTORICAL_RAW_TO_CCD_MAPPING_MUST_BE_LIST")
    try:
        values = [int(value) for value in payload]
    except Exception as exc:
        raise ValueError("HISTORICAL_RAW_TO_CCD_MAPPING_HAS_NONINTEGER") from exc
    if len(values) == raw_atom_count:
        normalized = tuple(values[int(index)] for index in raw_heavy_indices)
    elif len(values) == len(raw_heavy_indices):
        normalized = tuple(values)
    else:
        raise ValueError(
            "HISTORICAL_RAW_TO_CCD_MAPPING_LENGTH_MISMATCH:"
            f"mapping={len(values)}:raw={raw_atom_count}:heavy={len(raw_heavy_indices)}"
        )
    if len(set(normalized)) != len(normalized) or any(value < 0 for value in normalized):
        raise ValueError("HISTORICAL_RAW_TO_CCD_MAPPING_NOT_INJECTIVE")
    return normalized


def _entry_id_from_structure_path(path: Path) -> str:
    name = path.name.lower()
    for suffix in (".cif.gz", ".pdb.gz", ".cif", ".pdb"):
        if name.endswith(suffix):
            entry_id = name[: -len(suffix)]
            break
    else:
        raise ValueError(f"HISTORICAL_ENTRY_STRUCTURE_FORMAT_UNSUPPORTED:{path.name}")
    if len(entry_id) != 4 or not entry_id.isalnum():
        raise ValueError(f"HISTORICAL_ENTRY_ID_INVALID:{entry_id!r}")
    return entry_id


def _attach_raw_geometry_and_validate_stereo(
    *,
    ccd: Mapping[str, Any],
    raw_mol: Chem.Mol,
    raw_heavy_indices: Sequence[int],
    raw_to_ccd_heavy: Sequence[int],
) -> tuple[Chem.Mol, dict[str, Any]]:
    target = Chem.RenumberAtoms(ccd["mol"], [int(x) for x in raw_to_ccd_heavy])
    conformer = Chem.Conformer(target.GetNumAtoms())
    raw_conf = raw_mol.GetConformer()
    for artifact_index, raw_source_index in enumerate(raw_heavy_indices):
        position = raw_conf.GetAtomPosition(int(raw_source_index))
        values = (float(position.x), float(position.y), float(position.z))
        if not all(math.isfinite(value) for value in values):
            raise ValueError("RAW_LIGAND_COORDINATE_NONFINITE")
        conformer.SetAtomPosition(artifact_index, values)
    target.RemoveAllConformers()
    target.AddConformer(conformer, assignId=True)
    Chem.SanitizeMol(target)
    if hasattr(Chem, "AssignStereochemistryFrom3D"):
        Chem.AssignStereochemistryFrom3D(target, confId=0, replaceExistingTags=True)
    else:  # pragma: no cover - old RDKit fallback
        Chem.AssignAtomChiralTagsFromStructure(target, confId=0, replaceExistingTags=True)
    # AssignStereochemistry is still useful for normalizing bond stereo flags,
    # but its legacy CIP implementation is only approximate.  Clear those
    # descriptors and use RDKit's accurate CIP labeler for the authority gate.
    Chem.AssignStereochemistry(target, cleanIt=True, force=True)
    for atom in target.GetAtoms():
        if atom.HasProp("_CIPCode"):
            atom.ClearProp("_CIPCode")
    for bond in target.GetBonds():
        if bond.HasProp("_CIPCode"):
            bond.ClearProp("_CIPCode")
    try:
        rdCIPLabeler.AssignCIPLabels(target)
    except Exception as exc:
        raise _StereoValidationError(
            "UNRESOLVED",
            "OFFICIAL_CCD_STEREO_CIP_LABELING_UNRESOLVED:"
            f"{type(exc).__name__}:{exc}",
        ) from exc

    full_to_artifact: dict[int, int] = {}
    atom_expected_n = 0
    atom_evaluated_n = 0
    for artifact_index, ccd_heavy_index in enumerate(raw_to_ccd_heavy):
        full_index = int(ccd["heavy_to_full"][int(ccd_heavy_index)])
        full_to_artifact[full_index] = artifact_index
        annotation = str(ccd["full_stereo"][full_index]).upper()
        if annotation in {"", "N"}:
            continue
        atom_expected_n += 1
        atom = target.GetAtomWithIdx(artifact_index)
        observed = atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else ""
        if observed:
            atom_evaluated_n += 1
        _validate_stereo_observation(
            kind="ATOM",
            identifier=str(ccd["full_atom_ids"][full_index]),
            expected=annotation,
            observed=observed,
        )

    full_index_by_atom_id = {
        str(atom_id): index for index, atom_id in enumerate(ccd["full_atom_ids"])
    }
    bond_expected_n = 0
    bond_evaluated_n = 0
    for item in ccd["bond_stereo"]:
        annotation = str(item["stereo"]).upper()
        bond_expected_n += 1
        full_1 = full_index_by_atom_id[str(item["atom_id_1"])]
        full_2 = full_index_by_atom_id[str(item["atom_id_2"])]
        if full_1 not in full_to_artifact or full_2 not in full_to_artifact:
            continue
        bond = target.GetBondBetweenAtoms(
            full_to_artifact[full_1], full_to_artifact[full_2]
        )
        observed = ""
        if bond is not None and bond.HasProp("_CIPCode"):
            candidate = bond.GetProp("_CIPCode").strip().upper()
            if candidate in {"E", "Z"}:
                observed = candidate
        if not observed and bond is not None:
            stereo = str(bond.GetStereo()).upper()
            if stereo.endswith("E"):
                observed = "E"
            elif stereo.endswith("Z"):
                observed = "Z"
        if observed:
            bond_evaluated_n += 1
        _validate_stereo_observation(
            kind="BOND",
            identifier=f"{item['atom_id_1']}-{item['atom_id_2']}",
            expected=annotation,
            observed=observed,
        )
    return target, {
        "protocol": STEREO_VALIDATION_PROTOCOL,
        "disposition": "PASS",
        "atom_expected_n": atom_expected_n,
        "atom_evaluated_n": atom_evaluated_n,
        "bond_expected_n": bond_expected_n,
        "bond_evaluated_n": bond_evaluated_n,
    }


def _mol_sdf_bytes(mol: Chem.Mol) -> bytes:
    return (Chem.MolToMolBlock(mol) + "\n$$$$\n").encode("utf-8")


def _load_closure(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    required = {
        "sample_id",
        "is_raw_apo",
        "raw_strict_valid",
        "p0_status",
        "p05_status",
        "component_code",
        "component_instance_uid",
        "raw_to_ccd_index_json",
        "structure_path",
        "structure_sha256",
    }
    if not rows:
        raise ValueError("HISTORICAL_CLOSURE_TSV_EMPTY")
    missing = sorted(required - set(rows[0]))
    if missing:
        raise ValueError(f"HISTORICAL_CLOSURE_TSV_MISSING_FIELDS:{missing}")
    by_id: dict[str, dict[str, str]] = {}
    for row_no, row in enumerate(rows, 2):
        sample_id = str(row["sample_id"]).strip()
        if not sample_id or sample_id in by_id:
            raise ValueError(
                f"HISTORICAL_CLOSURE_SAMPLE_ID_EMPTY_OR_DUPLICATE:row={row_no}:"
                f"sample={sample_id!r}"
            )
        by_id[sample_id] = {str(k): str(v) for k, v in row.items()}
    return by_id


def _load_source_bundle(
    root: Path,
    *,
    fixed_manifest_sha256: str,
) -> dict[str, Any]:
    manifest_path = root / "authority_source_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("contract_version") != AUTHORITY_SOURCE_MANIFEST_CONTRACT:
        raise ValueError("AUTHORITY_SOURCE_BUNDLE_CONTRACT_MISMATCH")
    if str(manifest.get("fixed_sample_manifest_sha256", "")) != fixed_manifest_sha256:
        raise ValueError("AUTHORITY_SOURCE_BUNDLE_FIXED_MANIFEST_HASH_MISMATCH")
    components_path = Path(str(manifest["components_cif_gz"])).expanduser().resolve()
    if sha256_file(components_path) != str(manifest["components_cif_gz_sha256"]):
        raise ValueError("AUTHORITY_SOURCE_BUNDLE_COMPONENTS_HASH_MISMATCH")

    entry_index_path = Path(str(manifest["entry_index_tsv"])).expanduser().resolve()
    if sha256_file(entry_index_path) != str(manifest["entry_index_sha256"]):
        raise ValueError("AUTHORITY_SOURCE_BUNDLE_ENTRY_INDEX_HASH_MISMATCH")
    with entry_index_path.open("r", encoding="utf-8", newline="") as handle:
        entry_rows = list(csv.DictReader(handle, delimiter="\t"))
    entries: dict[str, dict[str, str]] = {}
    for row in entry_rows:
        sample_id = str(row["raw_sample_id"])
        if sample_id in entries:
            raise ValueError(f"AUTHORITY_SOURCE_DUPLICATE_SAMPLE:{sample_id}")
        path = Path(str(row["entry_mmcif_path"])).expanduser().resolve()
        if sha256_file(path) != str(row["entry_mmcif_sha256"]):
            raise ValueError(f"AUTHORITY_SOURCE_ENTRY_HASH_MISMATCH:{sample_id}")
        entries[sample_id] = dict(row) | {"entry_mmcif_path": str(path)}
    ccd: dict[str, dict[str, str]] = {}
    for row in manifest.get("ccd_components", []):
        comp_id = str(row["comp_id"]).upper()
        path = (root / str(row["relative_path"])).resolve()
        if sha256_file(path) != str(row["content_sha256"]):
            raise ValueError(f"AUTHORITY_SOURCE_CCD_HASH_MISMATCH:{comp_id}")
        ccd[comp_id] = dict(row) | {"path": str(path)}
    return {
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": sha256_file(manifest_path),
        "components_cif_gz": str(components_path),
        "components_cif_gz_sha256": str(manifest["components_cif_gz_sha256"]),
        "entries": entries,
        "ccd": ccd,
    }


def _compile_one(payload: Mapping[str, Any]) -> dict[str, Any]:
    sample_id = str(payload["sample_id"])
    closure = dict(payload.get("closure", {}))
    ligand_decision_status = ""
    try:
        if str(closure["is_raw_apo"]).strip().lower() not in {"1", "true", "yes"}:
            raise ValueError("CLOSURE_SAMPLE_IS_NOT_RAW_APO")
        if str(closure["raw_strict_valid"]).strip().lower() in {"1", "true", "yes"}:
            raise ValueError("STRICT_VALID_RAW_MUST_NOT_USE_CCD_RECOVERY")
        ligand_decision_status = _ligand_decision_for_closure(closure)
        comp_id = str(closure["component_code"]).strip().upper()
        if not comp_id:
            raise ValueError("CLOSURE_COMPONENT_CODE_EMPTY")
        if not str(closure["component_instance_uid"]).startswith(f"{comp_id}:"):
            raise ValueError("CLOSURE_COMPONENT_INSTANCE_UID_MISMATCH")

        raw_root = Path(str(payload["raw_root"]))
        release = str(payload["release"])
        adapter = get_dataset_adapter("apobind")
        record = adapter.discover_sample(raw_root / sample_id, release=release)
        if record.reason_code != DiscoveryReason.OK.value:
            raise ValueError(f"RAW_DISCOVERY_{record.reason_code}")
        raw_ligand = Path(record.ligand_target_candidate).resolve()
        raw_mol = _read_single_sdf_molecule(raw_ligand, sanitize=False)
        if raw_mol is None or raw_mol.GetNumConformers() != 1:
            raise ValueError("RAW_LIGAND_COORDINATE_PARSE_FAILED")
        try:
            strict = _read_single_sdf_molecule(raw_ligand, sanitize=True)
        except Exception:
            # A strict-invalid RAW ligand is the only legitimate caller of
            # this recovery path.  RDKit versions differ in whether a
            # sanitization failure returns None or raises.
            strict = None
        if strict is not None:
            raise ValueError("STRICT_VALID_RAW_MUST_NOT_USE_CCD_RECOVERY")
        raw_heavy_indices, raw_elements = _raw_heavy_atoms(raw_mol)

        entry = dict(payload["entry"])
        entry_path = Path(str(entry["entry_mmcif_path"]))
        historical_structure = Path(str(closure["structure_path"])).expanduser().resolve()
        historical_sha = str(closure["structure_sha256"]).strip().lower()
        if not historical_structure.is_file():
            raise ValueError("HISTORICAL_ENTRY_STRUCTURE_MISSING")
        if sha256_file(historical_structure) != historical_sha:
            raise ValueError("HISTORICAL_ENTRY_STRUCTURE_HASH_MISMATCH")
        official_entry_sha = sha256_file(entry_path)
        historical_entry_id = _entry_id_from_structure_path(historical_structure)
        official_entry_id = str(entry["pdb_entry_id"]).strip().lower()
        if historical_entry_id != official_entry_id:
            raise ValueError(
                "HISTORICAL_OFFICIAL_ENTRY_ID_MISMATCH:"
                f"historical={historical_entry_id}:official={official_entry_id}"
            )

        ccd_info = dict(payload["ccd"])
        ccd_path = Path(str(ccd_info["path"]))
        ccd = _parse_ccd_component(ccd_path, comp_id)
        instances = _enumerate_historical_entry_conformers(
            entry_path,
            component_instance_uid=str(closure["component_instance_uid"]),
        )
        candidates: list[tuple[Any, tuple[int, ...], float]] = []
        errors: list[str] = []
        for instance in instances:
            try:
                mapping, rmsd = _map_raw_to_instance(
                    raw_mol=raw_mol,
                    raw_heavy_indices=raw_heavy_indices,
                    raw_elements=raw_elements,
                    instance=instance,
                    ccd=ccd,
                    coordinate_tolerance=float(payload["coordinate_tolerance"]),
                )
                candidates.append((instance, mapping, rmsd))
            except Exception as exc:
                errors.append(
                    f"{instance.asym_id}:model={instance.model_num}:"
                    f"alt={instance.alt_id or '_'}:{type(exc).__name__}:{exc}"
                )
        if len(candidates) != 1:
            raise ValueError(
                "OFFICIAL_ENTRY_INSTANCE_NOT_UNIQUE:"
                f"candidate_n={len(candidates)}:errors={'|'.join(errors[:5])}"
            )
        instance, raw_to_ccd_heavy, coordinate_rmsd = candidates[0]
        raw_to_ccd_full = tuple(
            int(ccd["heavy_to_full"][index]) for index in raw_to_ccd_heavy
        )
        old_mapping = _normalize_old_mapping(
            json.loads(str(closure["raw_to_ccd_index_json"])),
            raw_atom_count=raw_mol.GetNumAtoms(),
            raw_heavy_indices=raw_heavy_indices,
        )
        # Historical P0 mapping integers refer to its Boltz-derived CCD
        # representation.  Integer positions are not stable identities across
        # CCD representations (explicit-H presence/order can differ).  Treat
        # them as provenance only; the production mapping above is rebuilt
        # independently from official entry atom identities and coordinates.
        historical_mapping_matches_official_full_index = old_mapping == raw_to_ccd_full
        historical_mapping_matches_official_heavy_index = old_mapping == raw_to_ccd_heavy
        target, stereo_validation = _attach_raw_geometry_and_validate_stereo(
            ccd=ccd,
            raw_mol=raw_mol,
            raw_heavy_indices=raw_heavy_indices,
            raw_to_ccd_heavy=raw_to_ccd_heavy,
        )
        identity = Chem.Mol(target)
        identity.RemoveAllConformers()

        artifact_dir = Path(str(payload["artifacts_root"])) / sample_id
        artifact_dir.mkdir(parents=True, exist_ok=False)
        identity_path = artifact_dir / "ligand_identity.sdf"
        target_path = artifact_dir / "ligand_holo_target.sdf"
        _atomic_write_bytes(identity_path, _mol_sdf_bytes(identity))
        _atomic_write_bytes(target_path, _mol_sdf_bytes(target))
        artifact_to_raw = tuple(int(value) for value in raw_heavy_indices)
        artifact_mapping_uid = _artifact_to_raw_mapping_uid(sample_id, artifact_to_raw)
        raw_to_ccd_mapping_uid = sha256_bytes(
            canonical_json_bytes(
                {
                    "protocol": RAW_TO_OFFICIAL_CCD_MAPPING_PROTOCOL,
                    "raw_sample_id": sample_id,
                    "comp_id": comp_id,
                    "raw_heavy_source_indices": list(raw_heavy_indices),
                    "raw_to_ccd_full_atom_index": list(raw_to_ccd_full),
                    "raw_to_ccd_atom_id": [
                        ccd["full_atom_ids"][index] for index in raw_to_ccd_full
                    ],
                    "historical_component_instance_uid": closure[
                        "component_instance_uid"
                    ],
                    "entry_entity_id": instance.entity_id,
                    "entry_asym_id": instance.asym_id,
                    "entry_model_num": instance.model_num,
                    "entry_alt_id": instance.alt_id,
                    "ccd_component_sha256": sha256_file(ccd_path),
                }
            )
        )
        source_paths = {
            "identity_sdf": str(identity_path.resolve()),
            "raw_ligand_sdf": str(raw_ligand),
            "apo_pdb": str(Path(record.protein_input_candidate).resolve()),
            "holo_pdb": str(Path(record.protein_target_candidate).resolve()),
            "ligand_target_sdf": str(target_path.resolve()),
            "entry_mmcif": str(entry_path.resolve()),
            "ccd_cif": str(ccd_path.resolve()),
        }
        authority = AuthorityRecord(
            raw_sample_id=sample_id,
            component_identity=f"CCD:{comp_id}",
            authority="PDB_ENTRY_MMCIF_PLUS_OFFICIAL_CCD",
            authority_decision_status="PASS",
            authority_evidence_uid="",
            entry_id=str(entry["pdb_entry_id"]).lower(),
            entity_id=str(instance.entity_id),
            asym_id=str(instance.asym_id),
            comp_id=comp_id,
            raw_to_ccd_mapping_uid=raw_to_ccd_mapping_uid,
            artifact_to_raw_atom_json=json.dumps(list(artifact_to_raw), separators=(",", ":")),
            artifact_to_raw_mapping_uid=artifact_mapping_uid,
            ligand_decision_status=ligand_decision_status,
            **source_paths,
        )
        authority_row = {
            key: value
            for key, value in asdict(authority).items()
            if key != "authority_manifest_sha256"
        }
        authority_row["authority_evidence_uid"] = _expected_authority_evidence_uid(
            authority, resolved_paths=source_paths
        )
        return {
            "sample_id": sample_id,
            "status": "PASS",
            "reason": "",
            "authority_row": authority_row,
            "audit": {
                "sample_id": sample_id,
                "status": "PASS",
                "p0_status": closure["p0_status"],
                "p05_status": closure["p05_status"],
                "ligand_decision_status": ligand_decision_status,
                "component_code": comp_id,
                "historical_component_instance_uid": closure["component_instance_uid"],
                "official_entity_id": instance.entity_id,
                "official_asym_id": instance.asym_id,
                "official_model_num": instance.model_num,
                "official_alt_id": instance.alt_id,
                "heavy_atom_count": len(raw_heavy_indices),
                "coordinate_rmsd_angstrom": coordinate_rmsd,
                "historical_mapping_index_domain": (
                    "LEGACY_CCD_REPRESENTATION_POSITION_NOT_STABLE_IDENTITY"
                ),
                "historical_mapping_matches_official_full_index": (
                    historical_mapping_matches_official_full_index
                ),
                "historical_mapping_matches_official_heavy_index": (
                    historical_mapping_matches_official_heavy_index
                ),
                "official_mapping_rebuilt_independently": True,
                "historical_entry_structure_path": str(historical_structure),
                "historical_entry_structure_sha256": historical_sha,
                "historical_entry_id": historical_entry_id,
                "official_entry_id": official_entry_id,
                "historical_entry_bytes_match_official": (
                    historical_sha == official_entry_sha
                ),
                "official_ccd_strict_sanitize": True,
                "official_ccd_stereo_validated": True,
                "stereo_validation_protocol": stereo_validation["protocol"],
                "stereo_disposition": stereo_validation["disposition"],
                "stereo_atom_expected_n": stereo_validation["atom_expected_n"],
                "stereo_atom_evaluated_n": stereo_validation["atom_evaluated_n"],
                "stereo_bond_expected_n": stereo_validation["bond_expected_n"],
                "stereo_bond_evaluated_n": stereo_validation["bond_evaluated_n"],
                "raw_ligand_sha256": sha256_file(raw_ligand),
                "entry_mmcif_sha256": official_entry_sha,
                "ccd_component_sha256": sha256_file(ccd_path),
                "raw_to_ccd_mapping_uid": raw_to_ccd_mapping_uid,
                "artifact_to_raw_mapping_uid": artifact_mapping_uid,
            },
        }
    except Exception as exc:
        stereo_disposition = (
            exc.disposition if isinstance(exc, _StereoValidationError) else ""
        )
        reason = (
            f"ValueError:{exc}"
            if isinstance(exc, _StereoValidationError)
            else f"{type(exc).__name__}:{exc}"
        )
        return {
            "sample_id": sample_id,
            "status": "FAIL",
            "reason": reason,
            "stereo_disposition": stereo_disposition,
            "authority_row": None,
            "audit": {
                "sample_id": sample_id,
                "status": "FAIL",
                "reason": reason,
                "p0_status": str(closure.get("p0_status", "")),
                "p05_status": str(closure.get("p05_status", "")),
                "ligand_decision_status": ligand_decision_status,
                "component_code": str(closure.get("component_code", "")),
                "historical_component_instance_uid": str(
                    closure.get("component_instance_uid", "")
                ),
                "stereo_validation_protocol": STEREO_VALIDATION_PROTOCOL,
                "stereo_disposition": stereo_disposition,
            },
        }


def compile_apobind_authority_manifest(
    *,
    fixed_sample_manifest: str | Path,
    historical_closure_tsv: str | Path,
    raw_root: str | Path,
    authority_source_root: str | Path,
    output_root: str | Path,
    release: str,
    workers: int = 24,
    coordinate_tolerance_angstrom: float = 0.05,
    require_all_pass: bool = True,
) -> dict[str, Any]:
    """Revalidate historical APObind recovery rows against official sources.

    The historical Boltz-derived mapping is treated only as a candidate.  A
    row is publishable when the historical author-side entry identity is
    preserved, exactly one model/whole-altloc coordinate candidate matches
    RAW, the official CCD graph sanitizes, an official atom-identity mapping is
    rebuilt independently, and CCD stereo agrees with RAW 3D. Historical CCD
    integer positions are retained as provenance but are not treated as stable
    atom identities across representations.
    """

    _require_gemmi()
    workers = int(workers)
    if workers < 1 or workers > 24:
        raise ValueError("workers must be in [1, 24]")
    tolerance = float(coordinate_tolerance_angstrom)
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("coordinate_tolerance_angstrom must be finite and > 0")
    fixed_ids, fixed_sha256 = load_fixed_sample_manifest(fixed_sample_manifest)
    closure_path = Path(historical_closure_tsv).expanduser().resolve()
    closure = _load_closure(closure_path)
    source_root = Path(authority_source_root).expanduser().resolve()
    source = _load_source_bundle(source_root, fixed_manifest_sha256=fixed_sha256)
    root = Path(output_root).expanduser().resolve()
    if root.exists():
        raise FileExistsError(f"APOBIND_AUTHORITY_OUTPUT_ALREADY_EXISTS:{root}")
    root.mkdir(parents=True)
    artifacts_root = root / "artifacts"
    artifacts_root.mkdir()

    payloads: list[dict[str, Any]] = []
    for sample_id in fixed_ids:
        if sample_id not in closure:
            raise ValueError(f"FIXED_SAMPLE_MISSING_FROM_HISTORICAL_CLOSURE:{sample_id}")
        if sample_id not in source["entries"]:
            raise ValueError(f"FIXED_SAMPLE_MISSING_FROM_AUTHORITY_SOURCE:{sample_id}")
        comp_id = str(closure[sample_id]["component_code"]).strip().upper()
        if comp_id not in source["ccd"]:
            raise ValueError(f"FIXED_SAMPLE_CCD_COMPONENT_MISSING:{sample_id}:{comp_id}")
        payloads.append(
            {
                "sample_id": sample_id,
                "closure": closure[sample_id],
                "entry": source["entries"][sample_id],
                "ccd": source["ccd"][comp_id],
                "raw_root": str(Path(raw_root).expanduser().resolve()),
                "release": str(release),
                "artifacts_root": str(artifacts_root),
                "coordinate_tolerance": tolerance,
            }
        )

    results: list[dict[str, Any]] = []
    if workers == 1:
        results = [_compile_one(payload) for payload in payloads]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(payloads))) as pool:
            futures = {pool.submit(_compile_one, payload): payload["sample_id"] for payload in payloads}
            for future in as_completed(futures):
                results.append(future.result())
    by_id = {str(result["sample_id"]): result for result in results}
    ordered = [by_id[sample_id] for sample_id in fixed_ids]
    pass_rows = [result["authority_row"] for result in ordered if result["status"] == "PASS"]
    failures = [
        {
            "sample_id": result["sample_id"],
            "reason": result["reason"],
            "stereo_disposition": result.get("stereo_disposition", ""),
            "p0_status": result["audit"].get("p0_status", ""),
            "p05_status": result["audit"].get("p05_status", ""),
            "ligand_decision_status": result["audit"].get(
                "ligand_decision_status", ""
            ),
            "component_code": result["audit"].get("component_code", ""),
            "historical_component_instance_uid": result["audit"].get(
                "historical_component_instance_uid", ""
            ),
        }
        for result in ordered
        if result["status"] != "PASS"
    ]
    stereo_disposition_counts = Counter(
        (
            str(result["audit"].get("stereo_disposition", ""))
            if result["status"] != "PASS"
            else "PASS"
        )
        for result in ordered
    )

    audit_path = root / "authority_revalidation_audit.jsonl"
    failure_path = root / "failures.jsonl"
    _atomic_write_text(
        audit_path,
        "".join(json.dumps(result["audit"], sort_keys=True) + "\n" for result in ordered),
    )
    _atomic_write_text(
        failure_path,
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in failures),
    )
    authority_path = root / "authority_manifest.jsonl"
    publishable = not failures or not bool(require_all_pass)
    if publishable:
        _atomic_write_text(
            authority_path,
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in pass_rows),
        )
        loaded = load_authority_manifest(authority_path)
        if len(loaded) != len(pass_rows):
            raise RuntimeError("AUTHORITY_MANIFEST_POSTWRITE_VALIDATION_COUNT_MISMATCH")

    if not failures:
        run_status = "PASS"
    elif publishable:
        run_status = "PASS_WITH_EXCLUSIONS"
    else:
        run_status = "FAIL"
    summary = {
        "contract_version": APOBIND_AUTHORITY_COMPILER_CONTRACT,
        "status": run_status,
        "fixed_sample_manifest": str(Path(fixed_sample_manifest).expanduser().resolve()),
        "fixed_sample_manifest_sha256": fixed_sha256,
        "historical_closure_tsv": str(closure_path),
        "historical_closure_sha256": sha256_file(closure_path),
        "authority_source_manifest": source["manifest_path"],
        "authority_source_manifest_sha256": source["manifest_sha256"],
        "official_components_cif_gz": source["components_cif_gz"],
        "official_components_cif_gz_sha256": source["components_cif_gz_sha256"],
        "raw_root": str(Path(raw_root).expanduser().resolve()),
        "release": str(release),
        "workers": workers,
        "coordinate_tolerance_angstrom": tolerance,
        "require_all_pass": bool(require_all_pass),
        "n_selected": len(fixed_ids),
        "n_pass": len(pass_rows),
        "n_fail": len(failures),
        "stereo_validation_protocol": STEREO_VALIDATION_PROTOCOL,
        "stereo_disposition_counts": {
            key: stereo_disposition_counts[key]
            for key in sorted(stereo_disposition_counts)
            if key
        },
        "authority_manifest": str(authority_path) if publishable else "",
        "audit_jsonl": str(audit_path),
        "failures_jsonl": str(failure_path),
        "software_versions": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "rdkit": str(rdBase.rdkitVersion),
            "gemmi": str(getattr(gemmi, "__version__", "unknown")),
        },
    }
    _atomic_write_json(root / "summary.json", summary)
    evidence_files = [audit_path, failure_path, root / "summary.json"]
    if publishable:
        evidence_files.append(authority_path)
    evidence_hashes = {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(evidence_files)
    }
    _atomic_write_json(root / "evidence_hashes.json", evidence_hashes)
    _atomic_write_json(
        root / "authority_compiler_manifest.json",
        {
            "contract_version": APOBIND_AUTHORITY_COMPILER_CONTRACT,
            "status": summary["status"],
            "summary_sha256": sha256_file(root / "summary.json"),
            "evidence_hashes_sha256": sha256_file(root / "evidence_hashes.json"),
            "authority_manifest_sha256": (
                sha256_file(authority_path) if publishable else ""
            ),
        },
    )
    return summary
