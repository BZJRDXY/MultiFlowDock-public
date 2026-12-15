from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from typing import Iterable

from multiflowdock.chemistry.protein import AA20, RESNAME_MAP


@dataclass(frozen=True)
class ProteinComponentPolicy:
    """Deterministic AIDocking protein-component publication policy."""

    protocol: str = "protein-polymer-only-first-model-residue-altloc-v1"
    keep_modified_protein_residues: bool = True
    allowed_auxiliary_resnames: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProteinComponentResult:
    protocol: str
    source_record_count: int
    kept_atom_count: int
    kept_residue_count: int
    converted_protein_hetatm_count: int
    kept_auxiliary_atom_count: int
    removed_water_count: int
    removed_nonprotein_hetatm_count: int
    removed_noncoordinate_count: int
    selected_named_altloc_residue_count: int
    selected_model: int
    kept_resnames: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _protein_like_resname(resname: str, *, keep_modified: bool) -> bool:
    value = str(resname).strip().upper()
    if value in AA20:
        return True
    return bool(keep_modified and value in RESNAME_MAP)


def _occupancy(line: str) -> float:
    try:
        value = float(line[54:60]) if len(line) >= 60 else 0.0
    except Exception:
        return 0.0
    return value if isfinite(value) else 0.0


def _coordinate_is_finite(line: str) -> bool:
    try:
        values = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
    except Exception:
        return False
    return all(isfinite(value) for value in values)


def _normalized_atom_line(line: str, *, protein_polymer: bool) -> str:
    work = line.rstrip("\r\n").ljust(80)
    if protein_polymer:
        work = "ATOM  " + work[6:]
    work = work[:16] + " " + work[17:]
    return work.rstrip() + "\n"


def normalize_protein_component(
    source: str | Path,
    *,
    policy: ProteinComponentPolicy | None = None,
) -> tuple[bytes, ProteinComponentResult]:
    """Return a first-model, residue-altloc-consistent protein PDB artifact.

    Default publication keeps ATOM protein residues plus known protein-like
    modified residues encoded as HETATM.  Water and unrelated hetero
    components are removed.  Auxiliary components require an explicit policy
    opt-in and remain HETATM records.
    """

    policy = policy or ProteinComponentPolicy()
    allowed_aux = {
        str(value).strip().upper()
        for value in policy.allowed_auxiliary_resnames
        if str(value).strip()
    }
    source_path = Path(source)
    lines = source_path.read_text(encoding="utf-8", errors="ignore").splitlines()

    records_by_residue: dict[
        tuple[str, str, str, str],
        dict[str, dict[str, tuple[float, int, str, bool, bool]]],
    ] = {}
    source_record_count = 0
    removed_water_count = 0
    removed_nonprotein_hetatm_count = 0
    removed_noncoordinate_count = 0
    converted_protein_hetatm_count = 0
    selected_model = 1
    saw_model = False

    for line_index, line in enumerate(lines):
        if line.startswith("MODEL"):
            if saw_model:
                break
            saw_model = True
            try:
                selected_model = int(line[10:14].strip())
            except Exception:
                selected_model = 1
            continue
        if saw_model and line.startswith("ENDMDL"):
            break
        record_name = line[:6].strip().upper() if len(line) >= 6 else ""
        if record_name not in {"ATOM", "HETATM"}:
            continue
        source_record_count += 1
        if len(line) < 54 or not _coordinate_is_finite(line):
            removed_noncoordinate_count += 1
            continue

        atom_name = line[12:16].strip()
        altloc = line[16].strip()
        resname = line[17:20].strip().upper()
        chain = (line[21:22].strip() or "_")
        resseq = line[22:26].strip()
        icode = (line[26:27].strip() or "_")
        protein_polymer = _protein_like_resname(
            resname,
            keep_modified=policy.keep_modified_protein_residues,
        )
        if record_name == "ATOM" and not protein_polymer:
            raise ValueError(
                "UNSUPPORTED_ATOM_POLYMER_RESNAME_REQUIRES_EXPLICIT_POLICY:"
                f"{source_path}:{resname or '<blank>'}"
            )
        auxiliary = record_name == "HETATM" and resname in allowed_aux
        if not protein_polymer and not auxiliary:
            if resname in {"HOH", "WAT", "DOD"}:
                removed_water_count += 1
            else:
                removed_nonprotein_hetatm_count += 1
            continue
        if record_name == "HETATM" and protein_polymer:
            converted_protein_hetatm_count += 1

        residue_key = (chain, resseq, icode, resname)
        alt_table = records_by_residue.setdefault(residue_key, {}).setdefault(
            altloc, {}
        )
        candidate = (
            _occupancy(line),
            int(line_index),
            line,
            bool(protein_polymer),
            bool(auxiliary and not protein_polymer),
        )
        previous = alt_table.get(atom_name)
        if previous is None or (candidate[0], -candidate[1]) > (
            previous[0],
            -previous[1],
        ):
            alt_table[atom_name] = candidate

    selected_rows: list[tuple[int, str, bool, bool]] = []
    selected_named_altloc_residue_count = 0
    kept_resnames: set[str] = set()
    kept_auxiliary_atom_count = 0
    seen_atom_keys: set[tuple[str, str, str, str]] = set()
    for residue_key, records_by_altloc in records_by_residue.items():
        named = sorted(value for value in records_by_altloc if value)
        selected_altloc = ""
        if named:
            selected_altloc = max(
                named,
                key=lambda value: (
                    sum(item[0] for item in records_by_altloc[value].values()),
                    len(records_by_altloc[value]),
                    1 if value == "A" else 0,
                    tuple(-ord(ch) for ch in value),
                ),
            )
            selected_named_altloc_residue_count += 1
        selected = dict(records_by_altloc.get("", {}))
        if selected_altloc:
            selected.update(records_by_altloc[selected_altloc])
        chain, resseq, icode, resname = residue_key
        kept_resnames.add(resname)
        for atom_name, (_occ, line_index, line, protein_polymer, auxiliary) in selected.items():
            atom_key = (chain, resseq, icode, atom_name)
            if atom_key in seen_atom_keys:
                raise ValueError(
                    f"PROTEIN_COMPONENT_DUPLICATE_ATOM_KEY:{source_path}:{atom_key}"
                )
            seen_atom_keys.add(atom_key)
            kept_auxiliary_atom_count += int(auxiliary)
            selected_rows.append((line_index, line, protein_polymer, auxiliary))

    selected_rows.sort(key=lambda item: item[0])
    if not selected_rows:
        raise ValueError(f"PROTEIN_COMPONENT_HAS_NO_ADMITTED_ATOMS:{source_path}")
    output_lines: list[str] = []
    previous_chain = None
    for _line_index, line, protein_polymer, _auxiliary in selected_rows:
        chain = line[21:22] if len(line) > 21 else " "
        if previous_chain is not None and chain != previous_chain:
            output_lines.append("TER\n")
        output_lines.append(
            _normalized_atom_line(line, protein_polymer=protein_polymer)
        )
        previous_chain = chain
    output_lines.append("END\n")
    result = ProteinComponentResult(
        protocol=policy.protocol,
        source_record_count=int(source_record_count),
        kept_atom_count=len(selected_rows),
        kept_residue_count=len(records_by_residue),
        converted_protein_hetatm_count=int(converted_protein_hetatm_count),
        kept_auxiliary_atom_count=int(kept_auxiliary_atom_count),
        removed_water_count=int(removed_water_count),
        removed_nonprotein_hetatm_count=int(removed_nonprotein_hetatm_count),
        removed_noncoordinate_count=int(removed_noncoordinate_count),
        selected_named_altloc_residue_count=int(selected_named_altloc_residue_count),
        selected_model=int(selected_model),
        kept_resnames=tuple(sorted(kept_resnames)),
    )
    return "".join(output_lines).encode("utf-8"), result


def normalize_two_protein_components(
    sources: Iterable[str | Path],
    *,
    policy: ProteinComponentPolicy | None = None,
) -> list[tuple[bytes, ProteinComponentResult]]:
    return [normalize_protein_component(source, policy=policy) for source in sources]
