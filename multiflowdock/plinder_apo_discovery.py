"""Read-only PLINDER experimental-apo candidate discovery for PDBbind targets.

The module deliberately stops at candidate discovery.  A PLINDER PDB-entry hit or
apo link is not promoted to a validated apo--holo benchmark pair.  Author-chain
evidence may narrow systems, but exact ligand/receptor instances, pocket
completeness, and pocket occupancy remain downstream validation responsibilities.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


PDB_ID_RE = re.compile(r"^[0-9][A-Za-z0-9]{3}$")
APO_LINK_ID_RE = re.compile(r"^(?P<pdb_id>[0-9][A-Za-z0-9]{3})_(?P<chain_id>.+)$")

# These names are documented for PLINDER 2024-06/v2.  No undocumented aliases
# are substituted when a required field is absent.
ANNOTATION_REQUIRED_COLUMNS = ("entry_pdb_id", "system_id")
ANNOTATION_OPTIONAL_COLUMNS = (
    "entry_resolution",
    "entry_determination_method",
    "system_biounit_id",
    "system_id_no_biounit",
    "system_type",
    "system_num_protein_chains",
    "system_num_ligand_chains",
    "system_proper_num_ligand_chains",
    "system_proper_unique_ccd_codes",
    "system_ligand_has_cofactor",
    "system_ligand_has_artifact",
    "system_ligand_has_covalent",
    # PLINDER exposes author/asym/entity chain namespaces explicitly.  Author
    # protein chains can be compared with PDBbind PDB chain labels; parsed
    # system-id tokens alone cannot.
    "system_protein_chains_asym_id",
    "system_protein_chains_auth_id",
    "system_protein_chains_entity_id",
    "system_ligand_chains_asym_id",
    "system_ligand_chains_auth_id",
    "system_ligand_chains_entity_id",
    # These are official PLINDER small-molecule field names.  They are only
    # consumed when the *actual annotation-table schema* contains them.
    "ligand_rdkit_canonical_smiles",
    "ligand_smiles",
    "ligand_resolved_smiles",
    "ligand_ccd_code",
    "ligand_unique_ccd_code",
    "ligand_id",
    "inchikeys",
)

APO_LINK_REQUIRED_COLUMNS = ("reference_system_id", "id")
APO_LINK_OPTIONAL_COLUMNS = (
    "kind",
    "target_id",
    "pocket_fident",
    "pocket_lddt",
    "protein_fident_qcov_weighted_sum",
    "protein_fident_weighted_sum",
    "protein_lddt_weighted_sum",
    "sort_score",
    "receptor_file",
    "ligand_files",
    "num_reference_ligands",
    "num_model_ligands",
    "num_reference_proteins",
    "num_model_proteins",
    "fraction_reference_ligands_mapped",
    "fraction_model_ligands_mapped",
    "lddt_pli_ave",
    "lddt_pli_wave",
    "bisy_rmsd_ave",
    "bisy_rmsd_wave",
    "lddt_lp_ave",
    "lddt_lp_wave",
)

STRONG_CHEMISTRY_FIELDS = (
    "ligand_rdkit_canonical_smiles",
    "inchikeys",
)


def select_link_optional_columns(schema_columns: Sequence[str]) -> list[str]:
    """Select actual apo-link metadata/metrics without renaming or rescaling them.

    Exact documented fields are included first.  Additional columns are retained
    only by transparent name families used by PLINDER similarity/link tables; the
    original column names and raw values are emitted unchanged.
    """
    selected = [name for name in APO_LINK_OPTIONAL_COLUMNS if name in schema_columns]
    metric_tokens = (
        "fident",
        "qcov",
        "lddt",
        "rmsd",
        "fraction_",
        "sort_score",
        "resolution",
        "protein_mapping",
        "mapping",
    )
    for name in schema_columns:
        lower = name.lower()
        if name in APO_LINK_REQUIRED_COLUMNS or name in selected:
            continue
        if any(token in lower for token in metric_tokens):
            selected.append(name)
    return selected


class ParquetDependencyError(RuntimeError):
    pass


class ParquetSchemaError(ValueError):
    pass


@dataclass(frozen=True)
class TargetIdInventory:
    valid_records: tuple[str, ...]
    unique_ids: tuple[str, ...]
    duplicate_counts: dict[str, int]
    invalid_records: tuple[dict[str, Any], ...]

    @property
    def raw_valid_record_n(self) -> int:
        return len(self.valid_records)

    @property
    def unique_target_n(self) -> int:
        return len(self.unique_ids)

    @property
    def duplicate_record_n(self) -> int:
        return self.raw_valid_record_n - self.unique_target_n


@dataclass(frozen=True)
class ParsedSystemId:
    system_id: str
    parse_ok: bool
    pdb_id: str | None
    assembly_id: str | None
    receptor_chain_tokens: tuple[str, ...]
    ligand_chain_tokens: tuple[str, ...]
    reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "system_id": self.system_id,
            "parse_ok": self.parse_ok,
            "pdb_id": self.pdb_id,
            "assembly_id": self.assembly_id,
            "receptor_chain_tokens": list(self.receptor_chain_tokens),
            "ligand_chain_tokens": list(self.ligand_chain_tokens),
            "chain_namespace_note": (
                "PLINDER biological-assembly chain tokens; not assumed to equal "
                "RCSB author-chain IDs."
            ),
            "reason": self.reason,
        }


def normalize_pdb_id(value: object) -> str | None:
    text = str(value).strip() if value is not None else ""
    if not PDB_ID_RE.fullmatch(text):
        return None
    return text.lower()


def load_target_ids(path: str | Path) -> TargetIdInventory:
    path = Path(path)
    valid: list[str] = []
    invalid: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        # Inline comments are accepted only after the identifier token.
        content = stripped.split("#", 1)[0].strip()
        pdb_id = normalize_pdb_id(content)
        if pdb_id is None:
            invalid.append(
                {
                    "line_number": line_number,
                    "raw": raw_line,
                    "reason": "INVALID_PDB_ID_EXPECTED_FOUR_ALNUM_FIRST_DIGIT",
                }
            )
            continue
        valid.append(pdb_id)
    if not valid:
        raise ValueError(f"TARGET_ID_LIST_HAS_NO_VALID_IDS:{path}")
    counts = Counter(valid)
    unique_ids = tuple(dict.fromkeys(valid))
    duplicates = {pdb_id: count for pdb_id, count in counts.items() if count > 1}
    return TargetIdInventory(
        valid_records=tuple(valid),
        unique_ids=unique_ids,
        duplicate_counts=dict(sorted(duplicates.items())),
        invalid_records=tuple(invalid),
    )


def parse_plinder_system_id(system_id: object) -> ParsedSystemId:
    raw = str(system_id).strip()
    parts = raw.split("__")
    if len(parts) != 4:
        return ParsedSystemId(raw, False, None, None, (), (), "EXPECTED_FOUR_DOUBLE_UNDERSCORE_FIELDS")
    pdb_id = normalize_pdb_id(parts[0])
    if pdb_id is None:
        return ParsedSystemId(raw, False, None, parts[1] or None, (), (), "INVALID_PDB_PREFIX")
    receptor = tuple(token for token in parts[2].split("_") if token)
    ligand = tuple(token for token in parts[3].split("_") if token)
    if not receptor or not ligand:
        return ParsedSystemId(raw, False, pdb_id, parts[1] or None, receptor, ligand, "EMPTY_RECEPTOR_OR_LIGAND_TOKEN")
    return ParsedSystemId(raw, True, pdb_id, parts[1] or None, receptor, ligand)


def parse_apo_link_id(value: object, target_id: object | None = None) -> dict[str, Any]:
    raw = str(value).strip() if value is not None else ""
    match = APO_LINK_ID_RE.fullmatch(raw)
    if match is None:
        return {
            "parse_ok": False,
            "raw_id": raw,
            "apo_pdb_id": None,
            "apo_chain_id": None,
            "target_id_consistent": None,
            "reason": "EXPECTED_PDBID_UNDERSCORE_CHAIN",
        }
    pdb_id = normalize_pdb_id(match.group("pdb_id"))
    chain_id = match.group("chain_id").strip()
    if pdb_id is None or not chain_id:
        return {
            "parse_ok": False,
            "raw_id": raw,
            "apo_pdb_id": pdb_id,
            "apo_chain_id": chain_id or None,
            "target_id_consistent": None,
            "reason": "INVALID_PDB_OR_EMPTY_CHAIN",
        }
    target_norm = normalize_pdb_id(target_id) if target_id is not None else None
    consistent = target_norm == pdb_id if target_norm is not None else None
    return {
        "parse_ok": True,
        "raw_id": raw,
        "apo_pdb_id": pdb_id,
        "apo_chain_id": chain_id,
        "target_id_consistent": consistent,
        "reason": None if consistent is not False else "TARGET_ID_DISAGREES_WITH_LINK_ID",
    }


def _related_columns(columns: Sequence[str], kind: str) -> list[str]:
    if kind == "annotation":
        tokens = ("pdb", "system", "entry", "ligand", "chain", "assembly", "biounit")
    else:
        tokens = ("reference", "target", "pocket", "protein", "id", "score", "ligand")
    return sorted(name for name in columns if any(token in name.lower() for token in tokens))[:80]


def validate_schema(
    *, path: str | Path, columns: Sequence[str], required: Sequence[str], kind: str
) -> None:
    missing = [name for name in required if name not in columns]
    if not missing:
        return
    related = _related_columns(columns, kind)
    raise ParquetSchemaError(
        "PARQUET_SCHEMA_MISSING_REQUIRED_COLUMNS:"
        f"file={Path(path)}:missing={missing}:related_available={related}"
    )


def _import_pyarrow_dataset():
    try:
        import pyarrow.dataset as ds  # type: ignore
    except ImportError as error:
        raise ParquetDependencyError(
            "PYARROW_REQUIRED_FOR_PLINDER_PARQUET: install pyarrow in the project "
            "environment (for example: python -m pip install pyarrow). The tool does "
            "not install dependencies automatically."
        ) from error
    return ds


def parquet_schema_names(path: str | Path) -> tuple[str, ...]:
    ds = _import_pyarrow_dataset()
    dataset = ds.dataset(str(Path(path)), format="parquet")
    return tuple(dataset.schema.names)


def read_filtered_parquet(
    path: str | Path,
    *,
    columns: Sequence[str],
    filter_column: str,
    filter_values: Sequence[str],
) -> list[dict[str, Any]]:
    ds = _import_pyarrow_dataset()
    dataset = ds.dataset(str(Path(path)), format="parquet")
    values = list(dict.fromkeys(str(v) for v in filter_values))
    if not values:
        return []
    table = dataset.to_table(
        columns=list(columns),
        filter=ds.field(filter_column).isin(values),
    )
    return [dict(row) for row in table.to_pylist()]


def _file_candidates(sample_dir: Path, pdb_id: str) -> dict[str, list[Path]]:
    files = [p for p in sample_dir.iterdir() if p.is_file()]
    ligand = sorted(
        p
        for p in files
        if p.suffix.lower() in {".sdf", ".mol2"} and "ligand" in p.name.lower()
    )
    exact = [
        p
        for p in ligand
        if p.name.lower() in {f"{pdb_id}_ligand.sdf", f"{pdb_id}_ligand.mol2"}
    ]
    if exact:
        # Preserve every source, but put exact conventional names first.
        ordered_ligand = exact + [p for p in ligand if p not in exact]
    else:
        ordered_ligand = ligand
    protein = sorted(
        p for p in files if p.suffix.lower() == ".pdb" and "protein" in p.name.lower()
    )
    return {"ligand": ordered_ligand, "protein": protein}


def locate_pdbbind_sample_dirs(
    pdbbind_root: str | Path, target_ids: Sequence[str]
) -> tuple[dict[str, list[Path]], dict[str, Any]]:
    root = Path(pdbbind_root)
    if not root.is_dir():
        raise FileNotFoundError(f"PDBBIND_ROOT_NOT_DIRECTORY:{root}")
    target_set = {normalize_pdb_id(x) for x in target_ids}
    target_set.discard(None)
    found: dict[str, list[Path]] = defaultdict(list)

    # First inspect root and one directory level, which covers common PDBbind
    # layouts without presuming any particular set/refined-set names.
    first_level: list[Path] = []
    try:
        first_level = [p for p in root.iterdir() if p.is_dir() and not p.is_symlink()]
    except OSError:
        first_level = []
    for candidate in first_level:
        cid = normalize_pdb_id(candidate.name)
        if cid in target_set:
            found[cid].append(candidate)
    for parent in first_level:
        if normalize_pdb_id(parent.name) in target_set:
            continue
        try:
            children = [p for p in parent.iterdir() if p.is_dir() and not p.is_symlink()]
        except OSError:
            continue
        for child in children:
            cid = normalize_pdb_id(child.name)
            if cid in target_set:
                found[cid].append(child)

    unresolved = set(target_set) - set(found)
    fallback_walk_used = False
    if unresolved:
        fallback_walk_used = True
        for current, directory_names, _ in os.walk(root, followlinks=False):
            current_path = Path(current)
            keep: list[str] = []
            for name in directory_names:
                sample = current_path / name
                if sample.is_symlink():
                    continue
                cid = normalize_pdb_id(name)
                if cid in unresolved:
                    found[cid].append(sample)
                    # A PDBbind sample directory should not contain another target.
                    continue
                keep.append(name)
            directory_names[:] = keep

    normalized: dict[str, list[Path]] = {}
    for pdb_id in sorted(target_set):
        unique = sorted({p.resolve() for p in found.get(pdb_id, [])}, key=str)
        normalized[pdb_id] = unique
    return normalized, {
        "pdbbind_root": str(root.resolve()),
        "fallback_recursive_walk_used": fallback_walk_used,
        "targets_with_sample_dir_n": sum(bool(v) for v in normalized.values()),
        "targets_with_multiple_sample_dirs_n": sum(len(v) > 1 for v in normalized.values()),
    }


def _extract_ccd_hints_from_text(text: str) -> set[str]:
    hints: set[str] = set()
    for token in re.split(r"[^A-Za-z0-9]+", text.strip()):
        if 1 <= len(token) <= 3 and token.isalnum():
            hints.add(token.upper())
    return hints


def _rdkit_ligand_record(path: Path) -> dict[str, Any]:
    try:
        from rdkit import Chem  # type: ignore
    except ImportError:
        return {
            "path": str(path),
            "read_status": "RDKIT_NOT_AVAILABLE",
            "canonical_isomeric_smiles": None,
            "canonical_nonisomeric_smiles": None,
            "inchikey": None,
            "heavy_atom_count": None,
            "ccd_hints": [],
            "coordinates": None,
        }

    mol = None
    if path.suffix.lower() == ".sdf":
        supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)
        mols = [m for m in supplier if m is not None]
        if len(mols) == 1:
            mol = mols[0]
        elif len(mols) > 1:
            return {
                "path": str(path),
                "read_status": f"AMBIGUOUS_MULTIPLE_MOLECULES:{len(mols)}",
                "canonical_isomeric_smiles": None,
                "canonical_nonisomeric_smiles": None,
                "inchikey": None,
                "heavy_atom_count": None,
                "ccd_hints": [],
                "coordinates": None,
            }
    elif path.suffix.lower() == ".mol2":
        mol = Chem.MolFromMol2File(str(path), removeHs=False, sanitize=True)
    if mol is None:
        return {
            "path": str(path),
            "read_status": "RDKIT_READ_FAILED",
            "canonical_isomeric_smiles": None,
            "canonical_nonisomeric_smiles": None,
            "inchikey": None,
            "heavy_atom_count": None,
            "ccd_hints": [],
            "coordinates": None,
        }
    mol_no_h = Chem.RemoveHs(mol)
    iso = Chem.MolToSmiles(mol_no_h, canonical=True, isomericSmiles=True)
    noniso = Chem.MolToSmiles(mol_no_h, canonical=True, isomericSmiles=False)
    try:
        inchikey = Chem.MolToInchiKey(mol_no_h)
    except Exception:
        inchikey = None
    hints: set[str] = set()
    if mol.HasProp("_Name"):
        hints |= _extract_ccd_hints_from_text(mol.GetProp("_Name"))
    for prop in mol.GetPropNames():
        if any(key in prop.lower() for key in ("ccd", "resname", "het", "ligand")):
            try:
                hints |= _extract_ccd_hints_from_text(mol.GetProp(prop))
            except Exception:
                pass
    coords: list[list[float]] | None = None
    if mol.GetNumConformers() > 0:
        conf = mol.GetConformer()
        coords = []
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() <= 1:
                continue
            pos = conf.GetAtomPosition(atom.GetIdx())
            coords.append([float(pos.x), float(pos.y), float(pos.z)])
    return {
        "path": str(path),
        "read_status": "OK",
        "canonical_isomeric_smiles": iso,
        "canonical_nonisomeric_smiles": noniso,
        "inchikey": inchikey,
        "heavy_atom_count": int(mol_no_h.GetNumHeavyAtoms()),
        "ccd_hints": sorted(hints),
        "coordinates": coords,
    }


def _contact_chains(protein_pdb: Path, ligand_coordinates: Sequence[Sequence[float]], cutoff: float = 6.0) -> list[str]:
    if not ligand_coordinates:
        return []
    cutoff2 = cutoff * cutoff
    ligand = [(float(x), float(y), float(z)) for x, y, z in ligand_coordinates]
    chains: set[str] = set()
    with protein_pdb.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.startswith("ATOM  ") or len(line) < 54:
                continue
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            chain = line[21:22].strip() or "<blank>"
            for lx, ly, lz in ligand:
                if (x - lx) ** 2 + (y - ly) ** 2 + (z - lz) ** 2 <= cutoff2:
                    chains.add(chain)
                    break
    return sorted(chains)


def inspect_pdbbind_targets(
    pdbbind_root: str | Path | None, target_ids: Sequence[str], *,
    target_files: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    if target_files is None:
        if pdbbind_root is None:
            raise ValueError("TARGET_SOURCE_REQUIRED")
        locations, layout_meta = locate_pdbbind_sample_dirs(pdbbind_root, target_ids)
    else:
        if set(target_files) != set(target_ids):
            raise ValueError("EXPLICIT_TARGET_IDS_MISMATCH")
        locations = {pdb: [Path(target_files[pdb]["sample_dir"])] for pdb in target_ids}
        layout_meta = {"source": "explicit_target_files", "target_n": len(target_ids)}
    out: dict[str, dict[str, Any]] = {}
    for pdb_id in target_ids:
        sample_dirs = locations.get(pdb_id, [])
        source_rows: list[dict[str, Any]] = []
        for sample_dir in sample_dirs:
            candidates = (
                _file_candidates(sample_dir, pdb_id) if target_files is None else
                {kind: [Path(p) for p in target_files[pdb_id][kind]]
                 for kind in ("protein", "ligand")}
            )
            ligand_records = [_rdkit_ligand_record(path) for path in candidates["ligand"]]
            contact_by_protein: list[dict[str, Any]] = []
            readable_with_coords = [
                row
                for row in ligand_records
                if row.get("read_status") == "OK" and row.get("coordinates")
            ]
            # SDF and MOL2 commonly duplicate the same PDBbind ligand.  It is safe
            # to use one coordinate copy for a *chain-contact hint* only when every
            # readable ligand file agrees on the same exact isomeric chemistry.
            readable_chemistries = {
                row.get("canonical_isomeric_smiles")
                for row in readable_with_coords
                if row.get("canonical_isomeric_smiles")
            }
            coords = (
                readable_with_coords[0]["coordinates"]
                if readable_with_coords and len(readable_chemistries) == 1
                else None
            )
            if coords is not None:
                for protein in candidates["protein"]:
                    contact_by_protein.append(
                        {
                            "protein_path": str(protein),
                            "contact_chains_within_6A": _contact_chains(protein, coords, 6.0),
                        }
                    )
            source_rows.append(
                {
                    "sample_dir": str(sample_dir),
                    "ligand_files": [str(p) for p in candidates["ligand"]],
                    "protein_files": [str(p) for p in candidates["protein"]],
                    "ligand_records": [
                        {k: v for k, v in row.items() if k != "coordinates"}
                        for row in ligand_records
                    ],
                    "contact_chain_evidence": contact_by_protein,
                }
            )
        iso = sorted(
            {
                row["canonical_isomeric_smiles"]
                for source in source_rows
                for row in source["ligand_records"]
                if row.get("read_status") == "OK" and row.get("canonical_isomeric_smiles")
            }
        )
        noniso = sorted(
            {
                row["canonical_nonisomeric_smiles"]
                for source in source_rows
                for row in source["ligand_records"]
                if row.get("read_status") == "OK" and row.get("canonical_nonisomeric_smiles")
            }
        )
        inchikeys = sorted(
            {
                row["inchikey"]
                for source in source_rows
                for row in source["ligand_records"]
                if row.get("read_status") == "OK" and row.get("inchikey")
            }
        )
        ccd_hints = sorted(
            {
                hint
                for source in source_rows
                for row in source["ligand_records"]
                for hint in row.get("ccd_hints", [])
            }
        )
        contact_chains = sorted(
            {
                chain
                for source in source_rows
                for item in source["contact_chain_evidence"]
                for chain in item["contact_chains_within_6A"]
            }
        )
        ligand_file_n = sum(len(source["ligand_files"]) for source in source_rows)
        if not sample_dirs:
            chemistry_state = "PDBBIND_SAMPLE_DIR_NOT_FOUND"
        elif ligand_file_n == 0:
            chemistry_state = "PDBBIND_LIGAND_FILE_NOT_FOUND"
        elif len(iso) == 1:
            chemistry_state = "UNIQUE_RDKIT_CHEMISTRY"
        elif len(iso) > 1:
            chemistry_state = "AMBIGUOUS_MULTIPLE_RDKIT_CHEMISTRIES"
        else:
            chemistry_state = "CHEMISTRY_UNREADABLE_OR_RDKIT_UNAVAILABLE"
        out[pdb_id] = {
            "pdb_id": pdb_id,
            "sample_dirs": [str(p) for p in sample_dirs],
            "sample_dir_n": len(sample_dirs),
            "ligand_file_n": ligand_file_n,
            "chemistry_state": chemistry_state,
            "canonical_isomeric_smiles": iso,
            "canonical_nonisomeric_smiles": noniso,
            "inchikeys": inchikeys,
            "ccd_code_hints": ccd_hints,
            "contact_author_chain_hints_within_6A": contact_chains,
            "source_evidence": source_rows,
            "limitations": [
                "PDBbind ligand-file chemistry does not identify a unique ligand instance when the same chemistry occurs multiple times in the PDB entry.",
                "PDB-derived contact chain IDs are local PDB chain labels and are not assumed to equal PLINDER biological-assembly chain tokens.",
                "CCD hints extracted from ligand-file metadata are weak metadata only and never establish an exact match.",
            ],
        }
    return out, layout_meta


def _flatten_string_values(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        # Handle simple list-like strings conservatively without eval.
        pieces = re.split(r"[,;|\s]+", value.strip().strip("[](){}'\""))
        return {piece.strip().strip("'\"") for piece in pieces if piece.strip().strip("'\"")}
    if isinstance(value, Mapping):
        result: set[str] = set()
        for child in value.values():
            result |= _flatten_string_values(child)
        return result
    if isinstance(value, (list, tuple, set)):
        result: set[str] = set()
        for child in value:
            result |= _flatten_string_values(child)
        return result
    return {str(value)}


def chemistry_support_for_system(
    annotation_rows: Sequence[Mapping[str, Any]], pdbbind_evidence: Mapping[str, Any]
) -> dict[str, Any]:
    pdb_iso = set(pdbbind_evidence.get("canonical_isomeric_smiles") or [])
    pdb_inchi = {str(x).upper() for x in (pdbbind_evidence.get("inchikeys") or [])}
    pdb_ccd_hints = {str(x).upper() for x in (pdbbind_evidence.get("ccd_code_hints") or [])}

    plinder_smiles: set[str] = set()
    plinder_inchi: set[str] = set()
    plinder_ccd: set[str] = set()
    for row in annotation_rows:
        # This schema field is a scalar SMILES, not a serialized list.
        # Brackets and punctuation are part of the chemical representation.
        smiles = row.get("ligand_rdkit_canonical_smiles")
        if isinstance(smiles, str) and smiles.strip():
            plinder_smiles.add(smiles.strip())
        plinder_inchi |= {x.upper() for x in _flatten_string_values(row.get("inchikeys"))}
        plinder_ccd |= {x.upper() for x in _flatten_string_values(row.get("ligand_ccd_code"))}
        plinder_ccd |= {x.upper() for x in _flatten_string_values(row.get("system_proper_unique_ccd_codes"))}

    reasons: list[str] = []
    strong = False
    if pdb_inchi and plinder_inchi and pdb_inchi & plinder_inchi:
        strong = True
        reasons.append("EXACT_INCHIKEY_INTERSECTION")
    if pdb_iso and plinder_smiles and pdb_iso & plinder_smiles:
        strong = True
        reasons.append("EXACT_CANONICAL_ISOMERIC_SMILES_INTERSECTION")
    weak_ccd = bool(pdb_ccd_hints and plinder_ccd and pdb_ccd_hints & plinder_ccd)
    if weak_ccd:
        reasons.append("CCD_METADATA_HINT_INTERSECTION_WEAK_ONLY")

    return {
        "comparison_available": bool((pdb_iso and plinder_smiles) or (pdb_inchi and plinder_inchi)),
        "strong_chemical_identity_support": strong,
        "weak_ccd_metadata_support": weak_ccd,
        "reasons": reasons,
        "pdbbind_inchikeys": sorted(pdb_inchi),
        "plinder_inchikeys": sorted(plinder_inchi),
        "pdbbind_isomeric_smiles": sorted(pdb_iso),
        "plinder_canonical_smiles": sorted(plinder_smiles),
        "pdbbind_ccd_hints": sorted(pdb_ccd_hints),
        "plinder_ccd_codes": sorted(plinder_ccd),
        "stereo_protonation_note": (
            "RDKit sanitization/aromaticity perception is used and explicit hydrogens are removed; "
            "exact isomeric-SMILES/InChIKey equality is strong chemical support only. No tautomer "
            "or protonation normalization is applied, and non-exact chemistry never upgrades an instance match."
        ),
    }


def author_chain_support_for_system(
    annotation_rows: Sequence[Mapping[str, Any]], pdbbind_evidence: Mapping[str, Any]
) -> dict[str, Any]:
    """Compare PDBbind contact-chain hints with PLINDER author-chain fields.

    This is a narrowing hint, not proof of an exact receptor/ligand instance.
    It is used only when both sides expose author-chain values and at least one
    system for the target has an intersection.
    """
    pdbbind_chains = {
        str(value)
        for value in (pdbbind_evidence.get("contact_author_chain_hints_within_6A") or [])
        if str(value) and str(value) != "<blank>"
    }
    plinder_chains: set[str] = set()
    for row in annotation_rows:
        plinder_chains |= _flatten_string_values(row.get("system_protein_chains_auth_id"))
    intersection = pdbbind_chains & plinder_chains
    return {
        "comparison_available": bool(pdbbind_chains and plinder_chains),
        "author_chain_intersection_support": bool(intersection),
        "pdbbind_contact_author_chain_hints": sorted(pdbbind_chains),
        "plinder_system_protein_auth_chains": sorted(plinder_chains),
        "intersection": sorted(intersection),
        "note": (
            "An author-chain intersection narrows candidate systems but does not prove "
            "the exact ligand instance, biological assembly, or final apo suitability."
        ),
    }


def _distinct_annotation_evidence(rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for row in rows:
        evidence = {field: to_json_compatible(row.get(field)) for field in fields if field in row}
        key = json.dumps(evidence, sort_keys=True, ensure_ascii=False, allow_nan=False)
        if key not in seen:
            seen.add(key)
            out.append(evidence)
    return out


def enumerate_system_candidates(
    *,
    target_ids: Sequence[str],
    annotation_rows: Sequence[Mapping[str, Any]],
    annotation_optional_fields: Sequence[str],
    pdbbind_evidence: Mapping[str, Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    by_target_system: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in annotation_rows:
        target = normalize_pdb_id(row.get("entry_pdb_id"))
        system_id = str(row.get("system_id") or "").strip()
        if target is None or not system_id or target not in target_ids:
            continue
        by_target_system[(target, system_id)].append(row)

    system_rows: list[dict[str, Any]] = []
    grouped_systems: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (target, system_id), rows in sorted(by_target_system.items()):
        parsed = parse_plinder_system_id(system_id)
        chem = chemistry_support_for_system(rows, pdbbind_evidence.get(target, {}))
        chain = author_chain_support_for_system(rows, pdbbind_evidence.get(target, {}))
        item = {
            "target_pdb_id": target,
            "system_id": system_id,
            "system_id_parsed": parsed.as_dict(),
            "annotation_row_count": len(rows),
            "annotation_evidence_rows": _distinct_annotation_evidence(rows, annotation_optional_fields),
            "chemistry_support": chem,
            "author_chain_support": chain,
            "apo_join_eligible": True,
            "apo_join_exclusion_reason": None,
            "exact_target_instance_confirmed": False,
            "receptor_chain_exact_match_confirmed": False,
            "ambiguity_reasons": [
                "TARGET_LIGAND_INSTANCE_NOT_AUTHORITATIVELY_RESOLVED_FROM_THESE_INPUTS",
            ],
        }
        if not chain["comparison_available"]:
            item["ambiguity_reasons"].append("AUTHOR_CHAIN_COMPARISON_UNAVAILABLE")
        system_rows.append(item)
        grouped_systems[target].append(item)

    target_assessment: dict[str, dict[str, Any]] = {}
    for target in target_ids:
        systems = grouped_systems.get(target, [])
        if not systems:
            target_assessment[target] = {
                "mapping_status": "PLINDER_PDB_NOT_FOUND",
                "system_candidate_n": 0,
                "apo_join_system_candidate_n": 0,
                "strong_chemistry_supported_system_n": 0,
                "author_chain_supported_join_system_n": 0,
                "narrowing_basis": [],
                "mapping_ambiguous": False,
                "system_selection_ambiguous": False,
                "ligand_instance_unverified": True,
                "receptor_chain_unverified": True,
                "exact_mapping_sufficient": False,
                "exact_target_instance_confirmed": False,
                "notes": ["No annotation-table system was found for this PDB entry."],
            }
            continue
        strong = [row for row in systems if row["chemistry_support"]["strong_chemical_identity_support"]]
        eligible = [
            row for row in systems
            if row["chemistry_support"]["strong_chemical_identity_support"]
            or not row["chemistry_support"]["comparison_available"]
        ] if strong else list(systems)
        narrowing_basis: list[str] = ["EXACT_CHEMISTRY"] if strong else []
        chain_supported = [
            row
            for row in eligible
            if row["author_chain_support"]["author_chain_intersection_support"]
        ]
        if chain_supported:
            eligible = [
                row for row in eligible
                if row["author_chain_support"]["author_chain_intersection_support"]
                or not row["author_chain_support"]["comparison_available"]
            ]
            narrowing_basis.append("AUTHOR_CHAIN_INTERSECTION")
        eligible_ids = {str(row["system_id"]) for row in eligible}
        for row in systems:
            row["apo_join_eligible"] = str(row["system_id"]) in eligible_ids
            if not row["apo_join_eligible"]:
                if strong and row["chemistry_support"]["comparison_available"] and not row["chemistry_support"]["strong_chemical_identity_support"]:
                    row["apo_join_exclusion_reason"] = "EXACT_CHEMISTRY_MISMATCH"
                else:
                    row["apo_join_exclusion_reason"] = "AUTHOR_CHAIN_INTERSECTION_MISMATCH"

        if len(eligible) == 1 and len(systems) == 1:
            status = "UNIQUE_SYSTEM_CANDIDATE_INSTANCE_UNVERIFIED"
            ambiguous = False
        elif len(eligible) == 1 and narrowing_basis == ["EXACT_CHEMISTRY"]:
            status = "CHEMISTRY_NARROWED_UNIQUE_SYSTEM_CHAIN_INSTANCE_UNVERIFIED"
            ambiguous = False
        elif len(eligible) == 1 and "AUTHOR_CHAIN_INTERSECTION" in narrowing_basis:
            status = "CHEMISTRY_CHAIN_NARROWED_UNIQUE_SYSTEM_INSTANCE_UNVERIFIED" if strong else "AUTHOR_CHAIN_NARROWED_UNIQUE_SYSTEM_INSTANCE_UNVERIFIED"
            ambiguous = False
        elif strong and len(strong) == len(eligible):
            status = "AMBIGUOUS_SAME_CHEMISTRY_MULTIPLE_SYSTEMS"
            ambiguous = True
        else:
            status = "AMBIGUOUS_MULTIPLE_SYSTEMS"
            ambiguous = True
        target_assessment[target] = {
            "mapping_status": status,
            "system_candidate_n": len(systems),
            "apo_join_system_candidate_n": len(eligible),
            "strong_chemistry_supported_system_n": len(strong),
            "author_chain_supported_join_system_n": len(chain_supported),
            "narrowing_basis": narrowing_basis or ["ENTRY_PDB_ONLY"],
            "mapping_ambiguous": ambiguous,
            "system_selection_ambiguous": ambiguous,
            "ligand_instance_unverified": True,
            "receptor_chain_unverified": True,
            "exact_mapping_sufficient": False,
            "exact_target_instance_confirmed": False,
            "notes": [
                "All entry-matched PLINDER systems remain in system_candidates.jsonl; only evidence-supported systems are joined to apo links when exact chemistry or author-chain evidence can narrow the set.",
                "A unique system candidate is still not a validated exact PDBbind ligand-instance/receptor-chain match.",
            ],
        }
    return system_rows, target_assessment


def join_apo_links(
    *,
    system_candidates: Sequence[Mapping[str, Any]],
    apo_link_rows: Sequence[Mapping[str, Any]],
    link_optional_fields: Sequence[str],
) -> list[dict[str, Any]]:
    systems_to_targets: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for system in system_candidates:
        if not bool(system.get("apo_join_eligible", True)):
            continue
        systems_to_targets[str(system["system_id"])].append(system)
    out: list[dict[str, Any]] = []
    for link in apo_link_rows:
        reference_system_id = str(link.get("reference_system_id") or "").strip()
        if reference_system_id not in systems_to_targets:
            continue
        parsed = parse_apo_link_id(link.get("id"), link.get("target_id"))
        raw_metrics = {
            field: to_json_compatible(link.get(field))
            for field in link_optional_fields
            if field in link
        }
        for system in systems_to_targets[reference_system_id]:
            out.append(
                {
                    "target_pdb_id": system["target_pdb_id"],
                    "reference_system_id": reference_system_id,
                    "reference_system_exact_target_instance_confirmed": bool(
                        system.get("exact_target_instance_confirmed", False)
                    ),
                    "link_id": to_json_compatible(link.get("id")),
                    "apo_pdb_id": parsed["apo_pdb_id"],
                    "apo_chain_id": parsed["apo_chain_id"],
                    "apo_link_id_parse": parsed,
                    "link_fields": raw_metrics,
                    "candidate_only": True,
                    "final_apo_structure_validation": "NOT_PERFORMED",
                    "limitations": [
                        "PLINDER apo link is a discovery candidate, not proof that the apo target pocket is unoccupied/complete under the benchmark definition.",
                        "No primary apo is selected by this tool.",
                    ],
                }
            )
    return sorted(
        out,
        key=lambda row: (
            str(row["target_pdb_id"]),
            str(row["reference_system_id"]),
            str(row["link_id"]),
        ),
    )


def validate_apo_link_kind(rows: Sequence[Mapping[str, Any]]) -> None:
    """Fail closed if a supplied link table contains a non-apo link kind."""
    unexpected = sorted(
        {
            str(row.get("kind")).strip().lower()
            for row in rows
            if row.get("kind") is not None and str(row.get("kind")).strip().lower() != "apo"
        }
    )
    if unexpected:
        raise ParquetSchemaError(f"APO_LINK_KIND_MISMATCH:unexpected={unexpected}")


def to_json_compatible(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "as_py"):
        try:
            return to_json_compatible(value.as_py())
        except Exception:
            pass
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): to_json_compatible(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_json_compatible(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    # numpy scalars without importing numpy eagerly.
    if hasattr(value, "item") and callable(value.item):
        try:
            return to_json_compatible(value.item())
        except Exception:
            pass
    if isinstance(value, (str, int, bool)):
        return value
    try:
        json.dumps(value, allow_nan=False)
        return value
    except Exception:
        return str(value)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(to_json_compatible(payload), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(
                json.dumps(to_json_compatible(row), sort_keys=True, ensure_ascii=False, allow_nan=False)
                + "\n"
            )


def _tsv_cell(value: Any) -> str:
    if isinstance(value, (list, tuple, set)):
        value = ";".join(str(x) for x in value)
    text = "" if value is None else str(value)
    return text.replace("\t", " ").replace("\r", " ").replace("\n", " ")


def write_target_summary_tsv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields = (
        "target_pdb_id",
        "input_record_count",
        "pdbbind_sample_dir_n",
        "pdbbind_ligand_file_n",
        "pdbbind_chemistry_state",
        "pdbbind_contact_author_chain_hints_within_6A",
        "plinder_pdb_found",
        "system_candidate_n",
        "apo_join_system_candidate_n",
        "strong_chemistry_supported_system_n",
        "author_chain_supported_join_system_n",
        "narrowing_basis",
        "mapping_status",
        "mapping_ambiguous",
        "ligand_instance_unverified",
        "receptor_chain_unverified",
        "exact_mapping_sufficient",
        "exact_target_instance_confirmed",
        "apo_link_n",
        "unique_apo_pdb_chain_n",
        "target_status",
    )
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("\t".join(fields) + "\n")
        for row in rows:
            handle.write("\t".join(_tsv_cell(row.get(field)) for field in fields) + "\n")


def _numeric_ranges(rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> dict[str, dict[str, float | None]]:
    result: dict[str, dict[str, float | None]] = {}
    for field in fields:
        values: list[float] = []
        for row in rows:
            value = row.get(field)
            if isinstance(value, bool) or value is None:
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(numeric):
                values.append(numeric)
        if values:
            result[field] = {"min": min(values), "max": max(values)}
    return result


def discover_plinder_apo_candidates(
    *,
    ids_path: str | Path,
    pdbbind_root: str | Path | None,
    annotation_parquet: str | Path,
    apo_links_parquet: str | Path,
    output_dir: str | Path,
    target_files: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    ids_path = Path(ids_path).resolve()
    annotation_parquet = Path(annotation_parquet).resolve()
    apo_links_parquet = Path(apo_links_parquet).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"OUTPUT_DIR_NOT_EMPTY:{output_dir}")
    if not annotation_parquet.is_file():
        raise FileNotFoundError(f"ANNOTATION_PARQUET_NOT_FOUND:{annotation_parquet}")
    if not apo_links_parquet.is_file():
        raise FileNotFoundError(f"APO_LINKS_PARQUET_NOT_FOUND:{apo_links_parquet}")

    inventory = load_target_ids(ids_path)
    target_ids = list(inventory.unique_ids)
    pdbbind_evidence, pdbbind_layout = inspect_pdbbind_targets(
        pdbbind_root, target_ids, target_files=target_files,
    )

    annotation_schema = parquet_schema_names(annotation_parquet)
    validate_schema(
        path=annotation_parquet,
        columns=annotation_schema,
        required=ANNOTATION_REQUIRED_COLUMNS,
        kind="annotation",
    )
    annotation_optional = [c for c in ANNOTATION_OPTIONAL_COLUMNS if c in annotation_schema]
    annotation_columns = list(ANNOTATION_REQUIRED_COLUMNS) + annotation_optional
    filter_ids = list(dict.fromkeys(target_ids + [x.upper() for x in target_ids]))
    annotation_rows = read_filtered_parquet(
        annotation_parquet,
        columns=annotation_columns,
        filter_column="entry_pdb_id",
        filter_values=filter_ids,
    )

    system_candidates, assessments = enumerate_system_candidates(
        target_ids=target_ids,
        annotation_rows=annotation_rows,
        annotation_optional_fields=annotation_optional,
        pdbbind_evidence=pdbbind_evidence,
    )
    system_ids = sorted(
        {
            str(row["system_id"])
            for row in system_candidates
            if bool(row.get("apo_join_eligible", True))
        }
    )

    link_schema = parquet_schema_names(apo_links_parquet)
    validate_schema(
        path=apo_links_parquet,
        columns=link_schema,
        required=APO_LINK_REQUIRED_COLUMNS,
        kind="apo_links",
    )
    link_optional = select_link_optional_columns(link_schema)
    link_columns = list(APO_LINK_REQUIRED_COLUMNS) + link_optional
    apo_link_rows = read_filtered_parquet(
        apo_links_parquet,
        columns=link_columns,
        filter_column="reference_system_id",
        filter_values=system_ids,
    )
    validate_apo_link_kind(apo_link_rows)
    apo_candidates = join_apo_links(
        system_candidates=system_candidates,
        apo_link_rows=apo_link_rows,
        link_optional_fields=link_optional,
    )

    links_by_target: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in apo_candidates:
        links_by_target[str(row["target_pdb_id"])].append(row)
    input_counts = Counter(inventory.valid_records)
    target_rows: list[dict[str, Any]] = []
    for target in target_ids:
        assessment = assessments[target]
        links = links_by_target.get(target, [])
        unique_apo = {
            (row.get("apo_pdb_id"), row.get("apo_chain_id"))
            for row in links
            if row.get("apo_pdb_id") and row.get("apo_chain_id")
        }
        if assessment["system_candidate_n"] == 0:
            terminal = "PLINDER_PDB_NOT_FOUND"
        elif not links:
            terminal = "PLINDER_SYSTEM_FOUND_NO_APO_LINK"
        elif assessment["mapping_ambiguous"]:
            terminal = "APO_CANDIDATES_FOUND_SYSTEM_MAPPING_AMBIGUOUS"
        else:
            terminal = "APO_CANDIDATES_FOUND_INSTANCE_VALIDATION_PENDING"
        evidence = pdbbind_evidence[target]
        target_rows.append(
            {
                "target_pdb_id": target,
                "input_record_count": input_counts[target],
                "pdbbind_sample_dir_n": evidence["sample_dir_n"],
                "pdbbind_ligand_file_n": evidence["ligand_file_n"],
                "pdbbind_chemistry_state": evidence["chemistry_state"],
                "pdbbind_contact_author_chain_hints_within_6A": evidence[
                    "contact_author_chain_hints_within_6A"
                ],
                "plinder_pdb_found": int(assessment["system_candidate_n"] > 0),
                "system_candidate_n": assessment["system_candidate_n"],
                "apo_join_system_candidate_n": assessment["apo_join_system_candidate_n"],
                "strong_chemistry_supported_system_n": assessment[
                    "strong_chemistry_supported_system_n"
                ],
                "author_chain_supported_join_system_n": assessment[
                    "author_chain_supported_join_system_n"
                ],
                "narrowing_basis": assessment["narrowing_basis"],
                "mapping_status": assessment["mapping_status"],
                "mapping_ambiguous": int(bool(assessment["mapping_ambiguous"])),
                "ligand_instance_unverified": int(bool(assessment["ligand_instance_unverified"])),
                "receptor_chain_unverified": int(bool(assessment["receptor_chain_unverified"])),
                "exact_mapping_sufficient": int(bool(assessment["exact_mapping_sufficient"])),
                "exact_target_instance_confirmed": 0,
                "apo_link_n": len(links),
                "unique_apo_pdb_chain_n": len(unique_apo),
                "target_status": terminal,
            }
        )

    targets_with_pdb = sum(row["system_candidate_n"] > 0 for row in target_rows)
    targets_with_apo = sum(row["apo_link_n"] > 0 for row in target_rows)
    no_link = sum(
        row["system_candidate_n"] > 0 and row["apo_link_n"] == 0 for row in target_rows
    )
    ambiguous = sum(bool(row["mapping_ambiguous"]) for row in target_rows)
    unique_apo_global = {
        (row.get("apo_pdb_id"), row.get("apo_chain_id"))
        for row in apo_candidates
        if row.get("apo_pdb_id") and row.get("apo_chain_id")
    }
    link_metric_fields = [
        field
        for field in link_optional
        if field
        not in {
            "target_id",
            "receptor_file",
            "ligand_files",
        }
    ]
    summary = {
        "contract": "plinder-experimental-apo-candidate-discovery-v1",
        "read_only": True,
        "inputs": {
            "ids_path": str(ids_path),
            "pdbbind_root": str(Path(pdbbind_root).resolve()) if pdbbind_root is not None else None,
            "target_source": "explicit_target_files" if target_files is not None else "pdbbind",
            "annotation_parquet": str(annotation_parquet),
            "apo_links_parquet": str(apo_links_parquet),
        },
        "id_inventory": {
            "raw_valid_record_n": inventory.raw_valid_record_n,
            "unique_target_n": inventory.unique_target_n,
            "duplicate_record_n": inventory.duplicate_record_n,
            "duplicate_counts": inventory.duplicate_counts,
            "invalid_record_n": len(inventory.invalid_records),
            "invalid_records": list(inventory.invalid_records),
        },
        "counts": {
            "input_target_n": len(target_ids),
            "plinder_pdb_hit_target_n": targets_with_pdb,
            "system_candidate_n": len(system_candidates),
            "apo_join_system_candidate_n": sum(
                bool(row.get("apo_join_eligible", True)) for row in system_candidates
            ),
            "system_mapping_ambiguous_target_n": ambiguous,
            "target_with_apo_candidate_n": targets_with_apo,
            "apo_link_n": len(apo_candidates),
            "unique_apo_pdb_chain_n": len(unique_apo_global),
            "plinder_pdb_not_found_target_n": len(target_ids) - targets_with_pdb,
            "plinder_system_found_no_apo_link_target_n": no_link,
            "exact_target_instance_unverified_target_n": targets_with_pdb,
            "unique_system_candidate_instance_unverified_target_n": sum(
                row["system_candidate_n"] == 1 for row in target_rows
            ),
        },
        "pdbbind_layout": pdbbind_layout,
        "parquet_schema": {
            "annotation_selected_columns": annotation_columns,
            "annotation_related_available_columns": _related_columns(annotation_schema, "annotation"),
            "apo_links_selected_columns": link_columns,
            "apo_links_related_available_columns": _related_columns(link_schema, "apo_links"),
        },
        "apo_link_metric_raw_ranges": _numeric_ranges(apo_link_rows, link_metric_fields),
        "metric_semantics": {
            "raw_values_preserved": True,
            "identity_and_lddt_scale": (
                "Not rescaled or guessed by this tool. Inspect the raw range and the exact "
                "2024-06/v2 PLINDER definition before thresholding."
            ),
            "sort_score": (
                "PLINDER 2024-06/v2 documentation defines apo sort_score as experimental "
                "resolution. It is preserved only; this tool does not rank/select a primary apo."
            ),
        },
        "matching_basis_and_limitations": [
            "PDB ID is used only to enumerate PLINDER systems for the same entry; it is not treated as an exact complex match.",
            "All system candidates are retained when ligand instance or receptor chain remains ambiguous.",
            "Annotation-table duplicate rows for one system are aggregated with row_count and distinct evidence rows; they are not counted as distinct systems and are not blindly dropped.",
            "Exact chemical InChIKey/isomeric-SMILES agreement, when the actual schema exposes those fields, is chemical-identity support only and does not identify a unique ligand instance/site.",
            "PLINDER system chain tokens are not assumed to be RCSB author-chain IDs.",
            "No PLINDER apo link does not imply that no experimental apo exists; it only means this PLINDER link table has no retained link for the candidate system(s).",
            "A PLINDER apo link is not a finally validated experimental apo: downstream raw-mmCIF sequence/mapping/pocket completeness/occupancy checks are still required.",
            "No structure is downloaded and no primary apo is selected.",
        ],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "summary.json", summary)
    write_target_summary_tsv(output_dir / "target_summary.tsv", target_rows)
    write_jsonl(output_dir / "system_candidates.jsonl", system_candidates)
    write_jsonl(output_dir / "apo_candidates.jsonl", apo_candidates)
    return summary
