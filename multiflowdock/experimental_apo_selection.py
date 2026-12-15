"""Select traceable experimental-apo candidates for the PDBbind time split.

The selector consumes the earlier PLINDER discovery/prevalidation products and
the existing Apo2Mol pair inventory.  It never edits or copies source
structures.  A selected row can still require component/occupancy review; that
state is kept separate from sequence/pocket eligibility.
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .experimental_apo_validation import (
    _load_holo,
    _protein_residues,
    compare_holo_chain,
)
from .plinder_apo_discovery import (
    _rdkit_ligand_record,
    load_target_ids,
    locate_pdbbind_sample_dirs,
    normalize_pdb_id,
)


# These categories are deliberately descriptive, not admission rules.  A metal
# may be catalytic and a common buffer component may still obstruct the pocket.
_COMMON_ADDITIVE_IDS = frozenset(
    {
        "ACT", "ACY", "BME", "CIT", "DMS", "DTT", "EDO", "EPE",
        "FMT", "GOL", "HEP", "IPA", "MES", "MPD", "PEG", "PG4",
        "PG5", "PGE", "SO4", "TRS",
    }
)
_METAL_OR_SIMPLE_ION_IDS = frozenset(
    {
        "AL", "BA", "BR", "CA", "CD", "CL", "CO", "CS", "CU",
        "F", "FE", "HG", "I", "K", "LI", "MG", "MN", "NA",
        "NI", "PB", "RB", "SR", "YB", "ZN",
    }
)


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise ValueError(f"JSONL_ROW_NOT_OBJECT:{path}:{line_number}")
            result.append(payload)
    return result


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
                + "\n"
            )


def _number(value: object, default: float = -math.inf) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _fraction(numerator: object, denominator: object) -> float:
    denominator_value = _number(denominator, 0.0)
    if denominator_value <= 0:
        return 0.0
    return _number(numerator, 0.0) / denominator_value


def classify_nearby_components(comparison: Mapping[str, Any]) -> dict[str, Any]:
    """Classify an occupancy *screen* without pretending to infer necessity."""
    status = str(comparison.get("occupancy_status") or "UNAVAILABLE")
    hits = comparison.get("nearby_nonwater_nonpolymer") or []
    mapped = comparison.get('mapped_pocket_occupancy') or {}
    mapped_review = status == 'UNRESOLVED_POOR_POCKET_FIT' and bool(mapped)
    if mapped_review:
        hits = mapped.get('hits') or []
    component_ids = sorted(
        {
            str((hit.get("residue_key") or [""])[-1]).upper()
            for hit in hits
            if isinstance(hit, Mapping) and hit.get("residue_key")
        }
    )
    categories: dict[str, list[str]] = defaultdict(list)
    for component_id in component_ids:
        if component_id in _COMMON_ADDITIVE_IDS:
            categories["COMMON_CRYSTALLIZATION_ADDITIVE_OR_BUFFER"].append(component_id)
        elif component_id in _METAL_OR_SIMPLE_ION_IDS:
            categories["METAL_OR_SIMPLE_ION_COFACTOR_REVIEW"].append(component_id)
        elif component_id in {"UNL", "UNX"}:
            categories["UNKNOWN_COMPONENT_REVIEW"].append(component_id)
        else:
            categories["ORGANIC_OR_OTHER_COMPONENT_REVIEW"].append(component_id)

    if mapped_review:
        review_state = 'MAPPED_POCKET_REVIEW_REQUIRED'
        priority = 3
    elif status == "NONE_NEAR_TRANSFERRED_LIGAND":
        review_state = "SCREEN_EMPTY"
        priority = 0
    elif status == "NEARBY_NONWATER_FOUND":
        review_state = "COMPONENT_REVIEW_REQUIRED"
        priority = 1 if set(categories) == {
            "COMMON_CRYSTALLIZATION_ADDITIVE_OR_BUFFER"
        } else 2
    else:
        review_state = "OCCUPANCY_UNRESOLVED"
        priority = 3
    return {
        "occupancy_screen_status": status,
        "nearby_component_ids": component_ids,
        "nearby_component_categories": dict(sorted(categories.items())),
        "component_review_state": review_state,
        "component_review_required": review_state != "SCREEN_EMPTY",
        "_occupancy_rank": priority,
        "component_interpretation_limit": (
            "Component ID and distance alone cannot determine whether a metal/cofactor "
            "is biologically required or whether an organic component occupies the target site."
        ),
    }


def apply_site_occupancy_evidence(
    component: Mapping[str, Any],
    *,
    overlap_evidence: Iterable[Mapping[str, Any]] = (),
    other_polymer_neighbors: Iterable[object] = (),
) -> dict[str, Any]:
    """Keep geometric overlap as review evidence, not a chemical-role verdict.

    A transferred ligand and component identity alone do not prove competition
    at the site.  Even strong non-metal overlaps require review; these candidates
    remain provisional, never automatically accepted as experimental apo.
    """
    result = dict(component)
    evidence = [row for row in overlap_evidence if isinstance(row, Mapping)
                and row.get("substantial_overlap")]
    polymer_overlap = any(bool(row.get("is_polymer")) for row in evidence)
    nonpolymer_ids = {
        str((row.get("residue_key") or [""])[-1]).upper()
        for row in evidence if not row.get("is_polymer") and row.get("residue_key")
    }
    if nonpolymer_ids or polymer_overlap or list(other_polymer_neighbors):
        result.update(
            occupancy_decision="MANUAL_REVIEW",
            component_review_state="MANUAL_REVIEW",
            component_review_required=True,
            _occupancy_rank=max(int(result.get("_occupancy_rank", 0)), 5),
        )
    return result


def is_site_candidate_selectable(row: Mapping[str, Any]) -> bool:
    """Return whether a candidate may compete for a primary receptor slot."""
    return bool(row.get("sequence_pocket_eligible")) and (
        (row.get("component_screen") or {}).get("occupancy_decision")
        != "SITE_OCCUPIED_REJECT"
    )


def _comparison_quality(
    comparison: Mapping[str, Any],
    *,
    min_identity: float,
    min_holo_coverage: float,
    min_pocket_mapped_fraction: float,
    min_pocket_backbone_fraction: float,
    min_pocket_heavy_atom_fraction: float,
) -> dict[str, Any]:
    pocket_n = _number(comparison.get("pocket_residue_n"), 0.0)
    mapped = _fraction(comparison.get("pocket_mapped_residue_n"), pocket_n)
    backbone = _fraction(comparison.get("pocket_backbone_complete_n"), pocket_n)
    heavy = _number(comparison.get("pocket_same_named_heavy_atom_fraction"), 0.0)
    identity = _number(comparison.get("identity_among_aligned"), 0.0)
    coverage = _number(comparison.get("holo_observed_coverage"), 0.0)
    checks = {
        "identity": identity >= min_identity,
        "holo_observed_coverage": coverage >= min_holo_coverage,
        "pocket_mapped_fraction": mapped >= min_pocket_mapped_fraction,
        "pocket_backbone_complete_fraction": backbone
        >= min_pocket_backbone_fraction,
        "pocket_same_named_heavy_atom_fraction": heavy
        >= min_pocket_heavy_atom_fraction,
    }
    return {
        "identity_among_aligned": identity,
        "holo_observed_coverage": coverage,
        "pocket_mapped_fraction": mapped,
        "pocket_backbone_complete_fraction": backbone,
        "pocket_same_named_heavy_atom_fraction": heavy,
        "ca_alignment_rmsd_a": (
            _number(comparison.get("ca_alignment_rmsd_a"), math.inf)
            if comparison.get("ca_alignment_rmsd_a") is not None
            else None
        ),
        "alignment_ambiguous": bool(comparison.get("alignment_ambiguous")),
        "quality_checks": checks,
        "sequence_pocket_eligible": all(checks.values()),
    }


def _quality_sort_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    quality = row.get("quality") or {}
    component = row.get("component_screen") or {}
    return (
        not bool(row.get("sequence_pocket_eligible")),
        int(component.get("_occupancy_rank", 9)),
        bool(quality.get("alignment_ambiguous", True)),
        -_number(quality.get("pocket_backbone_complete_fraction"), 0.0),
        -_number(quality.get("pocket_same_named_heavy_atom_fraction"), 0.0),
        -_number(quality.get("identity_among_aligned"), 0.0),
        -_number(quality.get("holo_observed_coverage"), 0.0),
        _number(row.get("resolution_a"), math.inf),
        str(row.get("apo_pdb_id") or ""),
        str(row.get("apo_author_chain_id") or ""),
        str(row.get("candidate_id") or ""),
    )


def _system_chain_map(system_rows: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for row in system_rows:
        support = row.get("author_chain_support") or {}
        chains = support.get("intersection") or support.get(
            "plinder_system_protein_auth_chains"
        ) or []
        result[str(row.get("system_id") or "")] = sorted({str(x) for x in chains})
    return result


def choose_reference_holo_comparison(
    validation_row: Mapping[str, Any],
    system_chains: Mapping[str, Sequence[str]],
) -> tuple[Mapping[str, Any] | None, str]:
    comparison = validation_row.get("holo_comparison") or {}
    candidates = list(comparison.get("chain_comparisons") or [])
    if not candidates:
        return None, "NO_HOLO_CONTACT_CHAIN_COMPARISON"
    preferred = set(system_chains.get(str(validation_row.get("reference_system_id")), []))
    matched = [
        row for row in candidates if str(row.get("holo_author_chain_id")) in preferred
    ]
    if matched:
        pool, basis = matched, "PLINDER_AUTHOR_CHAIN_INTERSECTION"
    elif len(candidates) == 1:
        pool, basis = candidates, "ONLY_PDBBIND_CONTACT_CHAIN"
    else:
        pool, basis = candidates, "BEST_CONTACT_CHAIN_REVIEW_REQUIRED"
    selected = max(
        pool,
        key=lambda row: (
            _number(row.get("identity_among_aligned"), 0.0),
            _number(row.get("holo_observed_coverage"), 0.0),
            _fraction(row.get("pocket_backbone_complete_n"), row.get("pocket_residue_n")),
            _number(row.get("pocket_same_named_heavy_atom_fraction"), 0.0),
            str(row.get("holo_author_chain_id") or ""),
        ),
    )
    return selected, basis


def evaluate_plinder_candidate(
    row: Mapping[str, Any],
    system_chains: Mapping[str, Sequence[str]],
    **thresholds: float,
) -> dict[str, Any]:
    selected, basis = choose_reference_holo_comparison(row, system_chains)
    base = {
        "target_pdb_id": str(row.get("target_pdb_id") or "").lower(),
        "source": "PLINDER_APO_LINK",
        "candidate_id": row.get("candidate_id"),
        "reference_system_id": row.get("reference_system_id"),
        "apo_pdb_id": row.get("apo_pdb_id"),
        "apo_author_chain_id": row.get("apo_author_chain_id"),
        "requested_apo_chain_id": row.get("requested_apo_chain_id"),
        "apo_path": row.get("entry_mmcif_path"),
        "resolution_a": row.get("resolution_a"),
        "chain_reconciliation_basis": basis,
        "raw_chain_precheck_pass": bool(row.get("raw_chain_precheck_pass")),
        "primary_apo_selected": False,
        "exact_target_instance_confirmed": False,
        "instance_review_required": True,
        "instance_scope": "PLINDER system and author-chain support; exact ligand instance not established",
    }
    if selected is None:
        return {
            **base,
            "sequence_pocket_eligible": False,
            "quality": None,
            "component_screen": None,
            "problems": [basis],
        }
    quality = _comparison_quality(selected, **thresholds)
    component = classify_nearby_components(selected)
    eligible = bool(base["raw_chain_precheck_pass"] and quality["sequence_pocket_eligible"])
    return {
        **base,
        "selected_holo_author_chain_id": selected.get("holo_author_chain_id"),
        "sequence_pocket_eligible": eligible,
        "quality": quality,
        "component_screen": component,
        "problems": [] if eligible else [
            key for key, passed in quality["quality_checks"].items() if not passed
        ],
    }


def _load_pdb_chains(path: Path) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    from .experimental_apo_validation import gemmi

    if gemmi is None:
        raise RuntimeError("GEMMI_REQUIRED_FOR_EXISTING_APO_VALIDATION")
    structure = gemmi.read_structure(str(path))
    if not len(structure):
        raise ValueError(f"PROTEIN_STRUCTURE_EMPTY:{path}")
    chain_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    nonpolymer: list[dict[str, Any]] = []
    for chain in structure[0]:
        for residue in chain:
            info = gemmi.find_tabulated_residue(residue.name)
            is_protein = bool(info.is_amino_acid())
            for atom in residue:
                row = {
                    "auth_chain": chain.name,
                    "label_chain": chain.name,
                    "auth_seq_id": str(residue.seqid.num),
                    "ins_code": residue.seqid.icode.strip(),
                    "comp_id": residue.name,
                    "atom_name": atom.name,
                    "is_protein": is_protein,
                    "is_polymer": is_protein,
                    "alt_id": atom.altloc.replace("\x00", ""),
                    "model": "1",
                    "occupancy": atom.occ,
                    "element": atom.element.name,
                    "x": atom.pos.x,
                    "y": atom.pos.y,
                    "z": atom.pos.z,
                }
                if is_protein:
                    chain_rows[chain.name].append(row)
                else:
                    nonpolymer.append(row)
    return {
        chain: _protein_residues(rows) for chain, rows in chain_rows.items()
    }, nonpolymer


def _record_with_alternates(paths: Sequence[Path]) -> tuple[dict[str, Any], Path]:
    attempts: list[dict[str, Any]] = []
    for path in paths:
        if not path.is_file():
            continue
        try:
            record = _rdkit_ligand_record(path)
        except Exception as exc:
            record = {"read_status": f"{type(exc).__name__}:{exc}"}
        attempts.append({"path": str(path), "read_status": record.get("read_status")})
        if record.get("read_status") == "OK":
            record = dict(record)
            record["read_attempts"] = attempts
            return record, path
    return {
        "read_status": "ALL_CANDIDATE_LIGAND_FILES_UNREADABLE",
        "read_attempts": attempts,
        "canonical_isomeric_smiles": None,
        "canonical_nonisomeric_smiles": None,
        "inchikey": None,
    }, paths[0]


def _inchikey_layers(inchikey: object) -> tuple[str | None, str | None, str | None]:
    parts = str(inchikey or "").upper().split("-")
    if (len(parts) != 3 or len(parts[0]) != 14 or len(parts[1]) != 10
            or not parts[1].endswith('SA') or len(parts[2]) != 1):
        return None, None, None
    # Standard InChIKey: first block is molecular connectivity; the first eight
    # characters of block two encode the remaining identity layers.  The final
    # block is the protonation flag, which is intentionally reported separately.
    return parts[0], parts[1][:8], parts[2]


def _ligand_identity_status(
    existing: Mapping[str, Any], reference: Mapping[str, Any]
) -> str:
    if existing.get("read_status") != "OK" or reference.get("read_status") != "OK":
        return "UNREADABLE"
    if (
        existing.get("canonical_isomeric_smiles")
        == reference.get("canonical_isomeric_smiles")
    ):
        return "EXACT_ISOMERIC_GRAPH"
    if (
        existing.get("canonical_nonisomeric_smiles")
        == reference.get("canonical_nonisomeric_smiles")
    ):
        return "CONNECTIVITY_MATCH_STEREO_REVIEW_REQUIRED"
    existing_connectivity, existing_remainder, existing_protonation = _inchikey_layers(
        existing.get("inchikey")
    )
    reference_connectivity, reference_remainder, reference_protonation = _inchikey_layers(
        reference.get("inchikey")
    )
    if existing_connectivity and existing_connectivity == reference_connectivity:
        if existing_remainder == reference_remainder:
            return (
                "STANDARD_INCHI_IDENTITY_MATCH_PROTONATION_VARIANT"
                if existing_protonation != reference_protonation
                else "STANDARD_INCHI_IDENTITY_MATCH_TAUTOMER_OR_REPRESENTATION_VARIANT"
            )
        return "STANDARD_INCHI_CONNECTIVITY_MATCH_REMAINDER_LAYER_REVIEW_REQUIRED"
    return "GRAPH_MISMATCH"


def _ligand_identity(existing_path: Path, pdbbind_path: Path) -> dict[str, Any]:
    existing, existing_used = _record_with_alternates([existing_path])
    pdbbind_alternates = [
        pdbbind_path,
        pdbbind_path.with_suffix(".mol2"),
        pdbbind_path.with_name(pdbbind_path.name.replace("_ligand.sdf", "_ligand.mol2")),
    ]
    # Preserve order while removing a duplicate alternate path.
    pdbbind_alternates = list(dict.fromkeys(pdbbind_alternates))
    reference, reference_used = _record_with_alternates(pdbbind_alternates)
    status = _ligand_identity_status(existing, reference)
    return {
        "status": status,
        "admission_basis": (
            "SAME_STANDARD_INCHI_IDENTITY_EXCLUDING_PROTONATION_FLAG"
            if status.startswith("STANDARD_INCHI_IDENTITY_MATCH_")
            else "EXACT_ISOMERIC_GRAPH"
            if status == "EXACT_ISOMERIC_GRAPH"
            else None
        ),
        "existing_read_status": existing.get("read_status"),
        "pdbbind_read_status": reference.get("read_status"),
        "existing_path_used": str(existing_used),
        "pdbbind_path_used": str(reference_used),
        "existing_read_attempts": existing.get("read_attempts", []),
        "pdbbind_read_attempts": reference.get("read_attempts", []),
        "existing_isomeric_smiles": existing.get("canonical_isomeric_smiles"),
        "pdbbind_isomeric_smiles": reference.get("canonical_isomeric_smiles"),
        "existing_nonisomeric_smiles": existing.get("canonical_nonisomeric_smiles"),
        "pdbbind_nonisomeric_smiles": reference.get("canonical_nonisomeric_smiles"),
        "existing_inchikey": existing.get("inchikey"),
        "pdbbind_inchikey": reference.get("inchikey"),
    }


def _ligand_coordinates(path: Path):
    """Read coordinates without sanitization; chemical identity is checked separately."""
    import numpy as np
    from rdkit import Chem
    if path.suffix.lower() == '.mol2':
        mols = [Chem.MolFromMol2File(str(path), sanitize=False, removeHs=False)]
    else:
        mols = list(Chem.SDMolSupplier(str(path), sanitize=False, removeHs=False))
    if len(mols) != 1 or mols[0] is None or not mols[0].GetNumConformers():
        raise ValueError(f'LIGAND_INSTANCE_COORDINATES_UNAVAILABLE:{path}')
    mol = mols[0]
    indices = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    xyz = np.asarray(mol.GetConformer().GetPositions())[indices]
    if not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError(f'LIGAND_INSTANCE_COORDINATES_INVALID:{path}')
    return xyz, np.array([mol.GetAtomWithIdx(i).GetAtomicNum() for i in indices])


def _fixed_frame_element_rmsd(x, elements, y, reference_elements):
    """Geometric instance screen, NOT symmetry docking RMSD or graph identity."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    if sorted(elements.tolist()) != sorted(reference_elements.tolist()):
        return math.inf
    total = 0.0
    for element in set(elements.tolist()):
        a, b = x[elements == element], y[reference_elements == element]
        d2 = ((a[:, None] - b[None, :]) ** 2).sum(-1)
        i, j = linear_sum_assignment(d2)
        total += float(d2[i, j].sum())
    return float(np.sqrt(total / len(x)))


def _existing_holo_instance(row, holo, reference_path):
    """Screen historical ligand placement; this is not exact-instance proof."""
    import numpy as np
    paired_chains, _ = _load_pdb_chains(Path(row['holo_path']))
    xyz, elements = _ligand_coordinates(Path(row['ligand_path']))
    reference_xyz, reference_elements = _ligand_coordinates(reference_path)
    matches = []
    for paired_chain, residues in paired_chains.items():
        for reference_chain, reference_residues in holo['chains'].items():
            comparison = compare_holo_chain(residues, reference_residues,
                                            reference_xyz, [], return_transform=True)
            transform = comparison.get('pocket_transform')
            if not transform or comparison.get('pocket_ca_alignment_rmsd_a', math.inf) > 1.0:
                continue
            if comparison.get('identity_among_aligned', 0) < 0.95:
                continue
            transferred = ((reference_xyz - np.array(transform['source_center']))
                           @ np.array(transform['rotation'])
                           + np.array(transform['destination_center']))
            rmsd = _fixed_frame_element_rmsd(xyz, elements, transferred, reference_elements)
            if rmsd <= 1.0:
                matches.append(dict(paired_holo_chain=paired_chain,
                                    reference_holo_chain=reference_chain,
                                    ligand_instance_rmsd_a=rmsd))
    reference_chains = sorted({m['reference_holo_chain'] for m in matches})
    return dict(geometry_match_found=bool(matches), matches=matches,
                reference_chains=reference_chains,
                paired_holo_unique_chain_geometry_match=len(matches) == 1,
                exact_target_instance_confirmed=False,
                instance_review_required=True,
                scope='protein-pocket-aligned element assignment only; not graph/instance proof')


def evaluate_existing_candidate(
    row: Mapping[str, Any],
    *,
    pdbbind_sample_dirs: Mapping[str, Sequence[Path]],
    holo_cache: dict[str, Any],
    **thresholds: float,
) -> dict[str, Any]:
    target = normalize_pdb_id(row.get("target_pdb_id"))
    base = {
        "target_pdb_id": target,
        "source": str(row.get("source") or "EXISTING_LOCAL_PAIR"),
        "candidate_id": row.get("candidate_id"),
        "raw_sample_id": row.get("raw_sample_id"),
        "apo_pdb_id": row.get("apo_pdb_id_hint"),
        "apo_author_chain_id": None,
        "apo_path": row.get("apo_path"),
        "holo_path": row.get("holo_path"),
        "ligand_path": row.get("ligand_path"),
        "primary_apo_selected": False,
    }
    if target is None or not row.get("raw_pair_complete"):
        return {**base, "sequence_pocket_eligible": False,
                "problems": ["INCOMPLETE_OR_INVALID_EXISTING_PAIR"]}
    try:
        sample_dirs = list(pdbbind_sample_dirs.get(target, []))
        if len(sample_dirs) != 1:
            raise ValueError(f"PDBBIND_SAMPLE_DIRECTORY_COUNT:{len(sample_dirs)}")
        pdbbind_ligand = sample_dirs[0] / f"{target}_ligand.sdf"
        if target not in holo_cache:
            holo_cache[target] = _load_holo(sample_dirs, target)
        holo = holo_cache[target]
        # Historical pair evidence is optional for receptor reuse. The current
        # target geometry still comes exclusively from _load_holo above.
        try:
            ligand_identity = _ligand_identity(Path(str(row["ligand_path"])), pdbbind_ligand)
        except Exception as exc:
            ligand_identity = {"status": "UNAVAILABLE", "error": f"{type(exc).__name__}:{exc}"}
        try:
            instance = _existing_holo_instance(row, holo, pdbbind_ligand)
        except Exception as exc:
            instance = {"geometry_match_found": False, "instance_review_required": True,
                        "error": f"{type(exc).__name__}:{exc}"}
        apo_chains, nonpolymer = _load_pdb_chains(Path(str(row["apo_path"])))
        comparisons: list[dict[str, Any]] = []
        for apo_chain, apo_residues in apo_chains.items():
            for holo_chain, holo_residues in holo["chains"].items():
                measured = compare_holo_chain(
                    apo_residues, holo_residues, holo["ligand_xyz"], nonpolymer
                )
                if measured.get("pocket_residue_n"):
                    comparisons.append(
                        {"apo_author_chain_id": apo_chain,
                         "holo_author_chain_id": holo_chain, **measured}
                    )
        if not comparisons:
            raise ValueError("NO_APO_TO_PDBBIND_CONTACT_CHAIN_COMPARISON")
        selected = max(
            comparisons,
            key=lambda candidate: (
                _number(candidate.get("identity_among_aligned"), 0.0),
                _number(candidate.get("holo_observed_coverage"), 0.0),
                _fraction(candidate.get("pocket_backbone_complete_n"), candidate.get("pocket_residue_n")),
                _number(candidate.get("pocket_same_named_heavy_atom_fraction"), 0.0),
                str(candidate.get("holo_author_chain_id") or ""),
                str(candidate.get("apo_author_chain_id") or ""),
            ),
        )
        quality = _comparison_quality(selected, **thresholds)
        # This is a processed protein-only file, not evidence of original occupancy.
        selected['occupancy_status'] = 'UNRESOLVED_PROTEIN_ONLY_SOURCE'
        component = classify_nearby_components(selected)
        eligible = bool(quality["sequence_pocket_eligible"])
        problems = []
        problems.extend(
            key for key, passed in quality["quality_checks"].items() if not passed
        )
        return {
            **base,
            "apo_author_chain_id": selected["apo_author_chain_id"],
            "selected_holo_author_chain_id": selected["holo_author_chain_id"],
            "chain_reconciliation_basis": "BEST_APO_TO_PDBBIND_CONTACT_CHAIN",
            "ligand_identity": ligand_identity,
            "holo_instance_check": instance,
            "exact_target_instance_confirmed": False,
            "instance_review_required": True,
            "sequence_pocket_eligible": eligible,
            "quality": quality,
            "component_screen": component,
            "problems": problems,
        }
    except Exception as exc:
        return {
            **base,
            "sequence_pocket_eligible": False,
            "problems": [f"{type(exc).__name__}:{exc}"],
        }


def _rank_and_select(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("target_pdb_id") or "")].append(row)
    result: list[dict[str, Any]] = []
    for target in sorted(grouped):
        ordered = sorted(grouped[target], key=_quality_sort_key)
        selected = False
        for rank, row in enumerate(ordered, start=1):
            item = dict(row)
            item["candidate_rank_within_target"] = rank
            component = item.get("component_screen") or {}
            rejected = component.get("occupancy_decision") == "SITE_OCCUPIED_REJECT"
            if not selected and is_site_candidate_selectable(item):
                item["primary_apo_selected"] = True
                state = component.get("component_review_state")
                item["selection_state"] = (
                    "PRIMARY_SELECTED_CLEAN_POCKET_SCREEN"
                    if state == "SCREEN_EMPTY"
                    else "PRIMARY_SELECTED_COMPONENT_OR_OCCUPANCY_REVIEW_REQUIRED"
                )
                selected = True
            else:
                item["primary_apo_selected"] = False
                if rejected:
                    item["selection_state"] = "SITE_OCCUPIED_REJECT"
                else:
                    item["selection_state"] = (
                        "ELIGIBLE_ALTERNATE" if item.get("sequence_pocket_eligible")
                        else "NOT_ELIGIBLE"
                    )
            result.append(item)
    return result


def build_experimental_apo_primary_ledger(
    *,
    target_ids_path: str | Path,
    validation_dir: str | Path,
    system_candidates_path: str | Path,
    existing_pair_candidates_path: str | Path,
    pdbbind_root: str | Path,
    output_dir: str | Path,
    min_identity: float = 0.95,
    min_holo_coverage: float = 0.80,
    min_pocket_mapped_fraction: float = 0.80,
    min_pocket_backbone_fraction: float = 0.80,
    min_pocket_heavy_atom_fraction: float = 0.80,
) -> dict[str, Any]:
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"OUTPUT_ALREADY_EXISTS:{output}")
    targets = list(load_target_ids(target_ids_path).unique_ids)
    validation_path = Path(validation_dir) / "candidate_prevalidation.jsonl"
    source_paths = {
        "validation": validation_path,
        "system_candidates": Path(system_candidates_path),
        "existing_pair_candidates": Path(existing_pair_candidates_path),
    }
    for path in source_paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    thresholds = {
        "min_identity": float(min_identity),
        "min_holo_coverage": float(min_holo_coverage),
        "min_pocket_mapped_fraction": float(min_pocket_mapped_fraction),
        "min_pocket_backbone_fraction": float(min_pocket_backbone_fraction),
        "min_pocket_heavy_atom_fraction": float(min_pocket_heavy_atom_fraction),
    }
    system_rows = _read_jsonl(source_paths["system_candidates"])
    system_chains = _system_chain_map(system_rows)
    plinder_rows = [
            evaluate_plinder_candidate(row, system_chains, **thresholds)
            for row in _read_jsonl(source_paths["validation"])
        ]

    sample_dirs, pdbbind_inventory = locate_pdbbind_sample_dirs(pdbbind_root, targets)
    holo_cache: dict[str, Any] = {}
    existing_source_rows = [
        row for row in _read_jsonl(source_paths["existing_pair_candidates"])
        if str(row.get("source")) == "APO2MOL_RAW"
    ]
    existing_rows = [
            evaluate_existing_candidate(
                row,
                pdbbind_sample_dirs=sample_dirs,
                holo_cache=holo_cache,
                **thresholds,
            )
            for row in existing_source_rows
        ]

    # Rank all candidates together; source is provenance, never priority.
    ranked = _rank_and_select(existing_rows + plinder_rows)
    existing_rows = [row for row in ranked if row["source"] == "APO2MOL_RAW"]
    plinder_rows = [row for row in ranked if row["source"] == "PLINDER_APO_LINK"]
    primary = {row["target_pdb_id"]: row for row in ranked if row["primary_apo_selected"]}
    merged: list[dict[str, Any]] = []
    target_status: list[dict[str, Any]] = []
    for target in targets:
        selected = primary.get(target)
        if selected is None:
            state = "NO_PRIMARY_EXPERIMENTAL_APO_FROM_CURRENT_SOURCES"
        elif selected["source"] == "APO2MOL_RAW":
            state = "PRIMARY_FROM_EXISTING_APO2MOL"
        else:
            state = "PRIMARY_FROM_PLINDER"
        if selected is not None:
            merged.append(selected)
        target_status.append(
            {
                "target_pdb_id": target,
                "selection_state": state,
                "selected_source": selected.get("source") if selected else None,
                "selected_candidate_id": selected.get("candidate_id") if selected else None,
                "component_review_required": bool(
                    selected and (selected.get("component_screen") or {}).get(
                        "component_review_required"
                    )
                ),
            }
        )

    output.mkdir(parents=True)
    _write_jsonl(output / "plinder_candidate_selection.jsonl", plinder_rows)
    _write_jsonl(output / "existing_apo2mol_selection.jsonl", existing_rows)
    _write_jsonl(output / "merged_primary_pairs.jsonl", merged)
    fields = list(target_status[0]) if target_status else ["target_pdb_id"]
    with (output / "target_status.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(target_status)

    summary = {
        "contract": "pdbbind-timesplit-experimental-apo-primary-ledger-v1",
        "execution_status": "COMPLETE",
        "target_n": len(targets),
        "primary_selected_n": len(merged),
        "primary_from_existing_apo2mol_n": sum(
            row["source"] == "APO2MOL_RAW" for row in merged
        ),
        "primary_from_plinder_n": sum(
            row["source"] == "PLINDER_APO_LINK" for row in merged
        ),
        "primary_component_review_required_n": sum(
            (row.get("component_screen") or {}).get("component_review_required", False)
            for row in merged
        ),
        "primary_instance_review_required_n": sum(
            row.get('instance_review_required', True) for row in merged
        ),
        "target_without_primary_n": len(targets) - len(merged),
        "plinder_candidate_n": len(plinder_rows),
        "existing_apo2mol_candidate_n": len(existing_rows),
        "selection_state_counts": dict(
            sorted(Counter(row["selection_state"] for row in target_status).items())
        ),
        "thresholds": thresholds,
        "pdbbind_inventory": pdbbind_inventory,
        "source_files": {name: str(path.resolve()) for name, path in source_paths.items()},
        "semantics": {
            "primary": "Provisional receptor candidate only; cross-source evidence ranking, no apo-holo RMSD priority. Not final apo admission.",
            "occupancy": "Nearby components are review annotations, never silently treated as ligand-free or rejected.",
            "scope": "Selection ledger only; no source structure copied, edited, or deleted.",
        },
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    return summary
