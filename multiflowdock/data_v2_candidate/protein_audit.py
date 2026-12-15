from __future__ import annotations

from pathlib import Path
from typing import Any

from multiflowdock.coflowdock.apo2mol import (
    _build_apo_holo_residue_mapping,
    read_residue_atom_table,
)


def _bounded_error(exc: BaseException, limit: int = 500) -> str:
    text = f"{type(exc).__name__}:{exc}".replace("\r", " ").replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "...[TRUNCATED]"


def _source_summary(path: str | Path | None) -> dict[str, Any]:
    if path is None or not Path(path).is_file():
        return {
            "status": "NOT_EVALUATED_MISSING_SOURCE",
            "residue_count": 0,
            "ca_count": 0,
            "backbone_complete_count": 0,
            "atom_count": 0,
            "error": "",
        }
    try:
        table = read_residue_atom_table(path)
    except Exception as exc:
        return {
            "status": "PARSER_FAIL",
            "residue_count": 0,
            "ca_count": 0,
            "backbone_complete_count": 0,
            "atom_count": 0,
            "error": _bounded_error(exc),
        }
    return {
        "status": "OK",
        "residue_count": len(table),
        "ca_count": sum(1 for r in table.values() if r.get("has_ca", False)),
        "backbone_complete_count": sum(
            1 for r in table.values() if r.get("bb_complete", False)
        ),
        "atom_count": sum(len(r.get("atoms", {})) for r in table.values()),
        "error": "",
    }


def _mapping_summary(apo_path: str | Path | None, holo_path: str | Path | None) -> dict[str, Any]:
    if apo_path is None or not Path(apo_path).is_file():
        return {
            "status": "NOT_EVALUATED_MISSING_SOURCE",
            "missing_source": "APO",
            "error": "",
        }
    if holo_path is None or not Path(holo_path).is_file():
        return {
            "status": "NOT_EVALUATED_MISSING_SOURCE",
            "missing_source": "HOLO",
            "error": "",
        }
    try:
        apo = read_residue_atom_table(apo_path)
        holo = read_residue_atom_table(holo_path)
        graph_keys = sorted(apo.keys(), key=lambda k: (str(k[0]), int(k[1]), str(k[2])))
        mapping, meta = _build_apo_holo_residue_mapping(apo, holo, graph_keys)
    except Exception as exc:
        return {
            "status": "PARSER_OR_MAPPING_FAIL",
            "missing_source": "",
            "error": _bounded_error(exc),
            "apo_residue_denominator": 0,
            "mapped_residue_count": 0,
            "mapped_residue_fraction": "",
            "apo_atom_denominator": 0,
            "mapped_atom_name_count": 0,
            "mapped_atom_name_fraction": "",
            "frame_eligible_count": 0,
            "frame_eligible_fraction": "",
        }
    mapped_atom_n = 0
    apo_atom_den = 0
    frame_eligible_n = 0
    for ak in graph_keys:
        apo_atoms = apo[ak].get("atoms", {})
        apo_atom_den += len(apo_atoms)
        hk = mapping.get(ak)
        if hk is None or hk not in holo:
            continue
        holo_atoms = holo[hk].get("atoms", {})
        mapped_atom_n += len(set(apo_atoms) & set(holo_atoms))
        if all(name in apo_atoms and name in holo_atoms for name in ("N", "CA", "C")):
            frame_eligible_n += 1
    return {
        "status": "OK",
        "missing_source": "",
        "error": "",
        "producer_mapping_schema": str(meta.get("schema", "")),
        "producer_mapping_method": str(meta.get("mapping_method", "")),
        "apo_residue_denominator": len(graph_keys),
        "mapped_residue_count": int(meta.get("n_mapped_res", len(mapping))),
        "mapped_residue_fraction": float(meta.get("common_res_ratio", 0.0)),
        "apo_atom_denominator": int(apo_atom_den),
        "mapped_atom_name_count": int(mapped_atom_n),
        "mapped_atom_name_fraction": float(mapped_atom_n) / float(max(1, apo_atom_den)),
        "frame_eligible_count": int(frame_eligible_n),
        "frame_eligible_fraction": float(frame_eligible_n) / float(max(1, len(graph_keys))),
    }


def audit_raw_apo_vs_added(
    *,
    raw_apo: str | Path | None,
    apo_added: str | Path | None,
    holo: str | Path | None,
    include_mapping: bool = True,
) -> dict[str, Any]:
    """Report source and current-producer mapping evidence only.

    This function intentionally does not select protein motion targets, stable
    cores, chi policies or frame policies.
    """
    deferred_mapping = {
        "status": "NOT_EVALUATED_DEFERRED_TO_PROTEIN_FIXED_MANIFEST_AUDIT",
        "missing_source": "",
        "error": "",
    }
    return {
        "raw_apo_source": _source_summary(raw_apo),
        "apo_added_source": _source_summary(apo_added),
        "raw_apo_to_holo_mapping": (
            _mapping_summary(raw_apo, holo)
            if include_mapping
            else dict(deferred_mapping)
        ),
        "apo_added_to_holo_mapping": (
            _mapping_summary(apo_added, holo)
            if include_mapping
            else dict(deferred_mapping)
        ),
        "scope_boundary": "DATA_EVIDENCE_ONLY_NO_PROTEIN_MOTION_DECISION",
    }
