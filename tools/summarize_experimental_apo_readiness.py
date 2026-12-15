#!/usr/bin/env python3
"""Summarize experimental-apo readiness across incremental result directories.

This tool is deliberately read-only.  It does not promote a candidate to the
formal dataset, change selection thresholds, or edit any source result.  It
combines candidates produced by base, repair, and review runs and reports
strict and evidence-supported readiness tiers separately.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Iterable, Mapping


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise ValueError(f"JSONL_ROW_NOT_OBJECT:{path}:{line_number}")
            rows.append(row)
    return rows


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _target_id(row: Mapping[str, Any]) -> str:
    return str(row.get("target_pdb_id") or row.get("pdb_id") or "").strip().lower()


def load_targets(path: Path) -> list[str]:
    if path.suffix.lower() == ".jsonl":
        values = [_target_id(row) for row in _read_jsonl(path)]
    else:
        values = []
        for raw in path.read_text(encoding="utf-8").splitlines():
            token = raw.strip().split()[0].lower() if raw.strip() else ""
            if token and not token.startswith("#"):
                values.append(token)
    values = list(dict.fromkeys(value for value in values if value))
    if not values:
        raise ValueError(f"NO_TARGET_IDS:{path}")
    return values


def _candidate_key(row: Mapping[str, Any]) -> tuple[str, ...]:
    candidate_id = str(row.get("candidate_id") or "")
    if candidate_id:
        return ("candidate_id", candidate_id)
    return (
        "fields",
        str(row.get("apo_pdb_id") or "").lower(),
        str(row.get("apo_author_chain_id") or ""),
        str(row.get("selected_holo_author_chain_id") or ""),
        str(row.get("apo_path") or ""),
    )


def _finite_number(value: object, default: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if value == value and abs(value) != float("inf") else default


def candidate_sort_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    """Prefer complete, unambiguous, high-identity, high-resolution candidates."""
    quality = row.get("quality") or {}
    return (
        _TIER_ORDER[classify_candidate(row)],
        bool(quality.get("alignment_ambiguous", True)),
        -_finite_number(quality.get("pocket_backbone_complete_fraction"), 0.0),
        -_finite_number(quality.get("pocket_same_named_heavy_atom_fraction"), 0.0),
        -_finite_number(quality.get("identity_among_aligned"), 0.0),
        -_finite_number(quality.get("holo_observed_coverage"), 0.0),
        _finite_number(row.get("resolution_a"), float("inf")),
        _candidate_key(row),
    )


def collect_result_dirs(
    result_dirs: list[Path], targets: set[str]
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    candidates: dict[str, dict[tuple[str, ...], dict[str, Any]]] = {
        target: {} for target in targets
    }
    result_rows: dict[str, list[dict[str, Any]]] = {target: [] for target in targets}
    def add_candidate(target, row):
        key = _candidate_key(row)
        old = candidates[target].get(key, {})
        if review_method_rank(old) > review_method_rank(row):
            return
        candidates[target][key] = row
    for result_dir in result_dirs:
        if not result_dir.is_dir():
            raise FileNotFoundError(result_dir)
        top_results = result_dir / "target_results.jsonl"
        if top_results.is_file():
            for result in _read_jsonl(top_results):
                target = _target_id(result)
                if target not in targets:
                    continue
                result_rows[target].append(result)
                selected = result.get("selected")
                if isinstance(selected, dict):
                    add_candidate(target, selected)
        target_root = result_dir / "targets"
        if not target_root.is_dir():
            continue
        for target in targets:
            reviewed = target_root / target / "reviewed_candidates.jsonl"
            if not reviewed.is_file():
                continue
            for candidate in _read_jsonl(reviewed):
                if _target_id(candidate) in {"", target}:
                    add_candidate(target, candidate)
    # A corrected site review supersedes old-instance rows for the same entry,
    # including old chains no longer present in the canonical contact set.
    for target, rows in candidates.items():
        updated_entries = {}
        for row in rows.values():
            entry = row.get('apo_pdb_id')
            updated_entries[entry] = max(updated_entries.get(entry,0), review_method_rank(row))
        candidates[target] = {k: r for k, r in rows.items()
                              if review_method_rank(r) == updated_entries[r.get('apo_pdb_id')]}
    return (
        {target: list(rows.values()) for target, rows in candidates.items()},
        result_rows,
    )


def _component_categories(component: Mapping[str, Any]) -> set[str]:
    categories = component.get("nearby_component_categories") or {}
    return {str(key) for key, values in categories.items() if values}


def review_method_rank(row):
    return {'official_site_common_frame_v1': 1, 'official_site_native_assembly_v2': 2}.get(row.get('review_method'), 0)


def classify_candidate(row: Mapping[str, Any]) -> str:
    if not row.get("sequence_pocket_eligible"):
        return "INELIGIBLE_SEQUENCE_OR_POCKET"
    component = row.get("component_screen") or {}
    if component.get("occupancy_decision") == "SITE_OCCUPIED_REJECT":
        return "REJECTED_SITE_OCCUPIED"
    if review_method_rank(row) and (
        row.get('contact_chain_mapping') or {}).get('status') != 'COMPLETE':
        return 'REVIEW_OCCUPANCY_OR_ASSEMBLY_UNRESOLVED'
    if not component.get("component_review_required", True):
        if (component.get('reference_coexisting_components')
                or (row.get('contact_chain_mapping') or {}).get('assembly_ids')
                or (row.get('contact_chain_mapping') or {}).get('mapped_site_only')):
            return 'READY_NATIVE_SITE_CONTEXT'
        return "READY_STRICT_CLEAN_SCREEN"

    comparison = row.get("comparison") or {}
    neighbors = (row.get('unmapped_polymer_neighbors', row.get('other_polymer_neighbors'))
                 if (row.get('contact_chain_mapping') or {}).get('status') == 'COMPLETE'
                 else row.get('other_polymer_neighbors'))
    mapped = comparison.get("mapped_pocket_occupancy") or {}
    mapped_empty = (
        mapped.get("status") == "MAPPED_POCKET_NONPOLYMER_EMPTY"
        and not (mapped.get("hits") or [])
        and not component.get('nearby_component_ids')
        and not component.get("substantial_overlap")
        and not (neighbors or [])
        and not (row.get("quality") or {}).get("alignment_ambiguous", True)
    )
    if mapped_empty:
        return "READY_MAPPED_POCKET_EMPTY"

    categories = _component_categories(component)
    simple = {
        "COMMON_CRYSTALLIZATION_ADDITIVE_OR_BUFFER",
        "METAL_OR_SIMPLE_ION_COFACTOR_REVIEW",
    }
    if (
        categories
        and categories.issubset(simple)
        and not component.get("substantial_overlap")
        and not (neighbors or [])
    ):
        return "CONDITIONAL_SIMPLE_COMPONENT_REVIEW"
    if component.get("substantial_overlap") or categories.intersection(
        {"ORGANIC_OR_OTHER_COMPONENT_REVIEW", "UNKNOWN_COMPONENT_REVIEW"}
    ):
        return "REVIEW_ORGANIC_OR_OVERLAPPING_COMPONENT"
    return "REVIEW_OCCUPANCY_OR_ASSEMBLY_UNRESOLVED"


_TIER_ORDER = {
    "READY_STRICT_CLEAN_SCREEN": 0,
    "READY_NATIVE_SITE_CONTEXT": 1,
    "READY_MAPPED_POCKET_EMPTY": 1,
    "CONDITIONAL_SIMPLE_COMPONENT_REVIEW": 2,
    "REVIEW_OCCUPANCY_OR_ASSEMBLY_UNRESOLVED": 3,
    "REVIEW_ORGANIC_OR_OVERLAPPING_COMPONENT": 4,
    "REJECTED_SITE_OCCUPIED": 5,
    "INELIGIBLE_SEQUENCE_OR_POCKET": 6,
}


def summarize_target(
    target: str,
    candidates: list[dict[str, Any]],
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    classified = [(classify_candidate(row), row) for row in candidates]
    classified.sort(key=lambda item: candidate_sort_key(item[1]))
    if classified:
        tier, best = classified[0]
    else:
        tier, best = "NO_CANDIDATE_EVIDENCE", None
    states = sorted({str(row.get("state") or "") for row in results if row.get("state")})
    errors = sorted(
        {str(value) for row in results for value in (row.get("errors") or [])}
    )
    issues = sorted(
        {str(value) for row in results for value in (row.get("issues") or [])}
    )
    if best is None and (errors or issues or "PROCESSING_INCOMPLETE" in states):
        tier = "PROCESSING_INCOMPLETE"
    return {
        "target_pdb_id": target,
        "readiness_tier": tier,
        "candidate_n": len(candidates),
        "eligible_candidate_n": sum(
            classify_candidate(row)
            not in {"INELIGIBLE_SEQUENCE_OR_POCKET", "REJECTED_SITE_OCCUPIED"}
            for row in candidates
        ),
        "best_candidate_id": best.get("candidate_id") if best else None,
        "best_apo_pdb_id": best.get("apo_pdb_id") if best else None,
        "best_apo_author_chain_id": best.get("apo_author_chain_id") if best else None,
        "source_states": states,
        "error_n": len(errors),
        "issue_n": len(issues),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--target-list", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"output already exists: {args.output_dir}")

    targets = load_targets(args.target_list)
    candidate_map, result_map = collect_result_dirs(args.result_dir, set(targets))
    rows = [
        summarize_target(target, candidate_map[target], result_map[target])
        for target in targets
    ]
    counts = Counter(row["readiness_tier"] for row in rows)
    strict = counts["READY_STRICT_CLEAN_SCREEN"]
    evidence_supported = strict + counts["READY_MAPPED_POCKET_EMPTY"]
    conditional = evidence_supported + counts["CONDITIONAL_SIMPLE_COMPONENT_REVIEW"]
    any_eligible = sum(row["eligible_candidate_n"] > 0 for row in rows)
    summary = {
        "dataset": args.dataset,
        "target_n": len(targets),
        "readiness_tiers": dict(sorted(counts.items())),
        "strict_clean_ready_n": strict,
        "evidence_supported_ready_n": evidence_supported,
        "conditional_simple_component_upper_n": conditional,
        "target_with_any_eligible_candidate_n": any_eligible,
        "unresolved_or_no_eligible_n": len(targets) - any_eligible,
        "semantics": {
            "strict_clean_ready_n": "Sequence/pocket eligible and current ASU pocket screen is empty.",
            "evidence_supported_ready_n": "Strict plus mapped-pocket-empty candidates for large apo/holo changes.",
            "conditional_simple_component_upper_n": "Adds only simple-ion/additive cases without substantial overlap; still requires policy review.",
            "not_formal_admission": True,
        },
        "result_dirs": [str(path.resolve()) for path in args.result_dir],
    }
    args.output_dir.mkdir(parents=True)
    _write_jsonl(args.output_dir / "per_target_readiness.jsonl", rows)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
