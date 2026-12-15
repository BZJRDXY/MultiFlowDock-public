#!/usr/bin/env python3
"""Create a non-destructive experimental-apo pair release from reviewed results.

Default admission is deliberately bounded to strict clean-pocket candidates and
mapped-pocket-empty candidates.  Simple-ion/additive candidates are emitted as
a separate conditional ledger unless explicitly enabled by policy.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.summarize_experimental_apo_readiness import (
    candidate_sort_key,
    classify_candidate,
    collect_result_dirs,
    load_targets,
)


DEFAULT_ACCEPTED_TIERS = frozenset(
    {"READY_STRICT_CLEAN_SCREEN", "READY_MAPPED_POCKET_EMPTY", "READY_NATIVE_SITE_CONTEXT"}
)
SIMPLE_COMPONENT_TIER = "CONDITIONAL_SIMPLE_COMPONENT_REVIEW"


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def finalize_target(
    target: str,
    candidates: list[dict[str, Any]],
    *,
    include_simple_components: bool,
    require_apo_path_exists: bool,
) -> tuple[str, dict[str, Any] | None, list[dict[str, Any]]]:
    ordered = sorted(candidates, key=candidate_sort_key)
    eligible_tiers = set(DEFAULT_ACCEPTED_TIERS)
    if include_simple_components:
        eligible_tiers.add(SIMPLE_COMPONENT_TIER)
    accepted = None
    for candidate in ordered:
        tier = classify_candidate(candidate)
        if tier not in eligible_tiers:
            continue
        apo_path = Path(str(candidate.get("apo_path") or ""))
        if require_apo_path_exists and not apo_path.is_file():
            continue
        accepted = dict(candidate)
        accepted.update(
            target_pdb_id=target,
            admission_tier=tier,
            admission_policy=(
                'native_site_context_rescue_v2' if candidate.get('review_method') == 'official_site_native_assembly_v2'
                else
                "clean_or_mapped_empty_plus_simple_component_v1"
                if include_simple_components
                else "clean_or_mapped_empty_v1"
            ),
        )
        break
    if accepted is not None:
        return "ACCEPTED_EXPERIMENTAL_APO", accepted, ordered
    if any(classify_candidate(row) == SIMPLE_COMPONENT_TIER for row in ordered):
        return "CONDITIONAL_SIMPLE_COMPONENT", None, ordered
    if any(row.get("sequence_pocket_eligible") for row in ordered):
        return "REVIEW_REQUIRED", None, ordered
    if ordered:
        return "NO_ELIGIBLE_CANDIDATE", None, ordered
    return "NO_CANDIDATE_EVIDENCE", None, ordered


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--target-list", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--include-simple-components", action="store_true")
    parser.add_argument("--require-apo-path-exists", action="store_true")
    parser.add_argument('--preserve-release', type=Path,
                        help='Keep previous accepted rows unchanged; examine only its unresolved targets')
    parser.add_argument('--require-new-export', action='store_true',
                        help='Only admit newly selected candidates with all three exported structure files')
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"output already exists: {args.output_dir}")

    targets = load_targets(args.target_list)
    preserved = {}
    if args.preserve_release:
        from tools.summarize_experimental_apo_readiness import _read_jsonl
        for row in _read_jsonl(args.preserve_release/'accepted_pairs.jsonl'):
            target = row['target_pdb_id']
            if target not in targets or target in preserved:
                raise ValueError(f'INVALID_PRESERVED_TARGET:{target}')
            preserved[target] = row
    candidate_map, result_map = collect_result_dirs(args.result_dir, set(targets)-set(preserved))
    accepted: list[dict[str, Any]] = []
    conditional: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    states: Counter[str] = Counter()
    for target in targets:
        if target in preserved:
            accepted.append(preserved[target])
            states['ACCEPTED_EXPERIMENTAL_APO'] += 1
            continue
        candidates = candidate_map[target]
        if args.require_new_export:
            candidates = [r for r in candidates if r.get('sample_dir') and all(
                (Path(r['sample_dir'])/name).is_file()
                for name in ('apo_protein.cif','holo_protein.cif','holo_ligand.sdf'))]
        state, selected, ordered = finalize_target(
            target,
            candidates,
            include_simple_components=args.include_simple_components,
            require_apo_path_exists=args.require_apo_path_exists,
        )
        if selected is None and args.require_new_export and candidate_map[target]:
            ordered = sorted(candidate_map[target], key=candidate_sort_key)
            state = ('REVIEW_REQUIRED' if any(r.get('sequence_pocket_eligible') for r in ordered)
                     else 'NO_ELIGIBLE_CANDIDATE')
        states[state] += 1
        if selected is not None:
            accepted.append(selected)
            continue
        compact = {
            "target_pdb_id": target,
            "release_state": state,
            "candidate_n": len(ordered),
            "candidate_tiers": dict(
                Counter(classify_candidate(row) for row in ordered)
            ),
            "best_candidate": ordered[0] if ordered else None,
            "export_required": args.require_new_export,
            "reviewed_candidate_n": len(candidate_map[target]),
            "reviewed_tiers": dict(Counter(classify_candidate(r) for r in candidate_map[target])),
            "errors": [e for r in result_map[target] for e in r.get('errors',[])],
            "issues": [e for r in result_map[target] for e in r.get('issues',[])],
            "warnings": [e for r in result_map[target] for e in r.get('warnings',[])],
            "source_result_states": sorted(
                {
                    str(row.get("state"))
                    for row in result_map[target]
                    if row.get("state")
                }
            ),
        }
        if state == "CONDITIONAL_SIMPLE_COMPONENT":
            conditional.append(compact)
        else:
            unresolved.append(compact)

    summary = {
        "dataset": args.dataset,
        "target_n": len(targets),
        "accepted_n": len(accepted),
        "preserved_accepted_n": len(preserved),
        "new_accepted_n": len(accepted)-len(preserved),
        "new_export_required": args.require_new_export,
        "conditional_simple_component_n": len(conditional),
        "unresolved_n": len(unresolved),
        "states": dict(sorted(states.items())),
        "admission_policy": ('preserved_release_plus_native_site_rescue_v2' if args.preserve_release else (
            "clean_or_mapped_empty_plus_simple_component_v1"
            if args.include_simple_components
            else "clean_or_mapped_empty_v1"
        )),
        "require_apo_path_exists": args.require_apo_path_exists,
        "limitations": [
            "Admission is based on reviewed ASU/mapped-pocket evidence; it is not a claim that every biological assembly was exhaustively enumerated.",
            "Simple-ion/additive candidates remain conditional by default.",
            "Source structures and prior result directories are not modified.",
        ],
        "result_dirs": [str(path.resolve()) for path in args.result_dir],
    }
    if len(accepted) + len(conditional) + len(unresolved) != len(targets):
        raise RuntimeError("TARGET_PARTITION_NOT_CLOSED")
    if len({row["target_pdb_id"] for row in accepted}) != len(accepted):
        raise RuntimeError("DUPLICATE_ACCEPTED_TARGET")

    args.output_dir.mkdir(parents=True)
    _write_jsonl(args.output_dir / "accepted_pairs.jsonl", accepted)
    _write_jsonl(
        args.output_dir / "conditional_simple_components.jsonl", conditional
    )
    _write_jsonl(args.output_dir / "unresolved_targets.jsonl", unresolved)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
