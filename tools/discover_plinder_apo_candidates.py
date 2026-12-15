#!/usr/bin/env python3
"""Discover PLINDER experimental-apo candidates for PDBbind target PDB entries.

Read-only: this tool reads a target-ID list, a local PDBbind tree, and two local
PLINDER parquet files.  It writes candidate reports only; it never downloads or
modifies source data and never selects a final primary apo.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from multiflowdock.plinder_apo_discovery import discover_plinder_apo_candidates


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only discovery of PLINDER holo-system and experimental-apo candidates "
            "for PDBbind targets. PDB-ID equality is never treated as an exact complex match."
        )
    )
    parser.add_argument("--ids", type=Path, required=True, help="TXT file with PDB IDs.")
    parser.add_argument(
        "--pdbbind-root",
        type=Path,
        required=True,
        help="PDBbind root. Only this tree is inspected; no wider dataset scan is performed.",
    )
    parser.add_argument(
        "--plinder-root",
        type=Path,
        default=None,
        help=(
            "Optional PLINDER 2024-06/v2 root. Defaults annotation to "
            "index/annotation_table.parquet and apo links to links/apo_links.parquet."
        ),
    )
    parser.add_argument("--annotation-table", type=Path, default=None)
    parser.add_argument("--apo-links", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def _resolve_parquets(args: argparse.Namespace) -> tuple[Path, Path]:
    annotation = args.annotation_table
    apo_links = args.apo_links
    if args.plinder_root is not None:
        if annotation is None:
            annotation = args.plinder_root / "index" / "annotation_table.parquet"
        if apo_links is None:
            # The user's local copy is intentionally named this way even though the
            # real 2024-06/v2 remote object is links/kind=apo/links.parquet.
            apo_links = args.plinder_root / "links" / "apo_links.parquet"
    if annotation is None or apo_links is None:
        raise ValueError(
            "PLINDER_PARQUETS_UNRESOLVED: provide --plinder-root or both "
            "--annotation-table and --apo-links"
        )
    return annotation, apo_links


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    annotation, apo_links = _resolve_parquets(args)
    summary = discover_plinder_apo_candidates(
        ids_path=args.ids,
        pdbbind_root=args.pdbbind_root,
        annotation_parquet=annotation,
        apo_links_parquet=apo_links,
        output_dir=args.output_dir,
    )
    counts = summary["counts"]
    print(f"[TARGET_N] {counts['input_target_n']}")
    print(f"[PLINDER_PDB_HIT_TARGET_N] {counts['plinder_pdb_hit_target_n']}")
    print(f"[SYSTEM_CANDIDATE_N] {counts['system_candidate_n']}")
    print(f"[APO_JOIN_SYSTEM_CANDIDATE_N] {counts['apo_join_system_candidate_n']}")
    print(f"[AMBIGUOUS_MAPPING_TARGET_N] {counts['system_mapping_ambiguous_target_n']}")
    print(f"[TARGET_WITH_APO_CANDIDATE_N] {counts['target_with_apo_candidate_n']}")
    print(f"[APO_LINK_N] {counts['apo_link_n']}")
    print(f"[OUTPUT_DIR] {Path(args.output_dir).resolve()}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"[PLINDER_APO_DISCOVERY_FAILED] {type(error).__name__}:{error}", file=sys.stderr)
        raise
