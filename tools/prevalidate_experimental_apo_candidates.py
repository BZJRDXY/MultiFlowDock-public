#!/usr/bin/env python3
"""Prevalidate downloaded experimental apo structures and requested chains."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from multiflowdock.experimental_apo_validation import (
    prevalidate_experimental_apo_candidates,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pdbbind-root", type=Path,
                        help="Include observed-sequence, pocket completeness and occupancy measurements.")
    args = parser.parse_args()
    summary = prevalidate_experimental_apo_candidates(
        candidate_root=args.candidate_root, output_dir=args.output_dir,
        pdbbind_root=args.pdbbind_root,
    )
    for key in (
        "candidate_link_n",
        "target_n",
        "unique_apo_pdb_entry_n",
        "unique_apo_pdb_chain_n",
        "raw_chain_precheck_pass_link_n",
        "raw_chain_precheck_failed_link_n",
        "target_with_at_least_one_raw_chain_precheck_pass_n",
    ):
        print(f"[{key.upper()}] {summary[key]}")
    print(f"[OUTPUT_DIR] {args.output_dir.resolve()}")
    print(f"[EXECUTION_STATUS] {summary['execution_status']}")
    print(f"[HOLO_COMPARISON_COUNTS] {summary['holo_comparison_counts']}")
    print("[PRIMARY_APO_SELECTED] False")
    print("[RAW_CHAIN_PREVALIDATION_COMPLETE]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
