#!/usr/bin/env python3
"""Build a unified candidate ledger for the PDBbind time-split targets."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from multiflowdock.experimental_apo_ledger import build_experimental_apo_candidate_ledger


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--apobind-root", type=Path, required=True)
    parser.add_argument("--apo2mol-root", type=Path, required=True)
    parser.add_argument("--plinder-report-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = build_experimental_apo_candidate_ledger(
        ids_path=args.ids,
        apobind_root=args.apobind_root,
        apo2mol_root=args.apo2mol_root,
        plinder_report_dir=args.plinder_report_dir,
        output_dir=args.output_dir,
    )
    for key in (
        "target_n",
        "target_with_existing_complete_pair_n",
        "target_with_only_plinder_candidate_n",
        "target_without_current_candidate_n",
        "existing_complete_pair_candidate_n",
        "plinder_link_candidate_n",
    ):
        print(f"[{key.upper()}] {result[key]}")
    print(f"[OUTPUT_DIR] {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
