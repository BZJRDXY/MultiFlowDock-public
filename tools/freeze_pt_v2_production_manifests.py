#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from multiflowdock.data_v2.pt_production_selection import (
    FROZEN_V7_CONTENT_TREE_SHA256,
    freeze_pt_v2_production_manifests,
)
from multiflowdock.data_v2_candidate.identity import sha256_file


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze the two root-bound full PT V2 production manifests from "
            "the complete V7 lightweight evidence without recomputing V7."
        )
    )
    parser.add_argument("--v7-evidence-dir", required=True)
    parser.add_argument("--aidocking-root", action="append", required=True)
    parser.add_argument("--output-root", action="append", required=True)
    parser.add_argument(
        "--allow-nonserver-output",
        action="store_true",
        help="Test-only escape hatch; forbidden in the formal server command.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    result = freeze_pt_v2_production_manifests(
        v7_evidence_dir=args.v7_evidence_dir,
        aidocking_roots=args.aidocking_root,
        output_roots=args.output_root,
        producer_sha256=sha256_file(Path(__file__).resolve()),
        expected_v7_tree_sha256=FROZEN_V7_CONTENT_TREE_SHA256,
        allow_nonserver_output=bool(args.allow_nonserver_output),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    print(
        "[PASS] PT V2 production manifests frozen "
        f"admitted={result['counts']['admitted']} "
        f"excluded={result['counts']['excluded']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
