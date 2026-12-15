from __future__ import annotations

import argparse
import json

from multiflowdock.data_v2.scientific_audit import (
    audit_pt_v2_scientific_contract,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only PT V2 scientific audit: ligand torsion reachability, "
            "protein frame/chi coverage and oracle replay, peptide continuity, "
            "stable-core fallback, atom order, and mask consistency."
        )
    )
    parser.add_argument("--pt-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--fixed-sample-manifest", default="")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--peptide-fracture-cutoff", type=float, default=2.0)
    args = parser.parse_args()
    result = audit_pt_v2_scientific_contract(
        pt_root=args.pt_root,
        output_dir=args.output_dir,
        fixed_sample_manifest=args.fixed_sample_manifest or None,
        workers=args.workers,
        limit=args.limit,
        peptide_fracture_cutoff=args.peptide_fracture_cutoff,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result["status"] == "PASS" else 3


if __name__ == "__main__":
    raise SystemExit(main())

