from __future__ import annotations

import argparse
import json

from multiflowdock.data_v2_candidate.apobind_authority_sources import (
    RCSB_ENTRY_MMCIF_BASE_URL,
    prepare_apobind_authority_sources,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Download fixed-manifest APObind entry mmCIF files, generate "
            "entry_index.tsv, and extract a bounded CCD subset."
        )
    )
    parser.add_argument("--fixed-sample-manifest", required=True)
    parser.add_argument("--components-cif-gz", required=True)
    parser.add_argument(
        "--expected-components-sha256",
        default="",
        help="Optional frozen SHA256 for the consolidated wwPDB CCD snapshot.",
    )
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--timeout-sec", type=float, default=60.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument(
        "--entry-download-base-url",
        default=RCSB_ENTRY_MMCIF_BASE_URL,
    )
    args = parser.parse_args()
    result = prepare_apobind_authority_sources(
        fixed_sample_manifest=args.fixed_sample_manifest,
        components_cif_gz=args.components_cif_gz,
        output_root=args.output_root,
        workers=args.workers,
        base_url=args.entry_download_base_url,
        timeout_sec=args.timeout_sec,
        retries=args.retries,
        expected_components_sha256=args.expected_components_sha256,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
