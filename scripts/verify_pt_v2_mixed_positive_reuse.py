"""Read-only validation of positive PT roots before resuming a mixed smoke.

Only the new audit directory receives evidence. Published samples are neither
copied nor repaired; the runner links them after both roots pass this check.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from multiflowdock.chemistry.torsion_v2.conformer import CanonicalConformerProtocol
from multiflowdock.chemistry.torsion_v2.reachability import ReachabilityProtocol
from multiflowdock.chemistry.torsion_v2.schema import TORSION_V2_SCHEMA_VERSION
from multiflowdock.chemistry.torsion_v2.topology import resolve_torsion_v2_protocol
from multiflowdock.data_v2.contracts import BuildProfile, PT_V2_CONTRACT
from multiflowdock.data_v2.pt_schema_v2 import (
    LIGAND_TORSION_TARGET_PROTOCOL,
    LIGAND_STATIC_CHEMISTRY_PROTOCOL, PROTEIN_GEOMETRY_INPUT_PROTOCOL,
    PROTEIN_ENDPOINT_TARGET_PROTOCOL, TARGET_ALIGNMENT_PROTOCOL,
)
from multiflowdock.data_v2_candidate.identity import sha256_file
from scripts.build_coflowdock_data_v2 import _verify_pt_root


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _check_root_contract(manifest: dict, selection: Path) -> None:
    conformer = CanonicalConformerProtocol()
    torsion = resolve_torsion_v2_protocol()
    expected_protocols = {
        "pt": PT_V2_CONTRACT,
        "canonical_conformer": conformer.payload(),
        "torsion": {"schema_version": TORSION_V2_SCHEMA_VERSION,
                    "protocol": torsion.payload(), "protocol_signature": torsion.signature()},
        "reachability": ReachabilityProtocol(optimizer_seed=int(conformer.random_seed)).payload(),
        "ligand_static_chemistry": LIGAND_STATIC_CHEMISTRY_PROTOCOL,
        "ligand_torsion_target": LIGAND_TORSION_TARGET_PROTOCOL,
        "protein_geometry_input": PROTEIN_GEOMETRY_INPUT_PROTOCOL,
        "protein_endpoint_target": PROTEIN_ENDPOINT_TARGET_PROTOCOL,
        "target_alignment_gauge": TARGET_ALIGNMENT_PROTOCOL,
    }
    bundle = manifest["root_protocol_bundle"]
    for key, expected in expected_protocols.items():
        if bundle.get(key) != expected:
            raise ValueError(f"POSITIVE_REUSE_PROTOCOL_MISMATCH:{key}")
    rows = [json.loads(line) for line in selection.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    expected_ids = [(r["raw_sample_id"], r["sample_uid"]) for r in rows]
    actual_ids = [(r["raw_sample_id"], r["sample_uid"]) for r in manifest["samples"]]
    if (len(set(expected_ids)) != len(rows) or sorted(actual_ids) != sorted(expected_ids)
            or manifest.get("fixed_sample_manifest_sha256") != sha256_file(selection)
            or manifest.get("n_failed") != 0
            or manifest.get("n_published") != len(rows)
            or manifest.get("profile") != BuildProfile.GENERATOR_TRAINING.value
            or any(r.get("root_build_uid") != manifest.get("aidocking_root_build_uid") for r in rows)):
        raise ValueError("POSITIVE_REUSE_SELECTION_OR_PROFILE_MISMATCH")


def verify_positive_reuse(source: Path, run: Path) -> dict:
    source, run = source.resolve(), run.resolve()
    if source == run:
        raise ValueError("POSITIVE_REUSE_REQUIRES_NEW_AUDIT_RUN")
    old, new = _json(source / "run_contract.json"), _json(run / "run_contract.json")
    for key in ("contract", "positive_count", "negative_fail_closed_count", "seed_unsupported_count",
                "aidocking_roots", "v7_evidence", "frozen_trunk", "esm_model", "publication_scope"):
        if key not in old or old[key] != new.get(key):
            raise ValueError(f"POSITIVE_REUSE_RUN_CONTRACT_MISMATCH:{key}")
    if (source / "source_hashes.txt").read_bytes() != (run / "source_hashes.txt").read_bytes():
        raise ValueError("POSITIVE_REUSE_TRUNK_OR_ESM_HASH_MISMATCH")
    # Preserve old code evidence alongside the current audit code snapshot.
    source_snapshot = source / "source_code_hashes.json"
    _json(source_snapshot)
    verified = []
    for index in (0, 1):
        selection = run / "selection" / f"positive64_root{index}.jsonl"
        previous = source / "selection" / selection.name
        if selection.read_bytes() != previous.read_bytes():
            raise ValueError(f"POSITIVE_REUSE_MANIFEST_CHANGED:root={index}")
        root = source / f"positive_root{index}" / "pt_v2"
        manifest = _json(root / "root_manifest.json")
        _check_root_contract(manifest, selection)
        print(f"[POSITIVE_REUSE_VERIFY_START] root={index} path={root}", flush=True)
        counts = _verify_pt_root(root, BuildProfile.GENERATOR_TRAINING)
        verified.append({"root": str(root), "root_index": index,
                         "root_manifest_sha256": sha256_file(root / "root_manifest.json"), **counts})
        print(f"[POSITIVE_REUSE_VERIFY_PASS] root={index} counts={counts}", flush=True)
    if sum(r["n_training_samples_verified"] for r in verified) != 64:
        raise ValueError("POSITIVE_REUSE_TOTAL_NOT_64")
    previous_negative_reports = []
    for index in (0, 1):
        path = source / f"negative_root{index}/pt_v2/build_report.json"
        if path.is_file():
            previous_negative_reports.append({"root_index": index,
                                              "sha256": sha256_file(path), "report": _json(path)})
    return {"source_run": str(source), "reuse": "VERIFIED_READ_ONLY",
            "original_code_snapshot": _json(source_snapshot),
            "original_code_snapshot_sha256": sha256_file(source_snapshot), "roots": verified,
            "previous_negative_reports_not_reused_as_pass": previous_negative_reports}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    run = Path(args.run).resolve()
    output = run / "positive_reuse.json"
    if output.exists():
        raise FileExistsError(output)
    report = verify_positive_reuse(Path(args.source_run), run)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
