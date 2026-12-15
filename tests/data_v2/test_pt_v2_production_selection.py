from __future__ import annotations

import json
from pathlib import Path

import pytest

from multiflowdock.data_v2.pt_production_selection import (
    FIXED_UNSUPPORTED_SEED_CHEMISTRY,
    PT_V2_PRODUCTION_SELECTION_CONTRACT,
    V7_PREFLIGHT_CONTRACT,
    freeze_pt_v2_production_manifests,
    verify_pt_v2_production_manifest_root,
)
from multiflowdock.data_v2_candidate.identity import (
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
)
from multiflowdock.data_v2.publication_paths import (
    SERVER_AUDIT_ROOT,
    SERVER_DATASET_PARENT,
    SERVER_PT_CACHE_PARENT,
    required_data_v2_publication_parent,
)


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )


def _fixture(tmp_path: Path) -> tuple[Path, list[Path]]:
    evidence = tmp_path / "v7"
    evidence.mkdir()
    roots = [tmp_path / "aid0", tmp_path / "aid1"]
    fixed_by_root = [FIXED_UNSUPPORTED_SEED_CHEMISTRY[:2], FIXED_UNSUPPORTED_SEED_CHEMISTRY[2:]]
    audit_rows: list[dict[str, object]] = []
    verification_rows: list[dict[str, object]] = []
    for root_index, (root, fixed_ids) in enumerate(zip(roots, fixed_by_root)):
        root.mkdir()
        root_uid = f"root-{root_index}"
        samples: list[dict[str, object]] = []
        ids = [f"admitted-{root_index}", f"blocked-{root_index}", *fixed_ids]
        for source_index, raw_id in enumerate(ids):
            sample_uid = f"sample-{root_index}-{raw_id}"
            samples.append(
                {"raw_sample_id": raw_id, "sample_uid": sample_uid}
            )
            blocked = raw_id.startswith("blocked-")
            audit_rows.append(
                {
                    "dataset": f"dataset-{root_index}",
                    "release": "frozen",
                    "root_build_uid": root_uid,
                    "root_index": root_index,
                    "source_index": source_index,
                    "raw_sample_id": raw_id,
                    "sample_uid": sample_uid,
                    "audit_status": "PASS",
                    "audit_reason": "",
                    "would_fail_current_pt_builder": blocked,
                    "would_fail_current_pt_builder_reasons": (
                        ["APO_HOLO_MAPPING_RATIO_BELOW_0P80"] if blocked else []
                    ),
                }
            )
        manifest_path = root / "root_manifest.json"
        _write_json(
            manifest_path,
            {
                "root_build_uid": root_uid,
                "dataset": f"dataset-{root_index}",
                "release": "frozen",
                "samples": samples,
            },
        )
        verification_rows.append(
            {
                "root_build_uid": root_uid,
                "root_manifest_sha256": sha256_file(manifest_path),
            }
        )
    summary = {
        "contract": V7_PREFLIGHT_CONTRACT,
        "execution_scope": "FULL_INVENTORY",
        "audit_inventory_complete": True,
        "sample_count": 8,
        "sample_pass_count": 8,
        "sample_fail_count": 0,
        "would_fail_current_pt_builder_count": 2,
        "mixed_smoke_eligible_pool_count": 6,
    }
    _write_json(evidence / "summary.json", summary)
    _write_jsonl(evidence / "sample_audit.jsonl", audit_rows)
    _write_json(
        evidence / "root_verification.json", {"roots": verification_rows}
    )
    hashes = {
        name: sha256_file(evidence / name)
        for name in (
            "summary.json",
            "sample_audit.jsonl",
            "root_verification.json",
        )
    }
    _write_json(
        evidence / "evidence_hashes.json",
        {
            "contract": V7_PREFLIGHT_CONTRACT,
            "semantic_file_sha256": hashes,
            "deterministic_content_tree_sha256": sha256_bytes(
                canonical_json_bytes(hashes)
            ),
        },
    )
    return evidence, roots


def test_freeze_production_selection_closes_two_roots(tmp_path: Path) -> None:
    evidence, roots = _fixture(tmp_path)
    outputs = [tmp_path / "production0", tmp_path / "production1"]
    result = freeze_pt_v2_production_manifests(
        v7_evidence_dir=evidence,
        aidocking_roots=roots,
        output_roots=outputs,
        producer_sha256="a" * 64,
        expected_total=8,
        expected_lightweight_blockers=2,
        expected_seed_unsupported=4,
        expected_admitted=2,
        allow_nonserver_output=True,
    )
    assert result["status"] == "FROZEN"
    assert result["counts"] == {
        "total": 8,
        "lightweight_blockers": 2,
        "seed_unsupported": 4,
        "admitted": 2,
        "excluded": 6,
    }
    for output, aidocking in zip(outputs, roots):
        verified = verify_pt_v2_production_manifest_root(output, aidocking)
        assert verified["status"] == "PASS"
        assert verified["n_admitted"] == 1
        assert verified["n_excluded"] == 3
        provenance = json.loads(
            (output / "production_manifest_provenance.json").read_text(
                encoding="utf-8"
            )
        )
        assert provenance["contract"] == PT_V2_PRODUCTION_SELECTION_CONTRACT
        assert provenance["v7_evidence"]["source_path_is_durable_dependency"] is False
        admitted = [
            json.loads(line)
            for line in (output / "production_manifest.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert admitted[0]["raw_sample_id"].startswith("admitted-")
        excluded = [
            json.loads(line)
            for line in (output / "exclusion_ledger.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert {row["exclusion_code"] for row in excluded} == {
            "FULL_FLEX_PROFILE_LIGHTWEIGHT_BLOCKER",
            "FULL_PT_UNSUPPORTED_SEED_CHEMISTRY",
        }


def test_selection_verifier_detects_manifest_tampering(tmp_path: Path) -> None:
    evidence, roots = _fixture(tmp_path)
    outputs = [tmp_path / "production0", tmp_path / "production1"]
    freeze_pt_v2_production_manifests(
        v7_evidence_dir=evidence,
        aidocking_roots=roots,
        output_roots=outputs,
        producer_sha256="b" * 64,
        expected_total=8,
        expected_lightweight_blockers=2,
        expected_seed_unsupported=4,
        expected_admitted=2,
        allow_nonserver_output=True,
    )
    with (outputs[0] / "production_manifest.jsonl").open(
        "a", encoding="utf-8"
    ) as handle:
        handle.write("{}\n")
    with pytest.raises(ValueError, match="SELECTION_HASH_MISMATCH"):
        verify_pt_v2_production_manifest_root(outputs[0], roots[0])


def test_pt_only_production_parent_is_datasets_cache() -> None:
    assert (
        required_data_v2_publication_parent("build-pt", "production")
        == SERVER_PT_CACHE_PARENT
    )
    assert (
        required_data_v2_publication_parent("build-aidocking", "production")
        == SERVER_DATASET_PARENT
    )
    assert (
        required_data_v2_publication_parent("build-pt", "audit")
        == SERVER_AUDIT_ROOT
    )
    assert (
        required_data_v2_publication_parent(
            "verify", "production", SERVER_PT_CACHE_PARENT / "formal_pt_root"
        )
        == SERVER_PT_CACHE_PARENT
    )


@pytest.mark.parametrize("case", ["root_changed", "v7_changed", "wrong_tree", "existing_output", "wrong_counts"])
def test_freeze_rejects_invalid_authority_without_publication(tmp_path: Path, case: str) -> None:
    evidence, roots = _fixture(tmp_path)
    outputs = [tmp_path / "production0", tmp_path / "production1"]
    options = {}
    if case == "root_changed":
        with (roots[0] / "root_manifest.json").open("a", encoding="utf-8") as handle:
            handle.write("\n")
    elif case == "v7_changed":
        with (evidence / "sample_audit.jsonl").open("a", encoding="utf-8") as handle:
            handle.write("\n")
    elif case == "wrong_tree":
        options["expected_v7_tree_sha256"] = "0" * 64
    elif case == "existing_output":
        outputs[0].mkdir()
        (outputs[0] / "user_asset.txt").write_text("preserve", encoding="utf-8")
    with pytest.raises((ValueError, FileExistsError)):
        freeze_pt_v2_production_manifests(
            v7_evidence_dir=evidence,
            aidocking_roots=roots,
            output_roots=outputs,
            producer_sha256="b" * 64,
            expected_total=8,
            expected_lightweight_blockers=2,
            expected_seed_unsupported=4,
            expected_admitted=3 if case == "wrong_counts" else 2,
            allow_nonserver_output=True,
            **options,
        )
    assert not outputs[1].exists()
    if case == "existing_output":
        assert (outputs[0] / "user_asset.txt").read_text(encoding="utf-8") == "preserve"
    else:
        assert not outputs[0].exists()
