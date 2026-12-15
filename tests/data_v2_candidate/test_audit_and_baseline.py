import json
from pathlib import Path

from multiflowdock.data_v2_candidate.audit import run_candidate_audit
from multiflowdock.data_v2_candidate.baseline_reproduction import reproduce
from multiflowdock.data_v2_candidate.discovery import DatasetKind


def test_candidate_audit_outputs_are_bounded_and_hashed(tmp_path, synthetic_roots, authoritative_fixture):
    legacy = tmp_path / "legacy"
    legacy_sample = legacy / "1abc"
    legacy_sample.mkdir(parents=True)
    # Reuse source as a deterministic legacy comparison fixture.
    (legacy_sample / "ligand.sdf").write_bytes(
        (synthetic_roots["apobind"] / "1abc" / "1abc_ligand.sdf").read_bytes()
    )
    out = tmp_path / "audit_out"
    summary = run_candidate_audit(
        dataset=DatasetKind.APOBIND,
        release="fixture",
        raw_root=synthetic_roots["apobind"],
        legacy_root=legacy,
        entry_index_tsv=authoritative_fixture["index"],
        ccd_root=authoritative_fixture["ccd_root"],
        output_dir=out,
        allow_test_output_root=True,
    )
    assert summary["total"] == 3
    assert sum(summary["mutually_exclusive_reason_taxonomy"].values()) == 3
    assert len(summary["payload_hashes"]["candidate_manifest_rows_sha256"]) == 64
    assert (out / "candidate_audit_manifest.tsv").is_file()
    assert (out / "candidate_audit_manifest.jsonl").is_file()
    hashes = json.loads((out / "evidence_hashes.json").read_text())
    assert "summary.json" in hashes
    assert (out / "candidate_audit_manifest.jsonl").stat().st_size < 100_000


def test_missing_server_data_reports_not_evaluated(tmp_path):
    out = tmp_path / "missing_audit"
    summary = run_candidate_audit(
        dataset=DatasetKind.APO2MOL,
        release="missing",
        raw_root=tmp_path / "does_not_exist",
        output_dir=out,
        allow_test_output_root=True,
    )
    assert summary["truth_status"] == "NOT_EVALUATED_MISSING_SOURCE"
    assert summary["total"] == 0


def test_fixed_manifest_discovers_and_hashes_only_selected_samples(
    tmp_path, synthetic_roots
):
    manifest = tmp_path / "fixed.jsonl"
    manifest.write_text('{"raw_sample_id":"good_a2m"}\n', encoding="utf-8")
    out = tmp_path / "fixed_audit"
    summary = run_candidate_audit(
        dataset=DatasetKind.APO2MOL,
        release="fixture-fixed",
        raw_root=synthetic_roots["apo2mol"],
        fixed_sample_manifest=manifest,
        output_dir=out,
        allow_test_output_root=True,
        cpu_workers=2,
    )
    assert summary["raw_directory_total"] == 3
    assert summary["total"] == 1
    rows = [
        json.loads(line)
        for line in (out / "candidate_audit_manifest.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [row["raw_sample_id"] for row in rows] == ["good_a2m"]


def test_apobind_source_only_defers_expensive_residue_mapping(
    tmp_path, synthetic_roots
):
    out = tmp_path / "source_only_audit"
    summary = run_candidate_audit(
        dataset=DatasetKind.APOBIND,
        release="fixture-source-only",
        raw_root=synthetic_roots["apobind"],
        output_dir=out,
        allow_test_output_root=True,
        cpu_workers=1,
        protein_mapping_mode="source_only",
    )
    assert summary["total"] == 3
    rows = [
        json.loads(line)
        for line in (out / "protein_source_mapping.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert all(
        row["raw_mapping_status"]
        == "NOT_EVALUATED_DEFERRED_TO_PROTEIN_FIXED_MANIFEST_AUDIT"
        for row in rows
    )


def test_parallel_audit_supervisor_completes_and_preserves_denominator(
    tmp_path, synthetic_roots
):
    out = tmp_path / "parallel_supervisor_audit"
    summary = run_candidate_audit(
        dataset=DatasetKind.APO2MOL,
        release="fixture-parallel-supervisor",
        raw_root=synthetic_roots["apo2mol"],
        output_dir=out,
        allow_test_output_root=True,
        cpu_workers=2,
        worker_stall_timeout_sec=30.0,
        slow_sample_sec=0.0,
    )
    assert summary["total"] == 3
    assert summary["audit_timeout_count"] == 0
    rows = [
        json.loads(line)
        for line in (out / "candidate_audit_manifest.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(rows) == 3
    assert all(row["audit_status"] == "PASS" for row in rows)


def test_parallel_audit_stall_timeout_is_structured_and_continues(
    tmp_path, synthetic_roots
):
    out = tmp_path / "parallel_timeout_audit"
    summary = run_candidate_audit(
        dataset=DatasetKind.APO2MOL,
        release="fixture-parallel-timeout",
        raw_root=synthetic_roots["apo2mol"],
        output_dir=out,
        allow_test_output_root=True,
        cpu_workers=2,
        worker_stall_timeout_sec=0.001,
    )
    assert summary["total"] == 3
    assert summary["audit_timeout_count"] == 3
    assert summary["truth_status"] == "CANDIDATE_AUDIT_COMPLETED_WITH_TIMEOUTS"
    rows = [
        json.loads(line)
        for line in (out / "candidate_audit_manifest.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(rows) == 3
    assert all(row["reason_code"] == "AUDIT_SAMPLE_TIMEOUT" for row in rows)


def test_baseline_findings_reproduced():
    repo = Path(__file__).resolve().parents[2]
    rows = reproduce(repo)
    by_id = {x["check_id"]: x for x in rows}
    assert by_id["DATA_BASE_001"]["status"] == "REPRODUCED_ON_BASELINE"
    assert by_id["DATA_BASE_004"]["status"] == "REPRODUCED_ON_BASELINE"
    assert by_id["DATA_BASE_008"]["status"] == "REPRODUCED_ON_BASELINE"
    assert by_id["DATA_BASE_012"]["status"] == "REPRODUCED_ON_BASELINE"


def test_candidate_audit_is_deterministic_for_fixed_sources(tmp_path, synthetic_roots, authoritative_fixture):
    from multiflowdock.data_v2_candidate.identity import canonical_tree_hash

    legacy = tmp_path / "legacy_repeat"
    sample = legacy / "1abc"
    sample.mkdir(parents=True)
    (sample / "ligand.sdf").write_bytes(
        (synthetic_roots["apobind"] / "1abc" / "1abc_ligand.sdf").read_bytes()
    )
    out1 = tmp_path / "audit_repeat_1"
    out2 = tmp_path / "audit_repeat_2"
    kwargs = dict(
        dataset=DatasetKind.APOBIND,
        release="fixture-repeat",
        raw_root=synthetic_roots["apobind"],
        legacy_root=legacy,
        entry_index_tsv=authoritative_fixture["index"],
        ccd_root=authoritative_fixture["ccd_root"],
        allow_test_output_root=True,
    )
    run_candidate_audit(output_dir=out1, **kwargs)
    run_candidate_audit(output_dir=out2, **kwargs)
    assert canonical_tree_hash(out1) == canonical_tree_hash(out2)
