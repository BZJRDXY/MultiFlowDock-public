from __future__ import annotations

import json
from pathlib import Path

import pytest

from multiflowdock.data_v2.pt_builder import (
    _archive_previous_pt_v2_build_report,
    _collect_parallel_pt_v2_results,
    _pt_v2_worker_resources,
)
from multiflowdock.data_v2_candidate.identity import sha256_file


def _row(uid: str, raw_id: str) -> dict[str, str]:
    return {
        "sample_uid": uid,
        "build_uid": f"build:{uid}",
        "raw_sample_id": raw_id,
        "sample_directory": raw_id,
        "sample_manifest_sha256": "0" * 64,
    }


def test_pt_worker_resources_expand_devices_without_changing_protocol() -> None:
    resources = _pt_v2_worker_resources(
        devices=("cuda:0", "cuda:1"),
        workers_per_device=2,
        sample_count=10,
        esm_model_path=Path("model.pt"),
        esm_model_sha256="a" * 64,
        esm_protocol={
            "layer": -1,
            "model_dtype": "fp16",
            "output_dtype": "fp16",
            "chunk_len": 1022,
            "overlap": 128,
        },
    )
    assert [row["device"] for row in resources] == [
        "cuda:0",
        "cuda:0",
        "cuda:1",
        "cuda:1",
    ]
    assert [row["worker_slot"] for row in resources] == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="BASE_DEVICES_MUST_BE_UNIQUE"):
        _pt_v2_worker_resources(
            devices=("cuda:0", "cuda:0"),
            workers_per_device=1,
            sample_count=2,
            esm_model_path=Path("model.pt"),
            esm_model_sha256="a" * 64,
            esm_protocol={},
        )


def test_parallel_results_restore_frozen_manifest_order() -> None:
    sample_dirs = [Path("/source/a"), Path("/source/b")]
    # Deliberately insert completion B before completion A.
    envelopes = {
        "2:uid-b": {
            "status": "OK",
            "value": {"row": _row("uid-b", "b"), "elapsed_sec": 2.0},
        },
        "1:uid-a": {
            "status": "OK",
            "value": {"row": _row("uid-a", "a"), "elapsed_sec": 1.0},
        },
    }
    rows, failures, elapsed = _collect_parallel_pt_v2_results(
        sample_dirs=sample_dirs,
        selected_source_uids=["uid-a", "uid-b"],
        envelopes=envelopes,
        sample_timeout_sec=60.0,
    )
    assert [row["sample_uid"] for row in rows] == ["uid-a", "uid-b"]
    assert failures == []
    assert elapsed == [1.0, 2.0]


def test_parallel_failure_taxonomy_is_fail_closed() -> None:
    rows, failures, _ = _collect_parallel_pt_v2_results(
        sample_dirs=[Path("/source/a")],
        selected_source_uids=["uid-a"],
        envelopes={
            "1:uid-a": {
                "status": "TIMEOUT",
                "stage": "PT_SAMPLE:a",
            }
        },
        sample_timeout_sec=123.0,
    )
    assert rows == []
    assert failures == [
        {
            "sample_dir": str(Path("/source/a")),
            "reason": (
                "TimeoutError:PT_V2_SAMPLE_TIMEOUT:"
                "stage=PT_SAMPLE:a:timeout_sec=123"
            ),
        }
    ]


def test_recovery_archives_previous_build_report_exactly(tmp_path: Path) -> None:
    root = tmp_path / "pt_v2"
    root.mkdir()
    report = root / "build_report.json"
    report.write_text(json.dumps({"n_failed": 1}), encoding="utf-8")
    digest = sha256_file(report)
    with pytest.raises(RuntimeError, match="USE_RECOVER_INCOMPLETE"):
        _archive_previous_pt_v2_build_report(
            root,
            recover_incomplete=False,
        )
    archived = _archive_previous_pt_v2_build_report(
        root,
        recover_incomplete=True,
    )
    assert archived["build_report.json_sha256"] == digest
    history = root / archived["build_report.json"]
    assert history.is_file()
    assert sha256_file(history) == digest
    assert not report.exists()
