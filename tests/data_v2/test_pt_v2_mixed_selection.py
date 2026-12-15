from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from tools import prepare_pt_v2_mixed132_manifests as selection_tool


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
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


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_mixed_selection_builds_64_and_keeps_fixed4_as_unsupported(
    tmp_path: Path, monkeypatch
) -> None:
    evidence = tmp_path / "v7"
    output = tmp_path / "selection"
    evidence.mkdir()
    roots = [tmp_path / "root0", tmp_path / "root1"]
    positive: list[dict[str, object]] = []
    negative: list[dict[str, object]] = []
    verification_rows: list[dict[str, object]] = []

    for root_index, root in enumerate(roots):
        root.mkdir()
        root_uid = f"root-uid-{root_index}"
        samples: list[dict[str, object]] = []
        for row_index in range(32):
            raw_id = f"positive-{root_index}-{row_index}"
            sample_uid = f"sample-positive-{root_index}-{row_index}"
            samples.append({"raw_sample_id": raw_id, "sample_uid": sample_uid})
            positive.append(
                {
                    "root_build_uid": root_uid,
                    "raw_sample_id": raw_id,
                    "sample_uid": sample_uid,
                }
            )
        for row_index in range(32):
            raw_id = f"negative-{root_index}-{row_index}"
            sample_uid = f"sample-negative-{root_index}-{row_index}"
            samples.append({"raw_sample_id": raw_id, "sample_uid": sample_uid})
            negative.append(
                {
                    "root_build_uid": root_uid,
                    "raw_sample_id": raw_id,
                    "sample_uid": sample_uid,
                    "would_fail_current_pt_builder_reasons": ["EXPECTED_FAILURE"],
                }
            )
        if root_index == 0:
            for raw_id in selection_tool.FIXED4:
                samples.append(
                    {
                        "raw_sample_id": raw_id,
                        "sample_uid": f"sample-{raw_id}",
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
                "root_manifest_sha256": _sha256(manifest_path),
            }
        )

    _write_jsonl(evidence / "mixed_smoke_manifest.jsonl", positive)
    _write_jsonl(evidence / "mixed_smoke_negative_controls.jsonl", negative)
    _write_json(evidence / "root_verification.json", {"roots": verification_rows})

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_pt_v2_mixed132_manifests.py",
            "--v7-evidence-dir",
            str(evidence),
            "--aidocking-root",
            str(roots[0]),
            "--aidocking-root",
            str(roots[1]),
            "--output-dir",
            str(output),
        ],
    )
    assert selection_tool.main() == 0

    summary = json.loads((output / "selection_summary.json").read_text(encoding="utf-8"))
    assert summary["contract"] == "coflowdock-pt-v2-mixed128-plus4-unsupported-selection-v2"
    assert summary["n_positive_build"] == 64
    assert summary["n_negative_fail_closed"] == 64
    assert summary["n_torsion_fixed4_seed_unsupported"] == 4
    assert summary["n_total_evidence_rows"] == 132

    unsupported = [
        json.loads(line)
        for line in (output / "unsupported_seed_chemistry4.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert [row["raw_sample_id"] for row in unsupported] == list(selection_tool.FIXED4)
    assert {
        row["preflight_pt_builder_admission"] for row in unsupported
    } == {"FULL_PT_UNSUPPORTED_SEED_CHEMISTRY"}

    built_ids = {
        json.loads(line)["raw_sample_id"]
        for line in (output / "positive64_all_roots.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    }
    assert built_ids.isdisjoint(selection_tool.FIXED4)
