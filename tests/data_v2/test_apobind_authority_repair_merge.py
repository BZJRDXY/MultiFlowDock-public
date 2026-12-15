from __future__ import annotations

import json
import csv
from pathlib import Path

from tools import merge_apobind_authority_repair as merge_tool


def _write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_repair_merge_preserves_universe_and_replaces_only_repaired_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    base_manifest = tmp_path / "base_authority.jsonl"
    repair_manifest = tmp_path / "repair_authority.jsonl"
    base_failures = tmp_path / "base_failures.jsonl"
    repair_failures = tmp_path / "repair_failures.jsonl"
    repair_fixed = tmp_path / "repair_fixed.txt"
    closure = tmp_path / "closure.tsv"
    _write_jsonl(base_manifest, [{"raw_sample_id": "1aaa"}])
    _write_jsonl(repair_manifest, [{"raw_sample_id": "1bbb"}])
    _write_jsonl(
        base_failures,
        [
            {"sample_id": "1bbb", "reason": "repairable"},
            {
                "sample_id": "1ccc",
                "reason": "conflict",
                "stereo_disposition": "CONFLICT",
            },
        ],
    )
    _write_jsonl(repair_failures, [])
    repair_fixed.write_text("1bbb\n", encoding="utf-8")
    with closure.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            delimiter="\t",
            fieldnames=[
                "sample_id",
                "p0_status",
                "p05_status",
                "component_code",
                "component_instance_uid",
            ],
        )
        writer.writeheader()
        for sample_id in ("1aaa", "1bbb", "1ccc"):
            writer.writerow(
                {
                    "sample_id": sample_id,
                    "p0_status": "RECOVERABLE_UNIQUE",
                    "p05_status": "",
                    "component_code": "LIG",
                    "component_instance_uid": "LIG:A:1:_",
                }
            )

    def fake_load(path: str | Path):
        rows = merge_tool._jsonl(Path(path))
        return {str(row["raw_sample_id"]): object() for row in rows}

    monkeypatch.setattr(merge_tool, "load_authority_manifest", fake_load)
    output = tmp_path / "merged"
    summary = merge_tool.merge_authority_repair(
        base_manifest=base_manifest,
        base_failures=base_failures,
        repair_manifest=repair_manifest,
        repair_failures=repair_failures,
        repair_fixed_manifest=repair_fixed,
        historical_closure_tsv=closure,
        output_root=output,
    )
    assert summary["status"] == "PASS_WITH_EXCLUSIONS"
    assert summary["original_selected_n"] == 3
    assert summary["final_pass_n"] == 2
    assert summary["final_fail_n"] == 1
    assert summary["excluded_stereo_conflict_n"] == 1
    assert summary["unresolved_n"] == 0
    final_ids = {
        row["raw_sample_id"] for row in merge_tool._jsonl(output / "authority_manifest.jsonl")
    }
    assert final_ids == {"1aaa", "1bbb"}
