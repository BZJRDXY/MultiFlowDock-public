from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import pytest

from multiflowdock.experimental_apo_download import (
    download_plinder_only_apo_entries,
    select_plinder_only_apo_entries,
)


def _write_ledger(root: Path) -> None:
    (root / "summary.json").write_text('{"target_n": 3}\n', encoding="utf-8")
    with (root / "target_summary.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            delimiter="\t",
            fieldnames=(
                "target_pdb_id",
                "existing_complete_pair_n",
                "plinder_link_n",
            ),
        )
        writer.writeheader()
        writer.writerows(
            [
                {"target_pdb_id": "1aaa", "existing_complete_pair_n": 0, "plinder_link_n": 2},
                {"target_pdb_id": "2bbb", "existing_complete_pair_n": 1, "plinder_link_n": 1},
                {"target_pdb_id": "3ccc", "existing_complete_pair_n": 0, "plinder_link_n": 1},
            ]
        )
    rows = [
        {"target_pdb_id": "1aaa", "apo_pdb_id_hint": "4ddd", "apo_chain_id_hint": "A", "reference_system_id": "1aaa__1", "candidate_id": "a"},
        {"target_pdb_id": "1aaa", "apo_pdb_id_hint": "5eee", "apo_chain_id_hint": "B", "reference_system_id": "1aaa__1", "candidate_id": "b"},
        {"target_pdb_id": "2bbb", "apo_pdb_id_hint": "6fff", "apo_chain_id_hint": "A", "reference_system_id": "2bbb__1", "candidate_id": "c"},
        {"target_pdb_id": "3ccc", "apo_pdb_id_hint": "4ddd", "apo_chain_id_hint": "C", "reference_system_id": "3ccc__1", "candidate_id": "d"},
    ]
    (root / "plinder_apo_candidates.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def test_selects_only_targets_without_existing_pair_and_deduplicates_pdb(tmp_path: Path):
    _write_ledger(tmp_path)
    entries = select_plinder_only_apo_entries(tmp_path)
    assert [entry["apo_pdb_id"] for entry in entries] == ["4ddd", "5eee"]
    assert entries[0]["target_n"] == 2
    assert {link["target_pdb_id"] for link in entries[0]["links"]} == {"1aaa", "3ccc"}


def test_unvalidated_existing_pair_does_not_hide_plinder_alternatives(tmp_path):
    _write_ledger(tmp_path)
    entries = select_plinder_only_apo_entries(tmp_path, include_existing_targets=True)
    assert {link['target_pdb_id'] for entry in entries for link in entry['links']} == {
        '1aaa', '2bbb', '3ccc'}


def test_download_collects_failures_and_is_resumable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    _write_ledger(ledger)
    output = tmp_path / "raw"

    calls: list[str] = []

    def fake_download(**kwargs):
        entry_id = kwargs["entry_id"]
        calls.append(entry_id)
        if entry_id == "5eee" and calls.count(entry_id) == 1:
            raise RuntimeError("synthetic failure")
        destination = kwargs["destination"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(destination, "wt", encoding="utf-8") as handle:
            handle.write(f"data_{entry_id}\n_entry.id {entry_id}\n")
        return {
            "pdb_entry_id": entry_id,
            "entry_mmcif_path": str(destination),
            "entry_mmcif_sha256": "test",
            "entry_mmcif_size": destination.stat().st_size,
            "reused": False,
        }

    monkeypatch.setattr(
        "multiflowdock.experimental_apo_download._download_one_entry", fake_download
    )
    first = download_plinder_only_apo_entries(
        ledger_dir=ledger, output_root=output, workers=2
    )
    assert first["ready_n"] == 1
    assert first["failed_apo_pdb_ids"] == ["5eee"]

    second = download_plinder_only_apo_entries(
        ledger_dir=ledger, output_root=output, workers=2
    )
    assert second["ready_n"] == 2
    assert second["failed_n"] == 0
    assert (output / "source_ledger" / "target_summary.tsv").is_file()
