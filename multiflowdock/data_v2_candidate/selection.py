from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping

from .identity import sha256_file


def load_fixed_sample_manifest(
    path: str | Path | None,
) -> tuple[list[str], str]:
    """Return ordered unique ``raw_sample_id`` values and the file SHA256."""

    if path is None or not str(path).strip():
        return [], ""
    manifest_path = Path(path).expanduser().resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    suffix = manifest_path.suffix.lower()
    rows: list[Any]
    if suffix == ".json":
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = payload.get("samples", payload.get("rows"))
        if not isinstance(payload, list):
            raise TypeError("FIXED_SAMPLE_MANIFEST_JSON_LIST_REQUIRED")
        rows = list(payload)
    elif suffix == ".jsonl":
        rows = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    elif suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with manifest_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter=delimiter))
    else:
        rows = [
            line.strip()
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
    raw_ids: list[str] = []
    seen: set[str] = set()
    for row_no, row in enumerate(rows, 1):
        raw_id = (
            str(row.get("raw_sample_id", ""))
            if isinstance(row, Mapping)
            else str(row)
        ).strip()
        if not raw_id:
            raise ValueError(
                f"FIXED_SAMPLE_MANIFEST_EMPTY_RAW_SAMPLE_ID:row={row_no}"
            )
        if raw_id in seen:
            raise ValueError(
                f"FIXED_SAMPLE_MANIFEST_DUPLICATE_RAW_SAMPLE_ID:{raw_id}"
            )
        seen.add(raw_id)
        raw_ids.append(raw_id)
    if not raw_ids:
        raise ValueError("FIXED_SAMPLE_MANIFEST_EMPTY")
    return raw_ids, sha256_file(manifest_path)
