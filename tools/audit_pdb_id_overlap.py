#!/usr/bin/env python3
"""Audit exact PDB-ID overlap between a query list and dataset manifests.

This is deliberately an identity-level inventory, not a complete leakage audit.
It understands the JSON/JSONL manifests used by PT V2/AIDocking, plain-text ID
lists, and raw dataset trees whose sample directories start with a PDB ID.  A
directory source prefers its ``root_manifest.json`` when one exists.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence


DEFAULT_ID_FIELDS = (
    "raw_sample_id",
    "pdb_id",
    "pdb_code",
    "complex_id",
    "sample_id",
)
PDB_ID_RE = re.compile(r"(?i)(?<![a-z0-9])([0-9][a-z0-9]{3})(?![a-z0-9])")
PDB_SAMPLE_DIRECTORY_RE = re.compile(r"(?i)^([0-9][a-z0-9]{3})(?:$|[^a-z0-9].*)")


def extract_pdb_id(value: object) -> str | None:
    """Return one normalized PDB ID from a manifest identifier, if unambiguous."""
    if value is None:
        return None
    matches = {match.lower() for match in PDB_ID_RE.findall(str(value).strip())}
    if len(matches) != 1:
        return None
    return next(iter(matches))


def _walk_records(
    value: Any,
    *,
    id_fields: Sequence[str],
    locator: str = "$",
) -> Iterator[tuple[str, str, Mapping[str, Any]]]:
    if isinstance(value, Mapping):
        for field in id_fields:
            if field in value:
                pdb_id = extract_pdb_id(value[field])
                if pdb_id is not None:
                    yield locator, field, value
                    break
        for key, child in value.items():
            if isinstance(child, (Mapping, list)):
                yield from _walk_records(
                    child,
                    id_fields=id_fields,
                    locator=f"{locator}.{key}",
                )
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _walk_records(
                child,
                id_fields=id_fields,
                locator=f"{locator}[{index}]",
            )


def _resolve_source(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    if not path.is_dir():
        return path
    manifest = path / "root_manifest.json"
    if manifest.is_file():
        return manifest
    nested = path / "pt_v2" / "root_manifest.json"
    if nested.is_file():
        return nested
    return path


def _load_directory_records(root: Path) -> list[dict[str, str]]:
    """Inventory raw samples from PDB-prefixed directory names.

    One directory is one source record.  This intentionally avoids deriving a
    record from every PDB/SDF/MOL2 file, which would inflate counts for datasets
    such as PDBbind and CASF-2016.  Repeated PDB directories in distinct CASF
    protocol sections remain distinct records and retain their relative paths.
    """
    records: list[dict[str, str]] = []
    for current, directory_names, _ in os.walk(root, followlinks=False):
        current_path = Path(current)
        candidate_names = sorted(
            name for name in directory_names if not (current_path / name).is_symlink()
        )
        descend_into: list[str] = []
        for name in candidate_names:
            match = PDB_SAMPLE_DIRECTORY_RE.fullmatch(name)
            if match is None:
                descend_into.append(name)
                continue
            sample_path = current_path / name
            records.append(
                {
                    "pdb_id": match.group(1).lower(),
                    "raw_id": name,
                    "id_field": "directory_name",
                    "locator": f"directory:{sample_path.relative_to(root).as_posix()}",
                }
            )
        # Sample payloads cannot contain another top-level complex. Avoid
        # opening every coordinate-file directory in large raw datasets.
        directory_names[:] = descend_into
    if not records:
        raise ValueError(
            f"SOURCE_DIRECTORY_HAS_NO_MANIFEST_OR_PDB_SAMPLE_DIRECTORIES:{root}"
        )
    return records


def load_records(path: Path, id_fields: Sequence[str]) -> tuple[Path, list[dict[str, str]]]:
    resolved = _resolve_source(path.resolve())
    if resolved.is_dir():
        return resolved, _load_directory_records(resolved)
    suffix = resolved.suffix.lower()
    records: list[dict[str, str]] = []

    if suffix in {".txt", ".list", ".ids"}:
        for line_number, raw_line in enumerate(
            resolved.read_text(encoding="utf-8-sig").splitlines(), start=1
        ):
            value = raw_line.strip()
            if not value or value.startswith("#"):
                continue
            pdb_id = extract_pdb_id(value)
            if pdb_id is None:
                raise ValueError(f"TEXT_ID_NOT_UNAMBIGUOUS:{resolved}:{line_number}:{value}")
            records.append(
                {
                    "pdb_id": pdb_id,
                    "raw_id": value,
                    "id_field": "text_line",
                    "locator": f"line:{line_number}",
                }
            )
        return resolved, records

    if suffix == ".jsonl":
        for line_number, raw_line in enumerate(
            resolved.read_text(encoding="utf-8-sig").splitlines(), start=1
        ):
            if not raw_line.strip():
                continue
            value = json.loads(raw_line)
            found = list(_walk_records(value, id_fields=id_fields, locator=f"line:{line_number}"))
            if len(found) != 1:
                raise ValueError(
                    f"JSONL_ROW_ID_COUNT:{resolved}:{line_number}:expected=1:actual={len(found)}"
                )
            locator, field, record = found[0]
            raw_id = str(record[field])
            records.append(
                {
                    "pdb_id": extract_pdb_id(raw_id) or "",
                    "raw_id": raw_id,
                    "id_field": field,
                    "locator": locator,
                }
            )
        return resolved, records

    if suffix != ".json":
        raise ValueError(f"UNSUPPORTED_SOURCE_FORMAT:{resolved}")
    payload = json.loads(resolved.read_text(encoding="utf-8-sig"))
    for locator, field, record in _walk_records(payload, id_fields=id_fields):
        raw_id = str(record[field])
        records.append(
            {
                "pdb_id": extract_pdb_id(raw_id) or "",
                "raw_id": raw_id,
                "id_field": field,
                "locator": locator,
            }
        )
    return resolved, records


def parse_source(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("source must be NAME=PATH")
    name, raw_path = value.split("=", 1)
    if not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("source must have a non-empty NAME and PATH")
    return name.strip(), Path(raw_path.strip())


def _write_tsv(path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    def clean(value: object) -> str:
        return str(value).replace("\t", " ").replace("\r", " ").replace("\n", " ")

    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("\t".join(header) + "\n")
        for row in rows:
            handle.write("\t".join(clean(value) for value in row) + "\n")


def run_audit(
    *,
    query_path: Path,
    sources: Sequence[tuple[str, Path]],
    output_dir: Path,
    id_fields: Sequence[str] = DEFAULT_ID_FIELDS,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"OUTPUT_ALREADY_EXISTS:{output_dir}")
    if len({name for name, _ in sources}) != len(sources):
        raise ValueError("SOURCE_NAMES_MUST_BE_UNIQUE")

    resolved_query, query_records = load_records(query_path, id_fields)
    query_ids = [row["pdb_id"] for row in query_records]
    duplicates = sorted(pdb_id for pdb_id, count in Counter(query_ids).items() if count > 1)
    if duplicates:
        raise ValueError(f"QUERY_PDB_IDS_NOT_UNIQUE:{','.join(duplicates)}")
    query_set = set(query_ids)
    if not query_set:
        raise ValueError("QUERY_ID_LIST_EMPTY")

    output_dir.mkdir(parents=True)
    source_summaries: list[dict[str, Any]] = []
    matches: list[dict[str, str]] = []
    counts_by_query: dict[str, Counter[str]] = defaultdict(Counter)

    for name, source_path in sources:
        resolved_source, records = load_records(source_path, id_fields)
        unique_ids = {row["pdb_id"] for row in records}
        overlap_ids = sorted(query_set & unique_ids)
        for row in records:
            if row["pdb_id"] not in query_set:
                continue
            match = {"source": name, "source_path": str(resolved_source), **row}
            matches.append(match)
            counts_by_query[row["pdb_id"]][name] += 1
        source_summaries.append(
            {
                "name": name,
                "requested_path": str(source_path.resolve()),
                "resolved_path": str(resolved_source),
                "source_format": (
                    "raw_directory_sample_names"
                    if resolved_source.is_dir()
                    else resolved_source.suffix.lower()
                ),
                "record_n": len(records),
                "unique_pdb_id_n": len(unique_ids),
                "overlap_query_pdb_id_n": len(overlap_ids),
                "overlap_record_n": sum(1 for row in records if row["pdb_id"] in query_set),
                "overlap_query_pdb_ids": overlap_ids,
            }
        )

    names = [name for name, _ in sources]
    any_overlap = sorted(pdb_id for pdb_id in query_ids if counts_by_query[pdb_id])
    all_overlap = sorted(
        pdb_id for pdb_id in query_ids if all(counts_by_query[pdb_id][name] > 0 for name in names)
    )
    unmatched = sorted(query_set - set(any_overlap))
    summary: dict[str, Any] = {
        "audit_contract": "exact-pdb-id-overlap-v1",
        "scope_warning": (
            "Exact PDB-ID overlap only; absence does not exclude protein, ligand, pocket, "
            "or binding-mode similarity leakage."
        ),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "query_path": str(resolved_query),
        "query_pdb_id_n": len(query_ids),
        "source_n": len(sources),
        "query_with_any_source_overlap_n": len(any_overlap),
        "query_with_all_sources_overlap_n": len(all_overlap),
        "query_without_overlap_n": len(unmatched),
        "sources": source_summaries,
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with (output_dir / "matches.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in sorted(matches, key=lambda item: (item["pdb_id"], item["source"], item["raw_id"])):
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    _write_tsv(
        output_dir / "overlap_by_query.tsv",
        ("pdb_id", "any_overlap", *names),
        (
            (
                pdb_id,
                int(bool(counts_by_query[pdb_id])),
                *(counts_by_query[pdb_id][name] for name in names),
            )
            for pdb_id in query_ids
        ),
    )
    (output_dir / "unmatched_query_ids.txt").write_text(
        "".join(f"{pdb_id}\n" for pdb_id in unmatched), encoding="utf-8"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit exact four-character PDB-ID overlap across dataset manifests."
    )
    parser.add_argument("--query-ids", type=Path, required=True)
    parser.add_argument(
        "--source",
        action="append",
        type=parse_source,
        required=True,
        metavar="NAME=PATH",
        help="Repeat for each manifest, PT/AIDocking root, or raw dataset tree.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--id-field",
        action="append",
        default=[],
        help="Additional JSON record field containing a sample/PDB identifier.",
    )
    parser.add_argument(
        "--fail-on-overlap",
        action="store_true",
        help="Return exit code 2 when at least one exact overlap is found.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    id_fields = tuple(dict.fromkeys((*DEFAULT_ID_FIELDS, *args.id_field)))
    summary = run_audit(
        query_path=args.query_ids,
        sources=args.source,
        output_dir=args.output_dir.resolve(),
        id_fields=id_fields,
    )
    print(f"[QUERY_PDB_ID_N] {summary['query_pdb_id_n']}")
    for source in summary["sources"]:
        print(
            f"[SOURCE] name={source['name']} records={source['record_n']} "
            f"unique_pdb={source['unique_pdb_id_n']} "
            f"overlap_pdb={source['overlap_query_pdb_id_n']} "
            f"overlap_records={source['overlap_record_n']}"
        )
    print(f"[ANY_OVERLAP_PDB_ID_N] {summary['query_with_any_source_overlap_n']}")
    print(f"[UNMATCHED_PDB_ID_N] {summary['query_without_overlap_n']}")
    print(f"[OUTPUT_DIR] {args.output_dir.resolve()}")
    if args.fail_on_overlap and summary["query_with_any_source_overlap_n"]:
        return 2
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"[AUDIT_FAILED] {type(error).__name__}:{error}", file=sys.stderr)
        raise
