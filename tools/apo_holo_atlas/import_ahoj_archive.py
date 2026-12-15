#!/usr/bin/env python3
"""Stream archived AHoJ query/apo result records without unpacking matrices/logs.

These are upstream claims, not independently validated Atlas relationships.
"""
import argparse
import csv
import io
import json
import tarfile
from pathlib import Path, PurePosixPath

import pyarrow as pa
import pyarrow.parquet as pq

from acquire_sources import publish_json, source_lock, stamp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--max-result-files", type=int, default=0,
                        help="Bounded prefix smoke; zero imports the entire source")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.max_result_files < 0:
        raise ValueError("max-result-files must be nonnegative")
    archive = root / "sources/AHoJ-DB/v2c/ahojdb_v2c.tar.gz"
    if not archive.is_file() or not archive.with_name(archive.name + ".source.json").is_file():
        raise RuntimeError("Require completely acquired archive and checksum receipt")
    suffix = f"_prefix_{args.max_result_files}" if args.max_result_files else ""
    output = root / ("tables/ahoj_v2c_upstream" + suffix)
    inventory = root / ("tables/ahoj_source_inventory" + suffix + ".json")
    output.mkdir(parents=True, exist_ok=True)
    if list(output.glob("*.parquet")):
        raise RuntimeError("Preserve existing import; use a new output after investigation")
    schema = pa.schema([(x, pa.string()) for x in ("query_key", "archive_member", "row_number", "raw_source_json")])
    candidates, summaries = [], []
    counts = {"source": "AHoJ-DB", "release": "v2c", "status": "IMPORTING",
              "summarized_queries": 0, "apo_result_files": 0, "apo_result_rows": 0,
              "archive_members_seen": 0, "verified_triplets": 0}
    result_files = 0
    prefix_stopped = False
    parts = {"apo": 0, "query": 0}

    def flush(kind, rows):
        if rows:
            path = output / f"{kind}-{parts[kind]:05d}.parquet"
            temporary = path.with_suffix(".parquet.partial")
            pq.write_table(pa.Table.from_pylist(rows, schema=schema), temporary, compression="zstd")
            temporary.replace(path)
            parts[kind] += 1
            rows.clear()

    with source_lock(root / "work/ahoj.import.lock"):
        with tarfile.open(archive, mode="r|gz") as outer:
            found = False
            for member in outer:
                if member.name.endswith("/data.tar.gz") and member.isfile():
                    found = True
                    with tarfile.open(fileobj=outer.extractfile(member), mode="r|gz") as inner:
                        for item in inner:
                            counts["archive_members_seen"] += 1
                            name = PurePosixPath(item.name)
                            if not item.isfile() or name.name not in ("apo_filtered_sorted_results.csv", "summarized_data.csv"):
                                continue
                            if item.size > 128 << 20:
                                raise RuntimeError(f"Unexpectedly large result CSV: {item.name}")
                            kind = "apo" if name.name.startswith("apo_") else "query"
                            target = candidates if kind == "apo" else summaries
                            if kind == "apo":
                                counts["apo_result_files"] += 1
                            else:
                                counts["summarized_queries"] += 1
                            # Python 3.10's streamed tar ExFileObject lacks seekable().
                            # A bounded CSV is buffered; the nested archives remain streamed.
                            with io.StringIO(inner.extractfile(item).read().decode("utf-8-sig"), newline="") as stream:
                                for row_number, row in enumerate(csv.DictReader(stream), 1):
                                    if None in row:
                                        raise RuntimeError(f"Malformed CSV row: {item.name}:{row_number}")
                                    target.append(dict(query_key=name.parent.name, archive_member=item.name,
                                                       row_number=str(row_number), raw_source_json=json.dumps(row, ensure_ascii=False)))
                                    if kind == "apo":
                                        counts["apo_result_rows"] += 1
                                    if len(target) >= 50000:
                                        flush(kind, target)
                            if counts["summarized_queries"] % 500 == 0:
                                counts["updated_at"] = stamp()
                                publish_json(inventory, counts)
                                print("[AHOJ_IMPORT] " + json.dumps(counts), flush=True)
                            result_files += 1
                            if args.max_result_files and result_files >= args.max_result_files:
                                prefix_stopped = True
                                break
                    break
            if not found:
                raise RuntimeError("Expected inner data.tar.gz not found")
        flush("apo", candidates)
        flush("query", summaries)
        counts.update(status="PREFIX_SMOKE_COMPLETE" if prefix_stopped else "UPSTREAM_IMPORT_COMPLETE",
                      completed_at=stamp(), parts=parts, result_files=result_files,
                      source_archive=str(archive), source_receipt=str(archive) + ".source.json")
        publish_json(inventory, counts)
        print("[AHOJ_UPSTREAM_READY] " + json.dumps(counts), flush=True)


if __name__ == "__main__":
    main()
