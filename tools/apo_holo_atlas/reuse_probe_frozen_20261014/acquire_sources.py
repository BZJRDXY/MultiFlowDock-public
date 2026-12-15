#!/usr/bin/env python3
"""Acquire versioned Atlas source files and inspect actual Parquet metadata.

No model, training data, or PT conversion is used. Run separate source workers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import requests

PLINDER = "https://cameo3d.org/plinder/PLINDER-2026-09/"
PLINDER_TABLES = (
    "linked_apo_structures", "entry_sources", "entry_metadata",
    "entry_biounit_chains", "entry_chains", "ligand_pocket_membership",
    "ligand_pocket_residues", "alignment_chain_lookup", "annotation_table",
    "system_validation",
)
COMMIT = "a59a88668bdede857fc51ef5d3606eb0b0f25504"


def stamp():
    return datetime.now(timezone.utc).isoformat()


def publish_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


@contextmanager
def source_lock(path, blocking=False):
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            if path.stat().st_size == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


_missing_urls = {}
_exhausted_urls = {}


@contextmanager
def network_slot():
    directory = os.environ.get('ATLAS_NETWORK_SLOT_DIR')
    if not directory:
        yield
        return
    slots = int(os.environ['ATLAS_NETWORK_SLOTS'])
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    while True:
        for index in range(slots):
            lock = source_lock(directory / ('slot_' + str(index) + '.lock'))
            try:
                lock.__enter__()
            except (BlockingIOError, PermissionError):
                continue
            try:
                yield
            finally:
                lock.__exit__(None, None, None)
            return
        time.sleep(0.1)


def download(url, path, session):
    path.parent.mkdir(parents=True, exist_ok=True)
    with source_lock(path.with_name(path.name + '.acquire.lock'), blocking=True):
        return _download_locked(url, path, session)


def _download_locked(url, path, session):
    """Range resume requires the original validator; no TLS bypass or HTML payloads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    receipt = path.with_name(path.name + ".source.json")
    if path.is_file():
        if not receipt.is_file():
            raise RuntimeError(f"Existing asset has no acquisition receipt: {path}")
        record = json.loads(receipt.read_text())
        if record["url"] != url or path.stat().st_size != record["bytes"]:
            raise RuntimeError(f"Existing asset/source mismatch: {path}")
        print(f"[REUSE] {path.name} bytes={record['bytes']}", flush=True)
        return record
    if url in _missing_urls:
        raise _missing_urls[url]
    if url in _exhausted_urls:
        raise RuntimeError(_exhausted_urls[url])
    partial = path.with_name(path.name + ".partial")
    partial_info = path.with_name(path.name + ".partial.source.json")
    last_error = None
    for attempt in range(1, 5):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"Accept-Encoding": "identity"}
        if offset:
            old = json.loads(partial_info.read_text())
            if old["url"] != url:
                raise RuntimeError("Partial source URL changed")
            headers["Range"] = f"bytes={offset}-"
            validator = old.get("etag") or old.get("last_modified")
            if not validator:
                raise RuntimeError("Cannot resume source without HTTP validator")
            headers["If-Range"] = validator
        try:
            with network_slot(), session.get(url, headers=headers, stream=True, timeout=(20, 120)) as response:
                response.raise_for_status()
                if "text/html" in response.headers.get("Content-Type", "") and path.suffix != ".html":
                    raise RuntimeError(f"Unexpected HTML at {url}")
                if offset and response.status_code != 206:
                    raise RuntimeError("Source changed or server ignored resume Range; preserve partial")
                if offset:
                    content_range = response.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {offset}-"):
                        raise RuntimeError(f"Wrong Content-Range: {content_range}")
                    total = int(content_range.rsplit("/", 1)[1])
                else:
                    total = int(response.headers.get("Content-Length", "0")) or None
                record = {"url": url, "retrieved_at": stamp(), "etag": response.headers.get("ETag"),
                          "last_modified": response.headers.get("Last-Modified"), "expected_bytes": total}
                publish_json(partial_info, record)
                print(f"[DOWNLOAD] {path.name} offset={offset} total={total}", flush=True)
                last_print = time.monotonic()
                with partial.open("ab" if offset else "wb") as stream:
                    for block in response.iter_content(2 << 20):
                        if block:
                            stream.write(block)
                            offset += len(block)
                        if time.monotonic() - last_print >= 30:
                            stream.flush()
                            print(f"[PROGRESS] {path.name} bytes={offset} total={total}", flush=True)
                            last_print = time.monotonic()
                    stream.flush()
                    os.fsync(stream.fileno())
                if total is not None and offset != total:
                    raise IOError(f"Size mismatch {offset} != {total}")
                record.update(bytes=offset, sha256=sha256(partial), completed_at=stamp())
                partial.replace(path)
                publish_json(receipt, record)
                print(f"[COMPLETE] {path.name} bytes={offset} sha256={record['sha256']}", flush=True)
                return record
        except requests.RequestException as exc:
            if isinstance(exc, requests.HTTPError) and exc.response is not None and exc.response.status_code in (404, 410):
                _missing_urls[url] = exc
                raise
            last_error = exc
            if isinstance(exc, requests.HTTPError) and exc.response is not None and exc.response.status_code in (400, 401, 403, 404):
                raise
            print(f"[RETRY] attempt={attempt} {type(exc).__name__}: {exc}", flush=True)
            if attempt < 4:
                time.sleep(min(10, 2 ** attempt))
    exhausted = RuntimeError(f"Download failed after bounded retries: {url}")
    _exhausted_urls[url] = str(exhausted)
    raise exhausted from last_error


def inspect_plinder(root):
    import pyarrow.parquet as pq
    import pyarrow.compute as pc
    directory = root / "sources/PLINDER/2026-09/index"
    tables = {}
    for name in PLINDER_TABLES:
        path = directory / (name + ".parquet")
        parquet = pq.ParquetFile(path)
        tables[name] = {"rows": parquet.metadata.num_rows,
                        "row_groups": parquet.metadata.num_row_groups,
                        "fields": [{"name": f.name, "type": str(f.type)} for f in parquet.schema_arrow]}
    links = pq.read_table(directory / "linked_apo_structures.parquet")
    summary = {"source": "PLINDER", "release": "2026-09", "inspected_at": stamp(), "tables": tables,
               "linked_rows": links.num_rows, "coordinate_assets_acquired": 0,
               "verified_triplets": 0}
    for name in ("reference_system_id", "linked_structure_id", "source_entry_id", "source_chain_asym_id"):
        if name in links.column_names:
            summary["unique_" + name] = len(pc.unique(links[name]))
    if "rank" in links.column_names:
        ranks = pc.value_counts(links["rank"]).to_pylist()
        summary["rank_counts"] = {str(x["values"]): x["counts"] for x in ranks}
    publish_json(root / "tables/plinder_source_inventory.json", summary)
    publish_json(root / "work/plinder_link_examples.json", links.slice(0, 12).to_pylist())
    print("[PLINDER_INDEX_READY] " + json.dumps({k:v for k,v in summary.items() if k != "tables"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", choices=("plinder", "ahoj"), required=True)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    root = args.root.resolve()
    if "outputs" in root.parts:
        raise ValueError("Formal Atlas sources must be in a durable dataset root")
    (root / "work").mkdir(parents=True, exist_ok=True)
    if not 1 <= args.workers <= 4:
        raise ValueError("Use 1–4 source connections")
    with source_lock(root / "work" / (args.source + ".acquire.lock")):
        if args.inspect_only:
            if args.source != "plinder":
                raise ValueError("AHoJ contents require a separate archive inspection")
            inspect_plinder(root)
            return
        with requests.Session() as session:
            session.headers["User-Agent"] = "Experimental-ApoHolo-Atlas/source-acquisition"
            if args.source == "plinder":
                base = root / "sources/PLINDER/2026-09"
                download(PLINDER + "index/", base / "index_listing.html", session)
                def get_table(name):
                    with requests.Session() as worker_session:
                        worker_session.headers.update(session.headers)
                        return download(PLINDER + "index/" + name + ".parquet",
                                        base / "index" / (name + ".parquet"), worker_session)
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    list(pool.map(get_table, PLINDER_TABLES))
                if not args.download_only:
                    inspect_plinder(root)
                for path in ("docs/dataset.md", "src/plinder/data/linked_apo.py", "LICENSE.txt"):
                    download(f"https://raw.githubusercontent.com/plinder-org/plinder/{COMMIT}/{path}",
                             base / "reference_code" / path, session)
            else:
                base = root / "sources/AHoJ-DB/v2c"
                download("https://apoholo.cz/db/archive", base / "archive_page.html", session)
                download("https://apoholo.cz/api/db/archive/v2c/db_stats.json", base / "db_stats.json", session)
                download("https://apoholo.cz/api/db/archive/download/ahojdb_v2c.tar.gz", base / "ahojdb_v2c.tar.gz", session)
                print("[AHOJ_ARCHIVE_READY] Archive downloaded; contents not yet scientifically verified", flush=True)


if __name__ == "__main__":
    main()
