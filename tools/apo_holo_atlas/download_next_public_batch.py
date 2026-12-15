"""Download one new public source-order batch; never run extraction or publish labels."""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
import os
from pathlib import Path
import resource
import shutil
import sqlite3
import sys
import threading
import time

import pyarrow.parquet as pq
import requests

from acquire_sources import download, publish_json, source_lock, stamp
from prepare_production_queue import request_key

_sessions = threading.local()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def freeze(root, work, after, per_source, after_download=None, planning_state=None):
    parent = read(after / "queue_inventory.json")
    previous_keys, previous_missing, lineage = set(), {}, []
    cached = bool(planning_state)
    if cached:
        previous_keys = planning_state["previous_keys"]
        previous_missing = planning_state["previous_missing"]
    ancestor = None if cached else after_download
    while ancestor is not None:
        ancestor = ancestor.resolve()
        if ancestor in lineage or not (root / "work") in ancestor.parents:
            raise ValueError("Invalid download ancestry")
        lineage.append(ancestor)
        old = read(ancestor / "selection.json")
        if old["parent_run"] != str(after):
            raise ValueError("Download ancestry production root mismatch")
        previous_keys.update(request_key(x) for x in old["records"])
        for receipt in (ancestor / "asset_receipts").glob("*.json"):
            row = read(receipt)
            if row["status"] == "FAILED" and any(code in row.get("error", "") for code in ("404 Client Error", "410 Client Error")):
                previous_missing.setdefault(row["url"], dict(error=row["error"], receipt=str(receipt)))
        ancestor = Path(old["previous_download"]) if old.get("previous_download") else None
    if after_download is not None:
        parent = {"sources": planning_state["source_cursors"] if cached else read(after_download / "selection.json")["source_cursors"]}
    registry_path = root / "production/request_identity.sqlite"
    registry = sqlite3.connect(registry_path.resolve().as_uri() + "?mode=ro", uri=True)
    selected, source_counts, cursors, aliases = [], {}, {}, collections.Counter()
    directories = {"PLINDER": root / "tables/plinder_candidates_20261012_r2",
                   "AHoJ-DB": root / "tables/ahoj_v2c_upstream"}
    try:
        for source, directory in directories.items():
            cursor = parent["sources"][source]
            rows, keys, examined, last = [], set(), 0, None
            for path in sorted(directory.glob("part-*.parquet" if source == "PLINDER" else "apo-*.parquet")):
                relative = str(path.relative_to(root))
                if relative < cursor["last_source_file"]:
                    continue
                ordinal = 0
                for batch in pq.ParquetFile(path).iter_batches(batch_size=5000):
                    for row in batch.to_pylist():
                        index = ordinal
                        ordinal += 1
                        if relative == cursor["last_source_file"] and index <= cursor["last_row_zero_based"]:
                            continue
                        examined += 1
                        last = dict(last_source_file=relative, last_row_zero_based=index)
                        if source == "PLINDER":
                            record = json.loads(row["record_json"])
                        else:
                            raw = json.loads(row["raw_source_json"])
                            identity = row["query_key"].split("-", 3)
                            if len(identity) != 4 or not raw.get("structure"):
                                aliases["source_identity_pending"] += 1
                                continue
                            holo, author, ccd, residue = identity
                            record = dict(candidate_id="AHoJ::" + row["archive_member"] + "::" + str(row["row_number"]),
                                source="AHoJ-DB", source_release="v2c", holo_entry=holo,
                                apo_entry=raw["structure"], query_auth_chain=author, query_ccd=ccd,
                                query_auth_residue=residue, upstream=raw, archive_member=row["archive_member"],
                                archive_row_number=row["row_number"], upstream_part=relative)
                        key = request_key(record)
                        if key in keys or key in previous_keys or registry.execute("SELECT 1 FROM requests WHERE request_key=?", (key,)).fetchone():
                            aliases["already_registered_or_same_batch_alias"] += 1
                            continue
                        keys.add(key)
                        record["download_source_reference"] = dict(source_file=relative, source_row_zero_based=index)
                        rows.append(record)
                        if len(rows) == per_source:
                            break
                    if len(rows) == per_source:
                        break
                if len(rows) == per_source:
                    break
            selected.extend(rows)
            source_counts[source] = dict(selected=len(rows), source_rows_examined=examined)
            cursors[source] = last or cursor
        revision_path = root / "sources/PLINDER/2026-09/index/entry_sources.parquet"
        revisions = planning_state["revisions"] if cached else {r["entry_pdb_id"]: r for r in pq.read_table(revision_path).to_pylist()}
        assets, missing = {}, []
        for record in selected:
            for role in ("holo", "apo"):
                entry = record[role + "_entry"]
                revision = record.get(role + "_revision") or revisions.get(entry)
                try:
                    if revision is None:
                        raise ValueError("SOURCE_REVISION_NOT_AVAILABLE")
                    major = revision["source_mmcif_major_revision"]
                    minor = revision["source_mmcif_minor_revision"]
                    if major is None or minor is None:
                        raise ValueError("SOURCE_REVISION_UNKNOWN")
                    # Same pinned public URL/path convention as extract_pilot.source_asset;
                    # do not import the geometry/RDKit stack for a file download.
                    extended = entry if entry.startswith("pdb_") else "pdb_" + entry.zfill(8)
                    path = root / "structures/raw_mmcif" / (entry + "_v" + str(major) + "-" + str(minor) + ".cif.gz")
                    url = "https://files-versioned.rcsb.org/pdb_versioned/data/entries/" + extended[-3:-1] + "/" + extended + "/" + extended + "_xyz_v" + str(major) + "-" + str(minor) + ".cif.gz"
                except ValueError as exc:
                    missing.append(dict(candidate_id=record["candidate_id"], role=role, entry=entry, reason=str(exc)))
                    continue
                relative = str(path.relative_to(root))
                item = assets.setdefault(relative, dict(relative=relative, url=url, entry=entry,
                    declared_revision=[major, minor], request_references=0, existed_at_freeze=path.is_file()))
                assert item["url"] == url
                if not path.is_file() and url in previous_missing:
                    item["prior_unavailable"] = previous_missing[url]
                item["request_references"] += 1
        selection = dict(frozen_at=stamp(), parent_run=str(after), request_count=len(selected),
            previous_download=str(after_download) if after_download is not None else None,
            source_counts=source_counts, source_cursors=cursors, skipped_source_rows=dict(aliases),
            records=selected, assets=list(assets.values()), missing_declarations=missing,
            identity_registry_readonly=str(registry_path), revision_index=str(revision_path),
            selection="Next source-order unique requests after completed parent; registry read-only; no outcome, mechanism or quality selection",
            boundary="Download-only selection is not production completion; original scientific cursor and population unchanged")
        publish_json(work / "selection.json", selection)
        if planning_state is not None:
            previous_keys.update(request_key(row) for row in selected)
            planning_state.update(previous_keys=previous_keys, previous_missing=previous_missing,
                                  source_cursors=cursors, revisions=revisions)
        return selection
    finally:
        registry.close()


def acquire(root, item):
    path = root / item["relative"]
    if item.get("prior_unavailable") and not path.is_file():
        return dict(relative=item["relative"], url=item["url"], declared_revision=item["declared_revision"],
            status="FAILED", error=item["prior_unavailable"]["error"],
            prior_failure_receipt=item["prior_unavailable"]["receipt"],
            failure_reused=True, network_attempted=False)
    new_for_batch = not item["existed_at_freeze"]
    try:
        session = getattr(_sessions, "session", None)
        if session is None:
            session = requests.Session()
            session.headers["User-Agent"] = "Experimental-ApoHolo-Atlas/public-file-download"
            _sessions.session = session
        receipt = download(item["url"], path, session)
        if new_for_batch:
            with gzip.open(path, "rb") as stream:
                for _ in iter(lambda: stream.read(1 << 20), b""):
                    pass
        return dict(relative=item["relative"], url=item["url"], declared_revision=item["declared_revision"],
            status="DOWNLOADED" if new_for_batch else "REUSED", bytes=receipt["bytes"],
            sha256=receipt["sha256"], gzip_crc_checked=new_for_batch,
            verification="Acquisition SHA256, HTTP size and full gzip CRC" if new_for_batch else "Existing receipt URL/bytes reused without rehash")
    except (OSError, RuntimeError, ValueError, EOFError, requests.RequestException) as exc:
        return dict(relative=item["relative"], url=item["url"], declared_revision=item["declared_revision"],
            status="FAILED", error=type(exc).__name__ + ":" + str(exc))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--after-run", type=Path, required=True)
    p.add_argument("--after-download", type=Path, help="Continue a completed download selection without advancing production")
    p.add_argument("--per-source", type=int, default=2000)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    p.add_argument("--core", type=int, default=240)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    root, work, after = a.root.resolve(), a.work.resolve(), a.after_run.resolve()
    after_download = a.after_download.resolve() if a.after_download else None
    if not (root / "work") in work.parents or not root in after.parents:
        raise ValueError("Work/parent must be inside designated Atlas dataset root")
    if not 1 <= a.per_source <= 2000:
        raise ValueError("Only the bounded first batch, at most 2000 per source")
    os.sched_setaffinity(0, {a.core})
    work.mkdir(parents=True, exist_ok=a.resume)
    start, cpu = time.monotonic(), time.process_time()
    stop = root / "production/first4000_20261013_0230/continuation_control/stop_after_current_batch.requested"
    original_stop = stop.read_bytes()
    registry = root / "production/request_identity.sqlite"
    registry_before = (registry.stat().st_size, registry.stat().st_mtime_ns)
    if shutil.disk_usage(root).free < 100 * 2**30:
        raise RuntimeError("Less than 100GiB free; do not start this batch")
    with source_lock(root / "work/public_file_download.lock"), source_lock(work / "task.lock"), \
         source_lock(root / "production/first4000_20261013_0230/continuation_control/continuation.lock"), \
         source_lock(root / "work/backlog_engineering_20261021_1115/task.lock"), \
         source_lock(root / "work/backlog_recovery_20261020_2225/task.lock"):
        if not any(read(x).get("all_scheduled_batches_accounted") is True for x in after.glob("completion_*.json")):
            raise RuntimeError("Parent batch is not completely accounted")
        if after_download is not None:
            if not (root / "work") in after_download.parents or read(after_download / "file_delivery_receipt.json")["verification"] != "PASS":
                raise RuntimeError("Previous download has not passed file-level completion verification")
        publish_json(work / ("execution_" + str(os.getpid()) + ".json"), dict(started_at=stamp(), pid=os.getpid(), command=sys.argv,
            workers=a.workers, core=a.core, scope="Only new public file retrieval, no extraction/audit/classification/PT/GPU",
            source_module_files={m:sys.modules[m].__file__ for m in ("acquire_sources","prepare_production_queue")}))
        selection = read(work / "selection.json") if (work / "selection.json").exists() else freeze(root, work, after, a.per_source, after_download)
        assert selection["parent_run"] == str(after)
        assert selection.get("previous_download") == (str(after_download) if after_download else None)
        print(json.dumps(dict(state="SELECTION_FROZEN", request_count=selection["request_count"],
            unique_assets=len(selection["assets"]), source_counts=selection["source_counts"],
            missing_declarations=len(selection["missing_declarations"]), selection=str(work / "selection.json")), ensure_ascii=False), flush=True)
        (work / "asset_receipts").mkdir(exist_ok=a.resume)
        results, todo = [], []
        for item in selection["assets"]:
            saved = work / "asset_receipts" / (Path(item["relative"]).name + ".json")
            if saved.exists():
                prior = read(saved)
                if prior["url"] != item["url"]:
                    raise RuntimeError("Receipt selection mismatch")
                results.append(prior)
            else:
                todo.append(item)
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futures = {pool.submit(acquire, root, item): item for item in todo}
            for future in as_completed(futures):
                result = future.result()
                publish_json(work / "asset_receipts" / (Path(result["relative"]).name + ".json"), result)
                results.append(result)
                counts = collections.Counter(x["status"] for x in results)
                publish_json(work / "progress.json", dict(updated_at=stamp(), pid=os.getpid(),
                    processed=len(results), unique_assets=len(selection["assets"]), outcomes=dict(counts),
                    downloaded_bytes=sum(x.get("bytes",0) for x in results if x["status"]=="DOWNLOADED"),
                    wall_seconds=time.monotonic()-start))
        counts = collections.Counter(x["status"] for x in results)
        assert stop.read_bytes() == original_stop
        assert (registry.stat().st_size,registry.stat().st_mtime_ns) == registry_before
        interruptions = [read(x) for x in work.glob("interruption_*.json")]
        report = dict(completed_at=stamp(), state="COMPLETED_WITH_FAILURES" if counts["FAILED"] or selection["missing_declarations"] else "COMPLETE",
            selection=str(work / "selection.json"), request_count=selection["request_count"],
            sources=selection["source_counts"], source_cursors=selection["source_cursors"],
            unique_assets=len(selection["assets"]), outcomes=dict(counts),
            missing_declarations=len(selection["missing_declarations"]),
            downloaded_bytes=sum(x.get("bytes",0) for x in results if x["status"]=="DOWNLOADED"),
            reused_bytes=sum(x.get("bytes",0) for x in results if x["status"]=="REUSED"),
            cpu_seconds=time.process_time()-cpu + sum(x["cpu_seconds"] for x in interruptions),
            wall_seconds=time.monotonic()-start + sum(x["wall_seconds"] for x in interruptions),
            prior_attempts=interruptions, workers=a.workers,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            free_gib=shutil.disk_usage(root).free/2**30, production_registry_unchanged=True,
            production_stop_unchanged=True, scientific_classification_changes=0,
            scope="Bounded public download batch completed; no next batch automatically scheduled")
        publish_json(work / "completion.json", report)
        print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()

