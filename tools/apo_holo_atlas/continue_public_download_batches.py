"""Run a user-authorized finite sequence of public download batches, with file verification."""
import argparse
from contextlib import nullcontext
from collections import Counter
import datetime
import json
import os
from pathlib import Path
import resource
import shutil
import sqlite3
import subprocess
import sys
import time

import pyarrow.parquet as pq

from acquire_sources import publish_json, source_lock, stamp
from prepare_production_queue import request_key


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def verify(root, work, *, locks_held=False, lineage_already_verified=False, revisions=None):
    if (work / "file_delivery_receipt.json").exists():
        saved = read(work / "file_delivery_receipt.json")
        if saved["verification"] != "PASS":
            raise RuntimeError("Previous verification did not pass")
        return saved
    summary, selection = read(work / "completion.json"), read(work / "selection.json")
    keys = {request_key(x) for x in selection["records"]}
    if len(keys) != len(selection["records"]):
        raise RuntimeError("Duplicate request in selection")
    ancestor = Path(selection["previous_download"]) if selection.get("previous_download") and not lineage_already_verified else None
    seen = set()
    while ancestor:
        if ancestor in seen or not (root / "work") in ancestor.parents:
            raise RuntimeError("Invalid download lineage")
        seen.add(ancestor)
        prior = read(ancestor / "selection.json")
        if keys.intersection(request_key(x) for x in prior["records"]):
            raise RuntimeError("Request repeated from previous batch")
        ancestor = Path(prior["previous_download"]) if prior.get("previous_download") else None
    with sqlite3.connect((root / "production/request_identity.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        if any(db.execute("SELECT 1 FROM requests WHERE request_key=?", (k,)).fetchone() for k in keys):
            raise RuntimeError("Download selection overlaps production")
        registry_requests = db.execute("SELECT count(*) FROM requests").fetchone()[0]
    assets = {x["relative"]: x for x in selection["assets"]}
    records = [read(p) for p in (work / "asset_receipts").glob("*.json")]
    by_path = {x["relative"]: x for x in records}
    counts = Counter(x["status"] for x in records)
    if len(records) != len(by_path) or set(by_path) != set(assets) or dict(counts) != summary["outcomes"]:
        raise RuntimeError("Asset receipt closure failed")
    failure_counts = Counter()
    for relative, record in by_path.items():
        if record["url"] != assets[relative]["url"]:
            raise RuntimeError("Asset URL changed")
        if record["status"] == "FAILED":
            failure_counts[("inherited_" if record.get("failure_reused") else "new_") +
                           ("404" if "404 Client Error" in record["error"] else record["error"].split(":", 1)[0])] += 1
            continue
        path = root / relative
        original = read(path.with_name(path.name + ".source.json"))
        if not (path.stat().st_size == original["bytes"] == record["bytes"] and
                original["url"] == record["url"] and original["sha256"] == record["sha256"]):
            raise RuntimeError("File acquisition reference mismatch")
        if record["status"] == "DOWNLOADED" and not record.get("gzip_crc_checked"):
            raise RuntimeError("New gzip not fully checked")
    if sum(x["request_references"] for x in assets.values()) + len(selection["missing_declarations"]) != 2 * len(keys):
        raise RuntimeError("Request role dependency closure failed")
    if revisions is None:
        revisions = {x["entry_pdb_id"]: x for x in pq.read_table(Path(selection["revision_index"])).to_pylist()}
    missing = {(x["candidate_id"], x["role"]) for x in selection["missing_declarations"]}
    ready = 0
    for record in selection["records"]:
        complete = True
        for role in ("holo", "apo"):
            if (record["candidate_id"], role) in missing:
                complete = False
                continue
            entry = record[role + "_entry"]
            revision = record.get(role + "_revision") or revisions[entry]
            relative = "structures/raw_mmcif/" + entry + "_v" + str(revision["source_mmcif_major_revision"]) + "-" + str(revision["source_mmcif_minor_revision"]) + ".cif.gz"
            complete = complete and by_path[relative]["status"] in ("REUSED", "DOWNLOADED")
        ready += int(complete)
    with (nullcontext() if locks_held else source_lock(root / "work/public_file_download.lock")), source_lock(work / "task.lock"):
        if not summary["production_registry_unchanged"] or not summary["production_stop_unchanged"]:
            raise RuntimeError("Production state changed")
        delivery = work / "file_delivery.jsonl"
        with delivery.open("x", encoding="utf-8") as out:
            for record in sorted(records, key=lambda x: x["relative"]):
                if record["status"] != "FAILED":
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
        receipt = dict(verified_at=stamp(), verification="PASS", work=str(work), delivery=str(delivery),
            delivery_records=counts["REUSED"]+counts["DOWNLOADED"], outcomes=dict(counts),
            requests=len(keys), requests_with_all_original_files_available=ready,
            requests_pending_file_or_revision=len(keys)-ready, missing_declarations=len(missing),
            failure_summary=dict(failure_counts), production_registry_requests=registry_requests,
            completion=summary, continued_from=selection.get("previous_download"),
            verification_scope="File receipt URL/bytes/SHA reference and current stat closure; new gzip CRC checked by downloader; no old-library rehash or scientific classification")
        publish_json(work / "file_delivery_receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--previous-download", type=Path, required=True)
    parser.add_argument("--previous-pid", type=int, required=True)
    parser.add_argument("--downloader", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    root, previous, work = args.root.resolve(), args.previous_download.resolve(), args.work.resolve()
    if not all((root / "work") in x.parents for x in (previous, work)):
        raise ValueError("Work must remain inside Atlas work root")
    os.sched_setaffinity(0, {240})
    work.mkdir(exist_ok=True)
    with source_lock(root / "work/public_download_bounded_controller.lock"):
        start = time.monotonic()
        initial_stop = (root / "production/first4000_20261013_0230/continuation_control/stop_after_current_batch.requested").read_bytes()
        publish_json(work / "execution.json", dict(started_at=stamp(), pid=os.getpid(), command=sys.argv,
            authorization="Human explicitly requested batches 4, 5, 6; stop after 6", batches=[4,5,6],
            scope="Bounded sequential download-only job; no recurring monitor or production controller"))
        publish_json(work / "status.json", dict(updated_at=stamp(), state="WAITING_BATCH3", work=str(previous)))
        while not (previous / "completion.json").exists():
            cmdline = Path("/proc", str(args.previous_pid), "cmdline")
            if not cmdline.exists() or str(previous).encode() not in cmdline.read_bytes():
                raise RuntimeError("Batch 3 exited without completion; do not skip")
            if time.monotonic()-start > 7200:
                raise TimeoutError("Finite job two-hour wall cap reached")
            time.sleep(5)
        # Completion is written immediately before the downloader releases its locks.
        for _ in range(20):
            proc = Path("/proc", str(args.previous_pid), "stat")
            if not proc.exists() or proc.read_text().split()[2] == "Z":
                break
            time.sleep(.1)
        reports = [dict(batch=3, receipt=verify(root, previous))]
        publish_json(work / "status.json", dict(updated_at=stamp(), state="BATCH3_VERIFIED", completed_batches=[3]))
        source = args.downloader.read_text(encoding="utf-8")
        compile(source, str(args.downloader), "exec")
        parent_run = read(previous / "selection.json")["parent_run"]
        for number in (4, 5, 6):
            if time.monotonic()-start > 7200 or shutil.disk_usage(root).free < 100 * 2**30:
                raise RuntimeError("Finite job resource boundary reached")
            local = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
            next_work = root / "work" / ("new_public_download_batch" + str(number).zfill(2) + "_" + local.strftime("%Y%m%d_%H%M%S"))
            next_work.mkdir(exist_ok=False)
            script = next_work / "download_next_public_batch.py"
            script.write_text(source, encoding="utf-8")
            command = [sys.executable, str(script), "--root", str(root), "--work", str(next_work),
                "--after-run", parent_run, "--after-download", str(previous),
                "--per-source", "2000", "--workers", "8", "--core", "240", "--resume"]
            with (next_work / "launcher.log").open("xb") as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=next_work)
                publish_json(work / "status.json", dict(updated_at=stamp(), state="DOWNLOADING",
                    batch=number, pid=child.pid, work=str(next_work), completed_batches=[x["batch"] for x in reports]))
                try:
                    code = child.wait(timeout=max(1, 7200-(time.monotonic()-start)))
                except subprocess.TimeoutExpired:
                    child.terminate()
                    child.wait(timeout=30)
                    raise
            if code != 0:
                raise RuntimeError("Downloader failed for batch " + str(number) + "; retain files and stop")
            report = verify(root, next_work)
            reports.append(dict(batch=number, receipt=report))
            publish_json(work / ("batch" + str(number) + "_verified.json"), report)
            previous = next_work
        if (root / "production/first4000_20261013_0230/continuation_control/stop_after_current_batch.requested").read_bytes() != initial_stop:
            raise RuntimeError("Original production stop changed")
        publish_json(work / "completion.json", dict(completed_at=stamp(), state="COMPLETE",
            authorized_batches=[4,5,6], verified_batches=[x["batch"] for x in reports], reports=reports,
            wall_seconds=time.monotonic()-start, child_cpu_seconds=resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime,
            scope="Stopped after user-requested batch 6; original production and scientific population unchanged"))
        publish_json(work / "status.json", dict(updated_at=stamp(), state="COMPLETE", completed_batches=[3,4,5,6], final_work=str(previous)))


if __name__ == "__main__":
    main()

