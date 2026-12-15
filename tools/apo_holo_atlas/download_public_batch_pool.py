"""Process an explicitly bounded set of source batches through one unique-file queue."""
import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time

from acquire_sources import publish_json, source_lock, stamp
from continue_public_download_batches import verify
from download_next_public_batch import acquire, freeze, read
from prepare_production_queue import request_key


def planner_check(root, prior, work):
    after = Path(read(prior / "selection.json")["parent_run"])
    area = work / "planner_validation"
    area.mkdir(exist_ok=False)
    state, standard, incremental = {}, [], []
    for label, state_arg, target in (("standard", None, standard), ("incremental", state, incremental)):
        previous = prior
        for number in (7, 8):
            folder = area / (label + str(number))
            folder.mkdir()
            selection = freeze(root, folder, after, 2000, previous, state_arg)
            target.append(selection)
            previous = folder
    for baseline, candidate in zip(standard, incremental):
        if ([request_key(x) for x in baseline["records"]] != [request_key(x) for x in candidate["records"]] or
                baseline["source_cursors"] != candidate["source_cursors"] or
                baseline["assets"] != candidate["assets"] or
                baseline["missing_declarations"] != candidate["missing_declarations"]):
            raise RuntimeError("Incremental source planner differs from established planner")
    report = dict(checked_at=stamp(), verification="PASS", actual_source_rows_compared=8000,
                  scope="Two batches compared to established source planner; metadata only, no HTTP or scientific classification")
    publish_json(area / "verification.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--previous-download", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--batch-count", type=int, default=100)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    p.add_argument("--validate-planner", action="store_true")
    args = p.parse_args()
    root, prior, work = args.root.resolve(), args.previous_download.resolve(), args.work.resolve()
    if not 1 <= args.batch_count <= 100:
        raise ValueError("Only the explicitly authorized next 100 batches")
    if not all((root / "work") in x.parents for x in (work, prior)):
        raise ValueError("Task directories must remain inside Atlas work")
    if read(prior / "file_delivery_receipt.json")["verification"] != "PASS":
        raise RuntimeError("Previous batch has not completed file verification")
    os.sched_setaffinity(0, {240})
    work.mkdir(exist_ok=True)
    start, cpu = time.monotonic(), time.process_time()
    marker = root / "production/first4000_20261013_0230/continuation_control/stop_after_current_batch.requested"
    registry = root / "production/request_identity.sqlite"
    marker_before = marker.read_bytes()
    registry_before = (registry.stat().st_size, registry.stat().st_mtime_ns)
    if shutil.disk_usage(root).free < 100 * 2**30:
        raise RuntimeError("Disk free space below 100GiB")
    locks = [root / "work/public_file_download.lock", root / "work/public_download_bounded_controller.lock",
             root / "production/first4000_20261013_0230/continuation_control/continuation.lock",
             root / "work/backlog_engineering_20261021_1115/task.lock",
             root / "work/backlog_recovery_20261020_2225/task.lock", work / "task.lock"]
    with ExitStack() as lock_stack:
        for path in locks:
            lock_stack.enter_context(source_lock(path))
        publish_json(work / "execution.json", dict(started_at=stamp(), pid=os.getpid(), command=sys.argv,
            batch_count=args.batch_count, requests_per_batch=4000, workers=args.workers, core=240,
            network_inflight_limit=args.workers, queued_future_limit=2*args.workers,
            authorization="Human explicitly requested 100 batches simultaneously; source-order download-only, stop at 100",
            scientific_registry_readonly=True, core_contract="Public original files only; no structure processing, PT, training, or scientific decisions",
            wall_cap_seconds=86400, original_source_module=str(Path(__file__).resolve())))
        try:
            if args.validate_planner:
                planner_check(root, prior, work)
            after = Path(read(prior / "selection.json")["parent_run"])
            (work / "batches").mkdir()
            (work / "shared_asset_receipts").mkdir()
            planning, jobs, running, results, pending, finished = {}, deque(), {}, {}, {}, []
            asset_paths, owners = {}, {}
            planned = 0
            counts = Counter()
            downloaded_bytes = 0
            last_progress = 0.
            snapshot = None

            def check_boundary():
                if time.monotonic()-start > 86400:
                    raise TimeoutError("One-day finite test wall cap reached")
                if shutil.disk_usage(root).free < 100 * 2**30:
                    raise RuntimeError("Disk free space below 100GiB")
                if marker.read_bytes() != marker_before:
                    raise RuntimeError("Original production stop changed")

            def status(force=False):
                nonlocal last_progress, snapshot
                if not force and time.monotonic()-last_progress < 2:
                    return
                last_progress = time.monotonic()
                snapshot = dict(updated_at=stamp(), pid=os.getpid(),
                    state="PLANNING_AND_DOWNLOADING" if planned < args.batch_count else "DOWNLOADING",
                    batches_authorized=args.batch_count, batches_planned=planned,
                    batches_verified=len(finished), request_rows_frozen=planned*4000,
                    unique_assets_scheduled=len(asset_paths), unique_assets_resolved=len(results),
                    assets_running=len(running), assets_queued=len(jobs), outcomes=dict(counts),
                    downloaded_bytes=downloaded_bytes, wall_seconds=time.monotonic()-start,
                    cpu_seconds=time.process_time()-cpu,
                    peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                    last_verified_batch=finished[-1]["batch"] if finished else None,
                    scope="Progress reflects unique file tasks, not new scientific pairs")
                publish_json(work / "progress.json", snapshot)

            def finish_ready():
                for number, info in list(pending.items()):
                    if not info["dependencies"].issubset(results):
                        continue
                    folder = info["work"]
                    (folder / "asset_receipts").mkdir()
                    local_counts = Counter()
                    new_bytes = reused_bytes = 0
                    for relative in sorted(info["dependencies"]):
                        row = dict(results[relative])
                        row["shared_asset_receipt"] = str(work / "shared_asset_receipts" / (Path(relative).name + ".json"))
                        if row["status"] == "DOWNLOADED" and owners[relative] != number:
                            row["status"] = "REUSED"
                            row["shared_new_from_batch"] = owners[relative]
                        local_counts[row["status"]] += 1
                        if row["status"] == "DOWNLOADED":
                            new_bytes += row["bytes"]
                        elif row["status"] == "REUSED":
                            reused_bytes += row["bytes"]
                        publish_json(folder / "asset_receipts" / (Path(relative).name + ".json"), row)
                    selection = read(folder / "selection.json")
                    if (registry.stat().st_size, registry.stat().st_mtime_ns) != registry_before:
                        raise RuntimeError("Production identity registry changed")
                    summary = dict(completed_at=stamp(), state="COMPLETED_WITH_FAILURES" if local_counts["FAILED"] or selection["missing_declarations"] else "COMPLETE",
                        selection=str(folder / "selection.json"), request_count=selection["request_count"],
                        sources=selection["source_counts"], source_cursors=selection["source_cursors"],
                        unique_assets=len(info["dependencies"]), outcomes=dict(local_counts),
                        missing_declarations=len(selection["missing_declarations"]),
                        downloaded_bytes=new_bytes, reused_bytes=reused_bytes,
                        wall_seconds=time.monotonic()-info["started"], cpu_seconds=None,
                        production_registry_unchanged=True, production_stop_unchanged=True,
                        scientific_classification_changes=0, shared_scheduler=str(work),
                        cost_scope="Batch elapsed overlaps other batches; shared scheduler CPU/cost counted once")
                    publish_json(folder / "completion.json", summary)
                    receipt = verify(root, folder, locks_held=True, lineage_already_verified=True,
                                     revisions=planning["revisions"])
                    finished.append(dict(batch=number, work=str(folder), outcomes=dict(local_counts),
                        request_count=4000, ready_requests=receipt["requests_with_all_original_files_available"],
                        pending_requests=receipt["requests_pending_file_or_revision"],
                        downloaded_bytes=new_bytes))
                    publish_json(work / "verified_batches.json", dict(updated_at=stamp(),
                        batches=sorted(finished, key=lambda x:x["batch"])))
                    del pending[number]

            pool = ThreadPoolExecutor(max_workers=args.workers)
            try:
                def pump(block=False):
                    nonlocal downloaded_bytes
                    while jobs and len(running) < 2*args.workers:
                        item = jobs.popleft()
                        future = pool.submit(acquire, root, item)
                        running[future] = item
                    done = wait(tuple(running), timeout=5 if block else 0,
                                return_when=FIRST_COMPLETED).done if running else ()
                    for future in done:
                        item = running.pop(future)
                        result = future.result()
                        relative = item["relative"]
                        publish_json(work / "shared_asset_receipts" / (Path(relative).name + ".json"), result)
                        results[relative] = result
                        counts[result["status"]] += 1
                        if result["status"] == "DOWNLOADED":
                            downloaded_bytes += result["bytes"]
                        if result["status"] == "FAILED" and any(code in result.get("error","") for code in ("429 Client Error","403 Client Error","401 Client Error")):
                            raise RuntimeError("Source rate/access restriction; stop dispatch and preserve results")
                    finish_ready()
                    status()
                    check_boundary()

                previous = prior
                for number in range(7, 7+args.batch_count):
                    check_boundary()
                    folder = work / "batches" / ("batch" + str(number).zfill(4))
                    folder.mkdir()
                    begin = time.monotonic()
                    selection = freeze(root, folder, after, 2000, previous, planning)
                    if selection["request_count"] != 4000:
                        raise RuntimeError("Source exhausted before requested batch; retain partial plan")
                    dependencies = set()
                    for item in selection["assets"]:
                        relative = item["relative"]
                        dependencies.add(relative)
                        if relative in asset_paths:
                            if asset_paths[relative]["url"] != item["url"]:
                                raise RuntimeError("Same file path has different source URL")
                            continue
                        asset_paths[relative] = item
                        owners[relative] = number
                        jobs.append(item)
                    pending[number] = dict(work=folder, dependencies=dependencies, started=begin)
                    planned += 1
                    previous = folder
                    pump()
                    status(force=True)
                while running or jobs:
                    pump(block=True)
                finish_ready()
                if pending or len(finished) != args.batch_count:
                    raise RuntimeError("Not all authorized batches verified")
            except BaseException:
                for future in running:
                    future.cancel()
                pool.shutdown(wait=True, cancel_futures=True)
                raise
            else:
                pool.shutdown(wait=True)
            completed = dict(completed_at=stamp(), state="COMPLETE",
                authorized_batches=args.batch_count, verified_batches=len(finished),
                source_requests=4000*args.batch_count, unique_asset_outcomes=dict(counts),
                downloaded_bytes=downloaded_bytes, unique_assets=len(asset_paths),
                final_selection=str(previous / "selection.json"),
                batch_delivery_index=str(work / "verified_batches.json"),
                ready_requests=sum(x["ready_requests"] for x in finished),
                pending_requests=sum(x["pending_requests"] for x in finished),
                wall_seconds=time.monotonic()-start, cpu_seconds=time.process_time()-cpu,
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                original_registry_unchanged=(registry.stat().st_size, registry.stat().st_mtime_ns)==registry_before,
                original_stop_unchanged=marker.read_bytes()==marker_before,
                scientific_classification_changes=0, next_batch_started=False)
            publish_json(work / "completion.json", completed)
            publish_json(work / "progress.json", dict(completed, updated_at=stamp()))
        except BaseException as exc:
            publish_json(work / "failure.json", dict(failed_at=stamp(), error=type(exc).__name__+":"+str(exc),
                wall_seconds=time.monotonic()-start, cpu_seconds=time.process_time()-cpu,
                scope="Stop dispatch; keep original files, partial transfers, frozen selections and all receipts"))
            raise


if __name__ == "__main__":
    main()

