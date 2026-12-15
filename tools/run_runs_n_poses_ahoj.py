#!/usr/bin/env python3
"""Bounded native AHoJ RNP discovery with independent worker caches.

Candidates are not PT admissions. Existing PLINDER hits are retained for
validation first. Query timeouts/failures remain retries, not "no apo" claims.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.prepare_runs_n_poses import write_json, write_jsonl


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def execute(query, cases, args, slot, locks):
    with locks[slot]:
        key = hashlib.sha256(query.encode()).hexdigest()[:16]
        destination = args.output_dir / "queries" / key
        work = args.output_dir / f"work_{slot}"
        work.mkdir(exist_ok=True)
        sif = work / "SIFTS"
        if not sif.exists():
            # AHoJ reads these precompiled files; no prepare/update is run.
            sif.symlink_to(args.sifts_source.resolve(), target_is_directory=True)
        env = os.environ.copy()
        env.update(PATH=str(args.ahoj_python.parent) + os.pathsep + env.get("PATH", ""),
                   QT_QPA_PLATFORM="offscreen", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
        command = [str(args.ahoj_python), str(args.ahoj_root / "apoholo.py"),
            "--query", query, "--work_dir", str(work), "--out_dir", str(destination),
            "--threads", "2", "--query_parallelism", "2", "--save_holo", "0"]
        logpath = args.output_dir / "logs" / (key + ".log")
        record = dict(query=query, case_ids=cases, query_key=key, output=str(destination), command=command)
        started = time.monotonic()
        with logpath.open("w") as log:
            process = subprocess.Popen(command, cwd=args.ahoj_root, env=env,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = process.wait(timeout=args.query_timeout)
            except subprocess.TimeoutExpired:
                import signal
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    rc = process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    rc = process.wait()
                record.update(status="QUERY_TIMEOUT_RETRY_REQUIRED", exit_code=rc)
        if "status" not in record:
            result = destination / "results_apo.csv"
            text = logpath.read_text(errors="replace")
            if rc == 0 and result.is_file():
                with result.open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                normalized = [{k.strip(): v.strip() for k, v in row.items()} for row in rows]
                record.update(status="QUERY_COMPLETE_CANDIDATES_NOT_ADMITTED", exit_code=rc, apo_rows=normalized)
            elif rc == 0 and "=== Ending program ===" in text and re.search(r"candidate chains over \[0%\] overlap:\s*0(?:\s|$)", text):
                record.update(status="NO_UNIPROT_CANDIDATES_IN_THIS_SIFTS_SOURCE", exit_code=rc)
            else:
                record.update(status="QUERY_FAILED_RETRY_REQUIRED", exit_code=rc)
        record["elapsed_sec"] = round(time.monotonic() - started, 2)
        write_json(args.output_dir / "records" / (key + ".json"), record)
        return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preparation", type=Path, required=True)
    p.add_argument("--native-manifest", type=Path, help="Explicit completed-record ledger for an early bounded pilot")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--ahoj-root", type=Path, required=True)
    p.add_argument("--ahoj-python", type=Path, required=True)
    p.add_argument("--sifts-source", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--query-timeout", type=int, default=900)
    p.add_argument("--limit", type=int, default=32, help="0: all unresolved unique native queries")
    p.add_argument("--wait-for-preparation", action="store_true")
    p.add_argument("--include-plinder-targets",action="store_true",help="Full discovery also queries targets whose PLINDER candidates may fail admission")
    p.add_argument("--exclude-query-ledger",type=Path,action="append",default=[],help="Reuse previous query records; do not run those queries twice")
    args = p.parse_args()
    if not 1 <= args.workers <= 4 or args.limit < 0 or args.query_timeout < 60:
        p.error("invalid resource budget")
    for path in [args.ahoj_root / "apoholo.py", args.ahoj_python,
                 args.sifts_source / "uniprot_segments_observed_dict.bin",
                 args.sifts_source / "uniprot_segments_observed_REVERSE_SPnum.bin"]:
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for child in ("logs", "queries", "records"):
        (args.output_dir / child).mkdir()
    write_json(args.output_dir / "status.json", dict(status="WAITING_NATIVE_IDENTITIES", args=vars(args)))
    ready = args.native_manifest or args.preparation / "native_queries.jsonl"
    if args.wait_for_preparation:
        deadline = time.monotonic() + 6 * 3600
        while not ready.is_file():
            if time.monotonic() > deadline:
                raise TimeoutError("PREPARATION_NOT_COMPLETE_NO_AHOJ_STARTED")
            time.sleep(15)
    if not ready.is_file():
        raise FileNotFoundError(ready)
    known = {r["case_id"] for r in read_rows(args.preparation / "apo_candidates.jsonl")}
    queries = defaultdict(list)
    # An active preparation ledger can end in a not-yet-flushed record. Freeze
    # complete newline-delimited identities in this new query run, never mutate
    # the producer's ledger or infer missing fields.
    text = ready.read_text()
    complete = text.rpartition("\n")[0] if args.native_manifest else text
    native_rows = [json.loads(line) for line in complete.splitlines() if line.strip()]
    write_jsonl(args.output_dir / "selected_native_identity_source.jsonl",native_rows)
    for row in native_rows:
        if row.get("ahoj_query") and (args.include_plinder_targets or row["case_id"] not in known):
            queries[row["ahoj_query"]].append(row["case_id"])
    reused={r['query'] for path in args.exclude_query_ledger for r in read_rows(path)}
    queries={q:cases for q,cases in queries.items() if q not in reused}
    queue = sorted(queries, key=lambda q: hashlib.sha256(("20261004:" + q).encode()).hexdigest())
    if args.limit:
        queue = queue[:args.limit]
    write_json(args.output_dir / "status.json", dict(status="AHOJ_SEARCH_RUNNING", unique_queries=len(queue),
        eligible_query_count=len(queries), include_plinder_targets=args.include_plinder_targets,
        reused_query_count=len(reused), plinder_targets_preserved=len(known), training=False, gpu_use=False))
    records = []
    locks = [threading.Lock() for _ in range(args.workers)]
    with (args.output_dir / "query_status.jsonl").open("w") as ledger, ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(execute, q, queries[q], args, i % args.workers, locks) for i, q in enumerate(queue)]
        for future in as_completed(futures):
            row = future.result()
            records.append(row)
            ledger.write(json.dumps(row) + "\n"); ledger.flush()
            print("[AHOJ]", len(records), "/", len(queue), row["query"], row["status"],
                  "apo_rows=", len(row.get("apo_rows", [])), flush=True)
    write_json(args.output_dir / "status.json", dict(status="SEARCH_FINISHED_NOT_PT",
        query_status=dict(Counter(r["status"] for r in records)), queries=len(records),
        candidate_targets=len({c for r in records if r.get("apo_rows") for c in r["case_ids"]}),
        pt_count=0, training=False))


if __name__ == "__main__":
    main()
