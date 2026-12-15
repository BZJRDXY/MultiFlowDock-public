#!/usr/bin/env python3
"""Recover unresolved experimental-apo targets with isolated hard timeouts.

Each target is delegated to the existing refinement entry in a separate Python
process.  A pathological target can therefore be terminated without blocking
or corrupting the rest of the batch.  Completed per-target results are durable
and are reused by ``--resume``.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Iterable, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.expand_experimental_apo_candidates import REVIEW_METHOD


TERMINAL_RECOVERY_STATES = frozenset(
    {
        "SCREEN_EMPTY",
        "PROVISIONAL_REVIEW",
        "NOT_FOUND_WITHIN_SEARCH_BUDGET",
        "NO_ELIGIBLE_EXISTING_CANDIDATE",
        "REFERENCE_REVIEW_REQUIRED",
        "NATIVE_SITE_READY",
    }
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise ValueError(f"JSONL_ROW_NOT_OBJECT:{path}:{line_number}")
            rows.append(row)
    return rows


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def unresolved_targets(release_dir: Path) -> list[str]:
    path = release_dir / "unresolved_targets.jsonl"
    if not path.is_file():
        raise FileNotFoundError(path)
    targets = [str(row.get("target_pdb_id") or "").strip().lower()
               for row in read_jsonl(path)]
    targets = list(dict.fromkeys(target for target in targets if target))
    if not targets:
        raise ValueError(f"NO_UNRESOLVED_TARGETS:{path}")
    return targets


def choose_previous_dir(target: str, previous_dirs: list[Path]) -> Path:
    for directory in previous_dirs:
        if (directory / "targets" / target).is_dir():
            return directory
    # A no-candidate target may have only a top-level result.  The oldest/base
    # run is the safest source because it owns the complete target population.
    return previous_dirs[-1]


def _copy_target_artifacts(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for name in (
        "result.json",
        "reviewed_candidates.jsonl",
        "searches.jsonl",
        "entity_queries.json",
        "official_instance.json",
        "rescue_plan.json",
    ):
        path = source / name
        if path.is_file():
            shutil.copy2(path, destination / name)


def run_target(
    *,
    target: str,
    previous_dir: Path,
    output_dir: Path,
    refine_script: Path,
    python: Path,
    passthrough: list[str],
    entry_budget: int,
    timeout_sec: int,
    previous_dirs: list[Path] | None = None,
) -> dict[str, Any]:
    started = time.time()
    attempt = output_dir / "attempts" / f"{target}_{time.strftime('%Y%m%d_%H%M%S')}"
    log_path = output_dir / "logs" / f"{target}_{int(started)}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(python),
        str(refine_script),
        "--previous-dir", str(previous_dir),
        "--output-dir", str(attempt),
        "--workers", "1",
        "--entry-budget", str(entry_budget),
        "--target-id", target,
        *passthrough,
    ]
    command.extend(['--entity-search', '--accept-simple-components'])
    for source in previous_dirs or []:
        if source != previous_dir:
            command.extend(['--additional-previous-dir', str(source)])
    env = os.environ.copy()
    project = str(refine_script.resolve().parents[1])
    env["PYTHONPATH"] = project + os.pathsep + env.get("PYTHONPATH", "")
    try:
        with log_path.open("w", encoding="utf-8", newline="\n") as log:
            completed = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout_sec,
                check=False,
                env=env,
            )
        result_path = attempt / "targets" / target / "result.json"
        if completed.returncode != 0 or not result_path.is_file():
            _copy_target_artifacts(
                attempt / "targets" / target, output_dir / "targets" / target
            )
            result = {
                "target_pdb_id": target,
                "selected": None,
                "state": "PROCESSING_INCOMPLETE",
                "errors": [f"SUBPROCESS_EXIT:{completed.returncode}"],
                "issues": [],
            }
        else:
            result = json.loads(result_path.read_text(encoding="utf-8"))
            _copy_target_artifacts(
                attempt / "targets" / target, output_dir / "targets" / target
            )
    except subprocess.TimeoutExpired:
        _copy_target_artifacts(attempt / 'targets' / target,
                               output_dir / 'targets' / target)
        result = {
            "target_pdb_id": target,
            "selected": None,
            "state": "PROCESSING_INCOMPLETE",
            "errors": [f"HARD_TIMEOUT_SEC:{timeout_sec}"],
            "issues": [],
        }
    result = dict(result)
    result["recovery"] = {
        "previous_dir": str(previous_dir),
        "attempt_dir": str(attempt),
        "log_path": str(log_path),
        "elapsed_sec": round(time.time() - started, 3),
        "hard_timeout_sec": timeout_sec,
    }
    write_json(output_dir / "targets" / target / "result.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument(
        "--previous-dir", type=Path, action="append", required=True,
        help="Candidate result sources, newest/highest-priority first.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--entry-budget", type=int, default=100)
    parser.add_argument("--target-timeout-sec", type=int, default=1200)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-search", action="store_true",
                        help="Opt in to new searches after existing candidates; default is review-only")
    parser.add_argument('--final-rescue', action='store_true')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--posebusters-targets", type=Path)
    parser.add_argument("--posebusters-official-dir", type=Path)
    parser.add_argument("--posebusters-raw-dir", type=Path)
    source.add_argument("--target-ids", type=Path)
    parser.add_argument("--pdbbind-root", type=Path)
    args = parser.parse_args()
    method = REVIEW_METHOD
    if args.final_rescue:
        from multiflowdock.apo_final_rescue import REVIEW_METHOD as method
    if args.posebusters_targets and not all(
        x is not None and x.is_dir()
        for x in (args.posebusters_official_dir, args.posebusters_raw_dir)
    ):
        parser.error('PoseBusters requires existing official-dir and raw-dir')
    if args.target_ids and not args.pdbbind_root:
        parser.error("--target-ids requires --pdbbind-root")
    if not 1 <= args.workers <= 8:
        parser.error("--workers must be in 1..8")
    if not 20 <= args.entry_budget <= 100:
        parser.error("--entry-budget must be in 20..100")
    if args.target_timeout_sec < 60:
        parser.error("--target-timeout-sec must be at least 60")
    for path in [args.release_dir, *args.previous_dir]:
        if not path.is_dir():
            parser.error(f"directory not found: {path}")
    if args.output_dir.exists() and not args.resume:
        parser.error(f"output already exists: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=args.resume)

    refine_script = Path(__file__).resolve().with_name(
        "refine_experimental_apo_results.py"
    )
    if not refine_script.is_file() or not args.python.is_file():
        parser.error("refinement script or Python executable not found")
    targets = unresolved_targets(args.release_dir)
    passthrough = (
        ["--posebusters-targets", str(args.posebusters_targets),
         "--posebusters-official-dir", str(args.posebusters_official_dir),
         "--posebusters-raw-dir", str(args.posebusters_raw_dir)]
        if args.posebusters_targets
        else [
            "--target-ids", str(args.target_ids),
            "--pdbbind-root", str(args.pdbbind_root),
        ]
    )
    if not args.allow_search:
        passthrough.append('--review-only')
    if args.final_rescue:
        passthrough.append('--final-rescue')
    results: list[dict[str, Any]] = []
    pending: list[str] = []
    for target in targets:
        completed = args.output_dir / "targets" / target / "result.json"
        if args.resume and completed.is_file():
            row = json.loads(completed.read_text(encoding="utf-8"))
            exported = row.get('sample_dir') and all((Path(row['sample_dir'])/name).is_file()
                for name in ('apo_protein.cif','holo_protein.cif','holo_ligand.sdf'))
            if (row.get("target_pdb_id") == target
                    and row.get('review_method') == method
                    and (exported or (not row.get('errors') and not row.get('issues')
                         and row.get("state") in TERMINAL_RECOVERY_STATES
                         and not (args.allow_search and not row.get('search_enabled')
                                  and row.get('state') != 'SCREEN_EMPTY')))):
                results.append(row)
                continue
        pending.append(target)
    print(
        f"[RECOVERY_START] total={len(targets)} completed={len(results)} "
        f"pending={len(pending)} workers={args.workers} "
        f"timeout_sec={args.target_timeout_sec}",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {
            pool.submit(
                run_target,
                target=target,
                previous_dir=choose_previous_dir(target, args.previous_dir),
                output_dir=args.output_dir,
                refine_script=refine_script,
                python=args.python,
                passthrough=passthrough,
                entry_budget=args.entry_budget,
                timeout_sec=args.target_timeout_sec,
                previous_dirs=([args.output_dir] if args.resume else []) + args.previous_dir,
            ): target
            for target in pending
        }
        for future in as_completed(jobs):
            target = jobs[future]
            try:
                row = future.result()
            except Exception as exc:  # isolation boundary; keep batch alive
                row = {
                    "target_pdb_id": target,
                    "selected": None,
                    "state": "PROCESSING_INCOMPLETE",
                    "errors": [f"ORCHESTRATOR:{type(exc).__name__}:{exc}"],
                    "issues": [],
                }
                write_json(args.output_dir / "targets" / target / "result.json", row)
            results.append(row)
            print(
                f"[RECOVERY_PROGRESS] {len(results)}/{len(targets)} "
                f"{target} {row.get('state')}",
                flush=True,
            )
    results.sort(key=lambda row: str(row.get("target_pdb_id") or ""))
    write_jsonl(args.output_dir / "target_results.jsonl", results)
    selected = [row["selected"] for row in results if isinstance(row.get("selected"), dict)]
    write_jsonl(args.output_dir / "recovered_primary_pairs.jsonl", selected)
    summary = {
        "target_n": len(targets),
        "states": dict(sorted(Counter(str(row.get("state")) for row in results).items())),
        "selected_n": len(selected),
        "exported_sample_n": sum(bool(r.get('sample_dir')) for r in results),
        "search_enabled": args.allow_search,
        "timeout_n": sum(
            any(str(error).startswith("HARD_TIMEOUT_SEC:") for error in row.get("errors", []))
            for row in results
        ),
        "entry_budget": args.entry_budget,
        "target_timeout_sec": args.target_timeout_sec,
        "semantics": "Only the specified release's unresolved targets were processed; accepted records were untouched.",
    }
    write_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
