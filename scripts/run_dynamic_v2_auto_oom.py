#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence


from multiflowdock.cuda_oom import is_cuda_oom_message


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _find_option(command: Sequence[str], name: str) -> str | None:
    for index, value in enumerate(command):
        if value == name and index + 1 < len(command):
            return command[index + 1]
        if value.startswith(name + "="):
            return value.split("=", 1)[1]
    return None


def _replace_option(command: Sequence[str], name: str, value: object) -> list[str]:
    result: list[str] = []
    index = 0
    while index < len(command):
        current = command[index]
        if current == name:
            index += 2
            continue
        if current.startswith(name + "="):
            index += 1
            continue
        result.append(current)
        index += 1
    result.extend((name, str(value)))
    return result


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _read_uid_list(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {
        line.split("#", 1)[0].strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.split("#", 1)[0].strip()
    }


def _append_uid_list(path: Path, values: Sequence[str]) -> list[str]:
    existing = _read_uid_list(path)
    additions = sorted({str(value) for value in values if str(value)} - existing)
    if not additions:
        return []
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        if not existing:
            handle.write("# Dynamic V2/V3 activation-CPU-offload sample UIDs\n")
        for value in additions:
            handle.write(value + "\n")
    return additions


def _extract_oom_sample_uids(line: str) -> list[str]:
    if "[DYNAMIC_V2_OOM]" not in line:
        return []
    match = re.search(r"sample_uids=(\[[^\]]*\])", line)
    if match is None:
        return []
    try:
        values = json.loads(match.group(1))
    except json.JSONDecodeError:
        return []
    return [str(value) for value in values] if isinstance(values, list) else []


def _extract_sample_memory_report(line: str) -> tuple[str, str] | None:
    if "[DYNAMIC_V2_OOM]" not in line:
        return None
    uids = _extract_oom_sample_uids(line)
    route = re.search(r"\bsample_memory_route=(standard|tile_offload)\b", line)
    return (uids[0], route.group(1)) if len(uids) == 1 and route else ("", "unverified")


def _stream_attempt(
    command: Sequence[str],
    run_log: Path,
    attempt_log: Path,
    outdir: Path,
) -> tuple[int, bool, list[str] | list[tuple[str, str]]]:
    run_log.parent.mkdir(parents=True, exist_ok=True)
    attempt_log.parent.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(
        list(command),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        start_new_session=(os.name == "posix"),
        env={**os.environ, "PYTHONUNBUFFERED": "1", "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1"},
    )
    oom_seen = False
    oom_sample_uids: set[str] = set()
    attest_routes = _find_option(command, "--activation-edge-tile-ids-file") is not None
    reports: set[tuple[str, str]] = set()
    interrupt_count = 0

    def handle_signal(signum, _frame):
        nonlocal interrupt_count
        interrupt_count += 1
        if interrupt_count == 1:
            if outdir.is_dir():
                (outdir / "graceful_stop.request").write_text(
                    json.dumps({"time": _now(), "signal": signum, "wrapper_pid": os.getpid()})
                    + "\n",
                    encoding="utf-8",
                )
                print(
                    "[DYNAMIC_V2_AUTO][STOP_REQUESTED] waiting for the next optimizer boundary; "
                    "send the signal again to force termination",
                    flush=True,
                )
                return
            print(
                "[DYNAMIC_V2_AUTO][STOP_BEFORE_RUN_INIT] forwarding signal to child",
                flush=True,
            )
        try:
            if os.name == "posix":
                os.killpg(process.pid, signum)
            else:
                process.send_signal(signum)
        except ProcessLookupError:
            pass

    previous_int = signal.signal(signal.SIGINT, handle_signal)
    previous_term = signal.signal(signal.SIGTERM, handle_signal)
    try:
        with run_log.open("a", encoding="utf-8", buffering=1) as combined, attempt_log.open(
            "a", encoding="utf-8", buffering=1
        ) as attempt:
            assert process.stdout is not None
            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                combined.write(line)
                attempt.write(line)
                if is_cuda_oom_message(line):
                    oom_seen = True
                    if attest_routes:
                        report = _extract_sample_memory_report(line)
                        if report is not None:
                            reports.add(report)
                    else:
                        oom_sample_uids.update(_extract_oom_sample_uids(line))
            return int(process.wait()), oom_seen, sorted(reports if attest_routes else oom_sample_uids)
    finally:
        signal.signal(signal.SIGINT, previous_int)
        signal.signal(signal.SIGTERM, previous_term)


def _parse(argv: Sequence[str]) -> tuple[argparse.Namespace, list[str]]:
    if "--" not in argv:
        raise SystemExit(
            "Usage: run_dynamic_v2_auto_oom.py [wrapper options] -- <torchrun training command>"
        )
    split = list(argv).index("--")
    parser = argparse.ArgumentParser(
        description="Exact-resume CUDA OOM recovery for Dynamic V2/V3 training"
    )
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--max-restarts", type=int, default=50,
                        help="Deprecated compatibility option; sample quarantine has no count/restart cap")
    parser.add_argument("--sleep-after-oom-sec", type=float, default=15.0)
    parser.add_argument("--recovery-save-every-steps", type=int, default=100)
    parser.add_argument("--resume-existing", type=int, choices=(0, 1), default=1)
    parser.add_argument("--sidecars-inside-run", type=int, choices=(0, 1), default=0,
                        help="Keep logs, OOM state and UID lists inside --outdir; default preserves legacy paths")
    parser.add_argument("--inherit-oom-state-from", type=Path,
                        help="New population only: snapshot prior UID lists into this new run")
    parser.add_argument("--sample-edge-tiling", action="store_true",
                        help="Use attested S² tiling + offload before quarantining a sample")
    parser.add_argument("--initial-edge-tile-uids", type=Path,
                        help="Seed the new run with independently validated low-memory UIDs")
    args = parser.parse_args(list(argv[:split]))
    child = list(argv[split + 1 :])
    if not child:
        raise SystemExit("Missing child command")
    return args, child


def main(argv: Sequence[str] | None = None) -> int:
    args, base_command = _parse(sys.argv[1:] if argv is None else argv)
    if args.max_restarts < 0 or args.recovery_save_every_steps < 1:
        raise ValueError("DYNAMIC_V2_AUTO_RECOVERY_CONFIG_INVALID")
    if (args.sample_edge_tiling and args.inherit_oom_state_from
            or args.initial_edge_tile_uids and not args.sample_edge_tiling):
        raise ValueError("DYNAMIC_V2_AUTO_EDGE_TILE_INITIALIZATION_CONFLICT")
    outdir = Path(args.outdir).expanduser().resolve()
    child_outdir = _find_option(base_command, "--outdir")
    if child_outdir is None or Path(child_outdir).expanduser().resolve() != outdir:
        raise ValueError("DYNAMIC_V2_AUTO_OUTDIR_MISMATCH")

    recovery_state = outdir / "recovery" / "training_state_latest.pt"
    def sidecar(name: str) -> Path:
        return outdir / name if args.sidecars_inside_run else Path(f"{outdir}.{name}")

    selective_offload_file = sidecar("activation_cpu_offload_sample_uids.txt")
    tile_file = sidecar("activation_edge_tile_sample_uids.txt")
    quarantine_file = sidecar("oom_quarantine_sample_uids.txt")
    run_log = sidecar("auto_oom.log")
    state_json = sidecar("auto_oom_state.json")
    attempt_dir = sidecar("auto_oom_attempts")

    existing_resume = bool(args.resume_existing and recovery_state.is_file())
    if args.sample_edge_tiling and existing_resume and not tile_file.is_file():
        raise ValueError("DYNAMIC_V2_AUTO_EDGE_TILE_RESUME_MISSING_ROUTE_STATE")
    if not args.sample_edge_tiling and tile_file.exists():
        raise ValueError("DYNAMIC_V2_AUTO_EDGE_TILE_RESUME_REQUIRES_POLICY")
    seed_tiles = []
    if args.initial_edge_tile_uids:
        if existing_resume or not args.initial_edge_tile_uids.is_file():
            raise ValueError("DYNAMIC_V2_AUTO_EDGE_TILE_INVALID_INITIAL_UIDS")
        seed_tiles = sorted(_read_uid_list(args.initial_edge_tile_uids))
    if outdir.exists() and not existing_resume:
        launcher_only = (args.sidecars_inside_run and outdir.is_dir()
                         and {entry.name for entry in outdir.iterdir()} == {"launcher.log"}
                         and (outdir / "launcher.log").is_file()
                         and not (outdir / "launcher.log").is_symlink())
        if not launcher_only:
            raise FileExistsError(
                f"DYNAMIC_V2_AUTO_OUTDIR_EXISTS_WITHOUT_RECOVERY_STATE:{outdir}"
            )
    attempt_dir.mkdir(parents=True, exist_ok=True)
    if args.sample_edge_tiling and not existing_resume:
        with tile_file.open("x", encoding="utf-8") as handle:
            handle.writelines(uid + "\n" for uid in seed_tiles)
    if args.inherit_oom_state_from and not existing_resume:
        source = args.inherit_oom_state_from.resolve()
        if source == outdir:
            raise ValueError("OOM_INHERIT_SOURCE_IS_DESTINATION")
        for name, destination in (
            ("activation_cpu_offload_sample_uids.txt", selective_offload_file),
            ("oom_quarantine_sample_uids.txt", quarantine_file),
        ):
            path = source / name
            if not path.is_file():
                raise FileNotFoundError(path)
            _append_uid_list(destination, sorted(_read_uid_list(path)))
        print(f"[DYNAMIC_V2_AUTO][INHERITED_OOM_STATE] source={source} "
              f"offload={len(_read_uid_list(selective_offload_file))} "
              f"quarantine={len(_read_uid_list(quarantine_file))}", flush=True)
    # An explicit new invocation resumes a previously stopped run. Preserve
    # the consumed request; never clear requests during an automatic retry.
    stop_file = outdir / "graceful_stop.request"
    if existing_resume and stop_file.is_file():
        archived = outdir / "recovery" / f"consumed_stop_{time.time_ns()}.request"
        stop_file.replace(archived)

    restarts = 0
    attempt_number = 0
    low_memory_mode = False  # Global offload is deliberately forbidden in this runner.
    base_command = _replace_option(base_command, "--activation-cpu-offload", 0)
    while True:
        attempt_number += 1
        command = _replace_option(
            base_command,
            "--recovery-save-every-steps",
            args.recovery_save_every_steps,
        )
        if existing_resume or restarts > 0:
            if not recovery_state.is_file():
                raise FileNotFoundError(
                    f"DYNAMIC_V2_AUTO_RECOVERY_STATE_MISSING:{recovery_state}"
                )
            command = _replace_option(command, "--resume-state", recovery_state)
        if selective_offload_file.is_file():
            command = _replace_option(
                command,
                "--activation-cpu-offload-ids-file",
                selective_offload_file,
            )
        if quarantine_file.is_file():
            command = _replace_option(command, "--oom-quarantine-ids-file", quarantine_file)
        if args.sample_edge_tiling:
            command = _replace_option(command, "--activation-edge-tile-ids-file", tile_file)

        attempt_log = attempt_dir / f"attempt_{attempt_number:03d}.log"
        event = {
            "time": _now(),
            "status": "running",
            "attempt": attempt_number,
            "restarts": restarts,
            "low_memory_mode": low_memory_mode,
            "outdir": str(outdir),
            "recovery_state": str(recovery_state) if recovery_state.is_file() else None,
            "command": command,
        }
        _atomic_json(state_json, event)
        header = (
            f"\n[DYNAMIC_V2_AUTO][ATTEMPT_START] attempt={attempt_number} "
            f"restarts={restarts} low_memory_mode={int(low_memory_mode)} time={event['time']}\n"
            f"[DYNAMIC_V2_AUTO][COMMAND] {' '.join(shlex.quote(x) for x in command)}\n"
        )
        print(header, end="", flush=True)
        with run_log.open("a", encoding="utf-8") as handle:
            handle.write(header)
        with attempt_log.open("a", encoding="utf-8") as handle:
            handle.write(header)

        return_code, oom_seen, reported = _stream_attempt(
            command, run_log, attempt_log, outdir
        )
        oom_sample_uids = sorted({uid for uid, _ in reported if uid}) if args.sample_edge_tiling else reported
        footer = (
            f"\n[DYNAMIC_V2_AUTO][ATTEMPT_END] attempt={attempt_number} "
            f"rc={return_code} oom={int(oom_seen)} "
            f"oom_sample_uids={','.join(oom_sample_uids) if oom_sample_uids else 'none'} "
            f"time={_now()}\n"
        )
        print(footer, end="", flush=True)
        with run_log.open("a", encoding="utf-8") as handle:
            handle.write(footer)

        if stop_file.exists():
            _atomic_json(state_json, {**event, "status": "stopped", "return_code": return_code})
            return return_code
        if return_code == 0:
            _atomic_json(state_json, {**event, "status": "finished", "return_code": 0})
            return 0
        if not oom_seen:
            _atomic_json(
                state_json,
                {**event, "status": "failed_non_oom", "return_code": return_code},
            )
            return return_code
        if not recovery_state.is_file():
            _atomic_json(
                state_json,
                {**event, "status": "failed_no_recovery_state", "return_code": return_code},
            )
            return 31
        if not oom_sample_uids or set(oom_sample_uids) & _read_uid_list(quarantine_file):
            _atomic_json(state_json, {**event, "status": "failed_unlocalized_or_quarantined_oom", "return_code": return_code})
            print("[DYNAMIC_V2_AUTO][STOP] OOM is not attributable to a new active sample", flush=True)
            return 34
        if args.sample_edge_tiling:
            tiled = _read_uid_list(tile_file)
            if any(not uid or route != ("tile_offload" if uid in tiled else "standard")
                   for uid, route in reported):
                _atomic_json(state_json, {**event, "status": "failed_unverified_memory_route",
                                          "reports": reported, "return_code": return_code})
                return 34
            isolated = _append_uid_list(quarantine_file, sorted(set(oom_sample_uids) & tiled))
            new_offload_uids = _append_uid_list(tile_file, sorted(set(oom_sample_uids) - tiled))
            reason = "CUDA_OOM_CONFIRMED_WITH_EDGE_TILE_AND_SELECTIVE_OFFLOAD"
        else:
            previously_offloaded = _read_uid_list(selective_offload_file)
            isolated = _append_uid_list(quarantine_file, sorted(set(oom_sample_uids) & previously_offloaded))
            new_offload_uids = _append_uid_list(selective_offload_file, oom_sample_uids)
            reason = "CUDA_OOM_REPEATED_WITH_SELECTIVE_OFFLOAD"
        restarts += 1
        existing_resume = True
        if isolated:
            with sidecar("oom_quarantine_events.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"time": _now(), "sample_uids": isolated,
                    "reason": reason,
                    "attempt_log": str(attempt_log)}, sort_keys=True) + "\n")
            print(f"[DYNAMIC_V2_AUTO][QUARANTINED] new={isolated} total={len(_read_uid_list(quarantine_file))}; remaining samples continue; no count limit", flush=True)
        print(
            "[DYNAMIC_V2_AUTO][OOM_RECOVERY] "
            f"resume={recovery_state} "
            f"new_selective_offload_uids={','.join(new_offload_uids) if new_offload_uids else 'none'} "
            f"global_activation_cpu_offload={int(low_memory_mode)} "
            f"sleep_sec={args.sleep_after_oom_sec}",
            flush=True,
        )
        time.sleep(max(0.0, args.sleep_after_oom_sec))


if __name__ == "__main__":
    raise SystemExit(main())
