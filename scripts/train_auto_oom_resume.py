#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Auto-restart wrapper for long CoFlowDock training runs.

The wrapper intentionally lives outside the trainer:

1. launch the provided training command;
2. append all stdout/stderr to one continuous run log;
3. if the child fails with a CUDA OOM and exposes batch_ids, append those ids to
   an exclusion file;
4. find the newest checkpoint in outdir;
5. relaunch with --resume <latest_ckpt>, --resume_exact_within_epoch 1 and
   --sample_exclude_ids_file <blacklist>.

Put the actual train/torchrun command after "--".
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional, Sequence


OOM_PATTERNS = (
    "CUDA out of memory",
    "OutOfMemoryError",
    "[OOM-DETECTED]",
    "[OOM]",
)


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def eprint(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def quote_cmd(cmd: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(x)) for x in cmd)


def find_arg_value(argv: Sequence[str], key: str) -> Optional[str]:
    for i, arg in enumerate(argv):
        if arg == key and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith(key + "="):
            return arg.split("=", 1)[1]
    return None


def has_flag(argv: Sequence[str], key: str) -> bool:
    return any(arg == key or arg.startswith(key + "=") for arg in argv)


def parse_bool_int(x: object) -> bool:
    return str(x).strip().lower() in {"1", "true", "yes", "y", "on"}


def read_blacklist(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            ids.add(line)
    return ids


def append_blacklist(path: Path, ids: Iterable[str], *, attempt: int, reason: str) -> List[str]:
    existing = read_blacklist(path)
    new_ids = [x for x in sorted(set(ids)) if x and x not in existing]
    if not new_ids:
        return []
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(f"# added_by=train_auto_oom_resume time={now_iso()} attempt={attempt} reason={reason}\n")
        for cid in new_ids:
            f.write(f"{cid}\n")
    return new_ids


def parse_bracket_values(line: str, key: str) -> List[str]:
    m = re.search(rf"{re.escape(key)}=\[(.*?)\]", line)
    if not m:
        return []
    text = "[" + m.group(1) + "]"
    try:
        val = ast.literal_eval(text)
        if isinstance(val, (list, tuple)):
            return [str(x).strip() for x in val if str(x).strip()]
    except Exception:
        pass
    out: List[str] = []
    for raw in m.group(1).split(","):
        s = raw.strip().strip("'\"")
        if s:
            out.append(s)
    return out


def extract_oom_ids_from_line(line: str) -> List[str]:
    if not any(pat in line for pat in OOM_PATTERNS):
        return []
    ids = parse_bracket_values(line, "batch_ids")
    if ids:
        return ids
    return parse_bracket_values(line, "ids")


def line_has_oom(line: str) -> bool:
    return any(pat in line for pat in OOM_PATTERNS)


def scan_log_for_oom_ids(path: Path, *, tail_bytes: int = 8_000_000) -> tuple[bool, List[str]]:
    if not path.exists() or not path.is_file():
        return False, []
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            if tail_bytes > 0 and size > tail_bytes:
                f.seek(max(0, size - tail_bytes))
            text = f.read().decode("utf-8", errors="replace")
    except Exception:
        return False, []
    found_oom = False
    ids: List[str] = []
    for line in text.splitlines():
        if line_has_oom(line):
            found_oom = True
            ids.extend(extract_oom_ids_from_line(line))
    return found_oom, sorted(set(ids))


def ckpt_score(path: Path) -> tuple[int, float, int, int, int]:
    name = path.name
    logical_name = name.split("__", 2)[-1] if "__" in name else name
    step = -1
    epoch = -1
    priority = 0
    if logical_name == "ckpt_latest.pt":
        priority = 4
    elif logical_name == "ckpt_safe_latest.pt":
        priority = 3
    elif logical_name.startswith("ckpt_emergency"):
        priority = 2
    elif logical_name.startswith("ckpt_step"):
        priority = 1
    elif logical_name.startswith("ckpt_epoch"):
        priority = 1
    m = re.search(r"step(\d+)", name)
    if m:
        step = int(m.group(1))
    m = re.search(r"epoch(\d+)", name)
    if m:
        epoch = int(m.group(1))
    try:
        mtime = path.stat().st_mtime
    except Exception:
        mtime = 0.0
    # Regular checkpoints carry optimizer continuity. Prefer the newest regular
    # checkpoint over a newer model-only emergency checkpoint; use emergency
    # weights only when no regular checkpoint is available.
    regular_with_optimizer = 0 if logical_name.startswith("ckpt_emergency_oom") else 1
    return (regular_with_optimizer, mtime, priority, step, epoch)


def latest_checkpoint(outdir: Path, *, min_size_mb: float) -> Optional[Path]:
    if not outdir.exists():
        return None
    patterns = (
        "*__ckpt_latest.pt",
        "*__ckpt_safe_latest.pt",
        "*__ckpt_emergency*.pt",
        "*__ckpt_interrupt*.pt",
        "*__ckpt_step*.pt",
        "*__ckpt_epoch*.pt",
        "ckpt_latest.pt",
        "ckpt_safe_latest.pt",
        "ckpt_emergency*.pt",
        "ckpt_interrupt*.pt",
        "ckpt_step*.pt",
        "ckpt_epoch*.pt",
    )
    candidates: List[Path] = []
    min_size = max(0, int(float(min_size_mb) * 1024 * 1024))
    for pat in patterns:
        for path in outdir.glob(pat):
            if not path.is_file():
                continue
            try:
                if path.stat().st_size < min_size:
                    continue
            except Exception:
                continue
            candidates.append(path)
    if not candidates:
        return None
    candidates.sort(key=ckpt_score, reverse=True)
    return candidates[0]


def is_model_only_emergency_checkpoint(path: Path) -> bool:
    """OOM emergency checkpoints omit optimizer state to maximize save reliability."""
    logical_name = path.name.split("__", 2)[-1] if "__" in path.name else path.name
    return logical_name.startswith("ckpt_emergency_oom")


def _drop_scalar_options(command: Sequence[str], names: Sequence[str]) -> List[str]:
    """Remove scalar CLI options in both ``--name value`` and ``--name=value`` form."""
    blocked = set(names)
    result: List[str] = []
    index = 0
    while index < len(command):
        token = str(command[index])
        matched = token if token in blocked else next(
            (name for name in blocked if token.startswith(name + "=")),
            None,
        )
        if matched is None:
            result.append(token)
            index += 1
            continue
        if token == matched:
            if index + 1 >= len(command):
                raise RuntimeError(f"BARE_SCALAR_OPTION:{matched}")
            index += 2
        else:
            index += 1
    return result


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


def write_state(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def ensure_file(path: Path, header: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(header, encoding="utf-8")


def build_attempt_cmd(base_cmd: Sequence[str], *, ckpt: Optional[Path], blacklist_file: Path, args: argparse.Namespace) -> List[str]:
    cmd = list(base_cmd)
    fixed_end_epoch = int(getattr(args, "fixed_end_epoch", -1) or -1)
    if fixed_end_epoch >= 0:
        cmd.extend(["--epochs", str(fixed_end_epoch), "--epochs_add", "0"])
    if ckpt is not None:
        # Component inputs initialize attempt 1 only. Subsequent attempts resume
        # the run's scoped checkpoint exactly and must not load both sources.
        cmd = _drop_scalar_options(
            cmd,
            (
                "--resume_static_trunk_component",
                "--resume_static_trunk_component_sha256",
                "--resume_denoiser_component",
                "--resume_denoiser_component_sha256",
            ),
        )
        cmd.extend(["--resume", str(ckpt)])
        if parse_bool_int(args.resume_exact):
            cmd.extend([
                "--resume_exact_within_epoch", "1",
                "--resume_reset_epoch_counter", "0",
                "--resume_keep_step_counters", "1",
                # World-size transitions may intentionally set an epoch/offset
                # override on attempt 1. Once this wrapper selects a checkpoint
                # produced in the new run, resume from that checkpoint's exact
                # metadata instead of replaying the transition override.
                "--resume_epoch_override", "-1",
                "--resume_completed_steps_in_epoch_override", "-1",
            ])
        # Regular step/epoch checkpoints restore optimizer continuity. OOM
        # emergency checkpoints are deliberately model-only so they remain
        # reliable when the device is exhausted; resume their learned weights
        # with a fresh optimizer/scaler instead of requesting absent state.
        model_only_emergency = is_model_only_emergency_checkpoint(ckpt)
        restore_optimizer = bool(
            parse_bool_int(args.resume_optimizer_on_restart)
            and not model_only_emergency
        )
        restore_scaler = bool(
            parse_bool_int(args.resume_scaler_on_restart)
            and not model_only_emergency
        )
        cmd.extend(["--resume_load_optimizer", "1" if restore_optimizer else "0"])
        cmd.extend(["--resume_load_scaler", "1" if restore_scaler else "0"])
        if model_only_emergency:
            cmd.extend(["--resume_reset_optimizer_if_partial", "1"])
            if has_flag(cmd, "--resume_override_optimizer_lrs_from_config"):
                # A model-only emergency checkpoint has no Adam state to
                # preserve. Keep the configured absolute LRs, but explicitly
                # disable the restore-only contract instead of failing in a
                # restart loop.
                cmd.extend(["--resume_override_optimizer_lrs_from_config", "0"])
    if parse_bool_int(args.auto_oom_blacklist):
        cmd.extend(["--sample_exclude_ids_file", str(blacklist_file)])
        if parse_bool_int(args.sample_refresh_on_resume):
            cmd.extend(["--sample_refresh_on_resume", "1"])
    if parse_bool_int(getattr(args, "graceful_stop_on_signal", 0)) and not has_flag(cmd, "--graceful_stop_file"):
        cmd.extend(["--graceful_stop_file", str(args.graceful_stop_file_resolved)])
        cmd.extend(["--graceful_stop_check_every_optimizer_steps", "1"])
    return cmd


def stream_child(
    cmd: Sequence[str],
    *,
    run_log: Path,
    attempt_log: Path,
    env: dict,
    graceful_stop_file: Optional[Path] = None,
) -> tuple[int, bool, List[str]]:
    run_log.parent.mkdir(parents=True, exist_ok=True)
    attempt_log.parent.mkdir(parents=True, exist_ok=True)
    found_oom = False
    oom_ids: List[str] = []
    proc = subprocess.Popen(
        list(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
        # On Linux, keep torchrun/workers out of the terminal foreground
        # process group. The wrapper can then turn the first Ctrl+C into a
        # checkpoint request instead of every rank receiving SIGINT at once.
        start_new_session=(os.name == "posix"),
    )

    interrupted = False
    interrupt_count = 0

    def _terminate_child(signum, _frame):
        nonlocal interrupted, interrupt_count
        interrupted = True
        interrupt_count += 1
        if signum == signal.SIGINT and graceful_stop_file is not None and interrupt_count == 1:
            try:
                graceful_stop_file.parent.mkdir(parents=True, exist_ok=True)
                graceful_stop_file.write_text(
                    json.dumps(
                        {
                            "event": "graceful_stop_request",
                            "time": now_iso(),
                            "wrapper_pid": os.getpid(),
                            "child_pid": proc.pid,
                            "signal": int(signum),
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    ) + "\n",
                    encoding="utf-8",
                )
                print(
                    f"\n[AUTO][CTRL_C] graceful checkpoint requested: {graceful_stop_file}\n"
                    "[AUTO][CTRL_C] waiting for the next optimizer boundary; press Ctrl+C again to force termination.",
                    flush=True,
                )
                return
            except Exception as exc:
                eprint(f"[AUTO][CTRL_C] failed to write graceful stop request: {exc}")
        try:
            proc.send_signal(signum)
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass

    old_int = signal.signal(signal.SIGINT, _terminate_child)
    old_term = signal.signal(signal.SIGTERM, _terminate_child)
    try:
        with run_log.open("a", encoding="utf-8", buffering=1) as run_f, attempt_log.open("a", encoding="utf-8", buffering=1) as attempt_f:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                run_f.write(line)
                attempt_f.write(line)
                if line_has_oom(line):
                    found_oom = True
                    oom_ids.extend(extract_oom_ids_from_line(line))
            rc = proc.wait()
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)
    if interrupted:
        return 130, found_oom, sorted(set(oom_ids))
    return int(rc), found_oom, sorted(set(oom_ids))


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Auto OOM blacklist + exact-resume wrapper for MultiFlowDock training.")
    ap.add_argument("--outdir", default="", help="Training output dir. If omitted, parsed from child --outdir.")
    ap.add_argument("--auto-oom-blacklist", type=int, default=0, choices=[0, 1], help="1=append OOM batch_ids to blacklist and restart.")
    ap.add_argument("--blacklist-file", default="", help="Default: <outdir>/auto_oom_blacklist.txt")
    ap.add_argument("--run-log", default="", help="Continuous combined log. Default: <outdir>/run.log")
    ap.add_argument("--event-log", default="", help="JSONL event log. Default: <outdir>/auto_resume_events.jsonl")
    ap.add_argument("--state-json", default="", help="Latest wrapper state. Default: <outdir>/auto_resume_state.json")
    ap.add_argument("--attempt-log-dir", default="", help="Default: <outdir>/auto_resume_attempts")
    ap.add_argument("--max-restarts", type=int, default=50)
    ap.add_argument("--max-auto-exclude", type=int, default=200)
    ap.add_argument("--sleep-after-fail-sec", type=float, default=20.0)
    ap.add_argument("--min-ckpt-size-mb", type=float, default=1.0)
    ap.add_argument("--resume-latest-on-first", type=int, default=1, choices=[0, 1])
    ap.add_argument("--resume-exact", type=int, default=1, choices=[0, 1])
    ap.add_argument("--resume-optimizer-on-restart", type=int, default=1, choices=[0, 1], help="Restore optimizer from regular checkpoints; model-only emergency checkpoints reset it automatically.")
    ap.add_argument("--resume-scaler-on-restart", type=int, default=1, choices=[0, 1], help="Restore scaler from regular checkpoints; model-only emergency checkpoints reset it automatically.")
    ap.add_argument("--fixed-end-epoch", type=int, default=-1, help="Append --epochs N --epochs_add 0 on every attempt. Use this to prevent epochs_add from extending training after restarts.")
    ap.add_argument("--sample-refresh-on-resume", type=int, default=1, choices=[0, 1])
    ap.add_argument("--stop-if-no-new-oom-id", type=int, default=1, choices=[0, 1])
    ap.add_argument(
        "--graceful-stop-on-signal",
        type=int,
        default=0,
        choices=[0, 1],
        help="1=first Ctrl+C requests a full checkpoint at the next optimizer boundary; second Ctrl+C forces termination.",
    )
    ap.add_argument(
        "--graceful-stop-file",
        default="",
        help="Default: <outdir>/graceful_stop.request",
    )
    ap.add_argument("--dry-run", type=int, default=0, choices=[0, 1])
    return ap


def parse_args(argv: Sequence[str]) -> tuple[argparse.Namespace, List[str]]:
    ap = build_argparser()
    if "--" not in argv:
        if any(a in {"-h", "--help"} for a in argv):
            ap.parse_args(list(argv))
        raise SystemExit("Usage: train_auto_oom_resume.py [wrapper args] -- <full training command>")
    sep = list(argv).index("--")
    wrapper_argv = list(argv[:sep])
    child_cmd = list(argv[sep + 1:])
    args = ap.parse_args(wrapper_argv)
    if not child_cmd:
        raise SystemExit("No child training command after --")
    return args, child_cmd


def main(argv: Sequence[str] | None = None) -> int:
    args, child_cmd = parse_args(sys.argv[1:] if argv is None else argv)
    outdir_s = args.outdir or find_arg_value(child_cmd, "--outdir")
    if not outdir_s:
        raise SystemExit("--outdir was not provided and child command has no --outdir")
    outdir = Path(outdir_s).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    blacklist_file = Path(args.blacklist_file).expanduser().resolve() if args.blacklist_file else outdir / "auto_oom_blacklist.txt"
    run_log = Path(args.run_log).expanduser().resolve() if args.run_log else outdir / "run.log"
    event_log = Path(args.event_log).expanduser().resolve() if args.event_log else outdir / "auto_resume_events.jsonl"
    state_json = Path(args.state_json).expanduser().resolve() if args.state_json else outdir / "auto_resume_state.json"
    attempt_dir = Path(args.attempt_log_dir).expanduser().resolve() if args.attempt_log_dir else outdir / "auto_resume_attempts"
    graceful_stop_file = (
        Path(args.graceful_stop_file).expanduser().resolve()
        if args.graceful_stop_file else outdir / "graceful_stop.request"
    )
    args.graceful_stop_file_resolved = graceful_stop_file
    attempt_dir.mkdir(parents=True, exist_ok=True)

    ensure_file(
        blacklist_file,
        "# MultiFlowDock auto OOM blacklist\n"
        "# one complex id per line; comments after # are ignored\n",
    )

    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    restarts = 0
    attempt = 0
    last_rc = 0
    while True:
        attempt += 1
        excluded = read_blacklist(blacklist_file)
        if len(excluded) > int(args.max_auto_exclude):
            eprint(f"[AUTO][STOP] exclusion count {len(excluded)} exceeds max_auto_exclude={args.max_auto_exclude}")
            return 20

        ckpt: Optional[Path] = None
        if attempt > 1 or parse_bool_int(args.resume_latest_on_first):
            ckpt = latest_checkpoint(outdir, min_size_mb=float(args.min_ckpt_size_mb))

        attempt_log = attempt_dir / f"attempt_{attempt:03d}.log"
        if graceful_stop_file.exists():
            graceful_stop_file.unlink()
        cmd = build_attempt_cmd(child_cmd, ckpt=ckpt, blacklist_file=blacklist_file, args=args)

        header = (
            f"\n[AUTO][ATTEMPT_START] time={now_iso()} attempt={attempt} restarts={restarts} "
            f"auto_oom_blacklist={int(parse_bool_int(args.auto_oom_blacklist))} "
            f"excluded_count={len(excluded)} ckpt={str(ckpt) if ckpt else 'none'}\n"
            f"[AUTO][BLACKLIST] {blacklist_file}\n"
            f"[AUTO][CMD] {quote_cmd(cmd)}\n"
        )
        print(header, end="", flush=True)
        with run_log.open("a", encoding="utf-8", buffering=1) as f:
            f.write(header)
        with attempt_log.open("a", encoding="utf-8", buffering=1) as f:
            f.write(header)

        state = {
            "time": now_iso(),
            "status": "running",
            "attempt": attempt,
            "restarts": restarts,
            "outdir": str(outdir),
            "run_log": str(run_log),
            "attempt_log": str(attempt_log),
            "blacklist_file": str(blacklist_file),
            "excluded_count": len(excluded),
            "ckpt": str(ckpt) if ckpt else None,
            "cmd": cmd,
        }
        write_state(state_json, state)
        append_jsonl(event_log, {**state, "event": "attempt_start"})

        if parse_bool_int(args.dry_run):
            print("[AUTO][DRY_RUN] not launching child command", flush=True)
            return 0

        rc, found_oom_stream, oom_ids_stream = stream_child(
            cmd,
            run_log=run_log,
            attempt_log=attempt_log,
            env=env,
            graceful_stop_file=(graceful_stop_file if parse_bool_int(args.graceful_stop_on_signal) else None),
        )
        last_rc = rc
        found_oom_file, oom_ids_file = scan_log_for_oom_ids(attempt_log)
        found_oom = bool(found_oom_stream or found_oom_file)
        oom_ids = sorted(set(oom_ids_stream) | set(oom_ids_file))

        footer = (
            f"\n[AUTO][ATTEMPT_END] time={now_iso()} attempt={attempt} rc={rc} "
            f"found_oom={int(found_oom)} oom_ids={','.join(oom_ids) if oom_ids else 'none'}\n"
        )
        print(footer, end="", flush=True)
        with run_log.open("a", encoding="utf-8", buffering=1) as f:
            f.write(footer)
        with attempt_log.open("a", encoding="utf-8", buffering=1) as f:
            f.write(footer)
        append_jsonl(event_log, {
            "event": "attempt_end",
            "time": now_iso(),
            "attempt": attempt,
            "rc": rc,
            "found_oom": found_oom,
            "oom_ids": oom_ids,
        })

        if rc == 130:
            write_state(
                state_json,
                {**state, "time": now_iso(), "status": "interrupted_after_checkpoint_request", "rc": rc},
            )
            return rc

        if rc == 0:
            write_state(state_json, {**state, "time": now_iso(), "status": "finished", "rc": rc})
            return 0
        if not parse_bool_int(args.auto_oom_blacklist):
            write_state(state_json, {**state, "time": now_iso(), "status": "failed_auto_disabled", "rc": rc})
            return rc
        if not found_oom:
            write_state(state_json, {**state, "time": now_iso(), "status": "failed_non_oom", "rc": rc})
            return rc
        if not oom_ids:
            msg = "[AUTO][STOP] OOM detected but no batch_ids/ids were parsed; refusing blind restart."
            print(msg, flush=True)
            append_jsonl(event_log, {"event": "stop_no_oom_ids", "time": now_iso(), "attempt": attempt, "rc": rc})
            write_state(state_json, {**state, "time": now_iso(), "status": "failed_no_oom_ids", "rc": rc})
            return 21

        new_ids = append_blacklist(blacklist_file, oom_ids, attempt=attempt, reason=f"oom_rc_{rc}")
        if not new_ids and parse_bool_int(args.stop_if_no_new_oom_id):
            msg = "[AUTO][STOP] OOM ids were already blacklisted; refusing infinite restart loop."
            print(msg, flush=True)
            append_jsonl(event_log, {"event": "stop_no_new_ids", "time": now_iso(), "attempt": attempt, "rc": rc, "oom_ids": oom_ids})
            write_state(state_json, {**state, "time": now_iso(), "status": "failed_no_new_oom_ids", "rc": rc, "oom_ids": oom_ids})
            return 22

        excluded_after = read_blacklist(blacklist_file)
        append_jsonl(event_log, {
            "event": "blacklist_append",
            "time": now_iso(),
            "attempt": attempt,
            "new_ids": new_ids,
            "blacklist_file": str(blacklist_file),
            "excluded_count": len(excluded_after),
        })
        print(
            f"[AUTO][BLACKLIST_APPEND] new_ids={','.join(new_ids) if new_ids else 'none'} "
            f"excluded_count={len(excluded_after)} file={blacklist_file}",
            flush=True,
        )

        restarts += 1
        if restarts > int(args.max_restarts):
            write_state(state_json, {**state, "time": now_iso(), "status": "failed_max_restarts", "rc": rc})
            eprint(f"[AUTO][STOP] restarts={restarts} exceeds max_restarts={args.max_restarts}")
            return 23
        sleep_s = max(0.0, float(args.sleep_after_fail_sec))
        print(f"[AUTO][RESTART] sleeping {sleep_s:.1f}s before resume from latest checkpoint...", flush=True)
        time.sleep(sleep_s)

    return last_rc


if __name__ == "__main__":
    raise SystemExit(main())
