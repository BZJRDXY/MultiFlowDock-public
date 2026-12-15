"""One scheduled, cooperative 4 -> 2 GPU transition around the existing OOM runner."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from run_dynamic_v2_auto_oom import _find_option, _replace_option


def phase_command(training_args, gpus, accumulation, recovery_every):
    if _find_option(training_args, "--batch-size") != "1":
        raise ValueError("GPU transition requires explicit --batch-size 1")
    outdir = _find_option(training_args, "--outdir")
    if not outdir:
        raise ValueError("Missing training --outdir")
    args = _replace_option(training_args, "--grad-accum-steps", accumulation)
    args = _replace_option(args, "--allow-world-size-transition", 1)
    scripts = Path(__file__).resolve().parent
    return [sys.executable, str(scripts / "run_dynamic_v2_auto_oom.py"),
            "--outdir", outdir, "--recovery-save-every-steps", str(recovery_every), "--",
            sys.executable, "-m", "torch.distributed.run", "--standalone",
            "--nproc_per_node", str(len(gpus.split(","))),
            str(scripts / "train_dynamic_v2.py"), *args]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    split = argv.index("--")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--switch-at", required=True, help="ISO timestamp with timezone, e.g. 2026-09-13T09:30:00+08:00")
    parser.add_argument("--recovery-save-every-steps", type=int, default=100)
    parser.add_argument("--stop-at", help="Final graceful stop timestamp with timezone; replaces epoch/step budget")
    options = parser.parse_args(argv[:split])
    training = argv[split + 1:]
    deadline = datetime.fromisoformat(options.switch_at)
    if deadline.tzinfo is None:
        raise ValueError("switch-at must include timezone")
    final_deadline = datetime.fromisoformat(options.stop_at) if options.stop_at else None
    if final_deadline is not None:
        if final_deadline.tzinfo is None:
            raise ValueError("stop-at must include timezone")
        if final_deadline <= deadline:
            raise ValueError("stop-at must be later than switch-at")
        # Keep the natural DataLoader passes; only the stopping criterion changes.
        training = _replace_option(training, "--epochs", sys.maxsize)
        training = _replace_option(training, "--max-steps", 0)
        print(f"[TIME_BUDGET] switch_at={deadline.isoformat()} stop_at={final_deadline.isoformat()}", flush=True)
    raw_outdir = _find_option(training, "--outdir")
    if not raw_outdir:
        raise ValueError("Missing --outdir")
    outdir = Path(raw_outdir).resolve()
    request = outdir / "graceful_stop.request"
    recovery = outdir / "recovery" / "training_state_latest.pt"
    cancelled = False
    child = None

    def stop(_signum, _frame):
        nonlocal cancelled
        cancelled = True
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGTERM)

    old_handlers = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        # New jobs always exercise the initial phase. Existing jobs restarted
        # after the deadline go directly to 2,3 (the trainer validates the state).
        first_phase = 1 if recovery.is_file() and time.time() >= deadline.timestamp() else 0
        for phase in range(first_phase, 2):
            gpus, accum = (("0,1,2,3", 1), ("2,3", 2))[phase]
            if cancelled:
                return 130
            if final_deadline is not None and time.time() >= final_deadline.timestamp():
                print("[TIME_BUDGET_COMPLETE] no further training launched", flush=True)
                return 0
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus, PYTHONUNBUFFERED="1")
            command = phase_command(training, gpus, accum, options.recovery_save_every_steps)
            print(f"[GPU_PHASE_START] gpus={gpus} accumulation={accum} effective_batch=4", flush=True)
            child = subprocess.Popen(command, env=environment)
            scheduled = False
            final_requested = False
            while child.poll() is None:
                if (final_deadline is not None and not cancelled and not final_requested
                        and time.time() >= final_deadline.timestamp()):
                    try:
                        with request.open("x", encoding="utf-8") as handle:
                            handle.write("scheduled_final_stop\n")
                    except FileExistsError:
                        pass  # An existing stop is already sufficient; never clear it.
                    final_requested = True
                    print("[FINAL_STOP_REQUESTED] waiting for checkpoint and process exit", flush=True)
                elif (phase == 0 and not cancelled and not scheduled
                        and time.time() >= deadline.timestamp()
                        and (outdir / "run_config.json").is_file()):
                    try:
                        # Never consume/override a stop requested by the user.
                        with request.open("x", encoding="utf-8") as handle:
                            handle.write("scheduled_gpu_transition\n")
                        scheduled = True
                        print("[GPU_SWITCH_REQUESTED] waiting for optimizer boundary and checkpoint; no forced kill", flush=True)
                    except FileExistsError:
                        cancelled = True
                time.sleep(1)
            rc = child.wait()
            if rc or cancelled:
                return rc or 130
            if final_requested:
                status = json.loads(Path(str(outdir) + ".auto_oom_state.json").read_text(encoding="utf-8"))
                if status.get("status") != "stopped" or not recovery.is_file():
                    raise RuntimeError("FINAL_STOP_DID_NOT_SAVE_RECOVERY_STATE")
                print("[TIME_BUDGET_COMPLETE] checkpoint saved; no restart", flush=True)
                return 0
            if phase == 1 or not scheduled:
                return 0
            status = json.loads(Path(str(outdir) + ".auto_oom_state.json").read_text(encoding="utf-8"))
            if status.get("status") != "stopped" or not recovery.is_file():
                raise RuntimeError("GPU_SWITCH_DID_NOT_SAVE_RECOVERY_STATE")
            print("[GPU_0123_RELEASED] starting optimizer/sample-position continuation on GPU2,3; RNG reseeded", flush=True)
        return 0
    finally:
        for s, handler in old_handlers.items():
            signal.signal(s, handler)


if __name__ == "__main__":
    raise SystemExit(main())
