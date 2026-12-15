#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MultiFlowDock: GPU-aware DDP launcher for training.

Usage pattern (keep `--`):
  python scripts/launch_train_ddp.py \
    --min_free_mem_mb 38000 \
    --max_gpus 2 \
    --gpus auto \
    --wait_for_gpu \
    --resume auto \
    -- \
    --cache_root ... \
    --outdir ... \
    --batch_size 1 \
    --epochs 50 \
    --steps_per_epoch 9709 \
    --lr 3e-4

Notes:
- This launcher selects GPUs (or respects --gpus) and then calls torchrun on scripts/train_se3torsion_fm.py.
- `--resume` is only appended to the training command if you request it here. It requires the training script to support `--resume`.
- By default we set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to reduce fragmentation.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple, Optional


def _eprint(*a, **k):
    print(*a, file=sys.stderr, **k)


def _run(cmd: List[str]) -> str:
    return subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True).strip()


def _query_gpus() -> List[dict]:
    """
    Returns list of dicts: {index:int, free_mb:int, total_mb:int, util:int}
    """
    # nounits => raw ints in MiB/%.
    q = ["nvidia-smi", "--query-gpu=index,memory.free,memory.total,utilization.gpu", "--format=csv,noheader,nounits"]
    out = _run(q)
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            idx = int(parts[0])
            free_mb = int(parts[1])
            total_mb = int(parts[2])
            util = int(parts[3])
        except Exception:
            continue
        gpus.append({"index": idx, "free_mb": free_mb, "total_mb": total_mb, "util": util})
    return gpus


def _select_gpus_auto(min_free_mem_mb: int, max_gpus: int) -> List[int]:
    gpus = _query_gpus()
    # Prefer GPUs that satisfy free mem; tie-break by util (lower better), then free mem (higher better)
    cand = [g for g in gpus if g["free_mb"] >= min_free_mem_mb]
    cand.sort(key=lambda d: (d["util"], -d["free_mb"]))
    selected = [d["index"] for d in cand[:max_gpus]]
    return selected


def _parse_gpu_list(s: str) -> List[int]:
    s = s.strip()
    if not s:
        return []
    # allow "5,7" or "0 1 2"
    toks = re.split(r"[,\s]+", s)
    out = []
    for t in toks:
        if not t:
            continue
        out.append(int(t))
    return out


def _find_arg_value(argv: List[str], key: str) -> Optional[str]:
    # supports "--outdir /path" or "--outdir=/path"
    for i, a in enumerate(argv):
        if a == key and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(key + "="):
            return a.split("=", 1)[1]
    return None


def _latest_ckpt_in_outdir(outdir: Path) -> Optional[Path]:
    if not outdir.exists():
        return None
    # common patterns
    candidates = []
    patterns = [
        "*__ckpt_latest.pt",
        "*__ckpt_last.pt",
        "*__ckpt_epoch*.pt",
        "*__ckpt_step*.pt",
        "ckpt_latest.pt",
        "ckpt_last.pt",
        "ckpt_epoch*.pt",
        "ckpt_step*.pt",
    ]
    for pat in patterns:
        candidates.extend(outdir.glob(pat))
    # filter files only
    candidates = [p for p in candidates if p.is_file()]
    if not candidates:
        return None

    def score(p: Path) -> Tuple[int, int, float]:
        # prioritize epoch/step number if present, else mtime
        name = p.name
        ep = 0
        st = 0
        m1 = re.search(r"epoch(\d+)", name)
        m2 = re.search(r"step(\d+)", name)
        if m1:
            ep = int(m1.group(1))
        if m2:
            st = int(m2.group(1))
        return (ep, st, p.stat().st_mtime)

    candidates.sort(key=score, reverse=True)
    return candidates[0]


def main():
    if "--" in sys.argv:
        sep = sys.argv.index("--")
        launcher_argv = sys.argv[1:sep]
        train_argv = sys.argv[sep + 1:]
    else:
        launcher_argv = sys.argv[1:]
        train_argv = []

    ap = argparse.ArgumentParser(description="GPU-aware DDP launcher (torchrun) for MultiFlowDock training.")
    ap.add_argument("--min_free_mem_mb", type=int, default=30000, help="Minimum free GPU memory (MiB) required per selected GPU.")
    ap.add_argument("--max_gpus", type=int, default=8, help="Maximum number of GPUs to use.")
    ap.add_argument("--gpus", type=str, default="auto", help="Comma/space-separated GPU indices to use, or 'auto'.")
    ap.add_argument("--wait_for_gpu", action="store_true", help="If set and auto selection finds none, wait until GPUs become available.")
    ap.add_argument("--poll_interval", type=float, default=30.0, help="Polling interval (seconds) when waiting for GPUs.")
    ap.add_argument("--no_set_alloc_conf", action="store_true", help="Do not set PYTORCH_CUDA_ALLOC_CONF automatically.")
    ap.add_argument("--resume", type=str, default="none",
                    help="Resume mode: 'none' (default), 'auto' (pick latest ckpt in outdir), or explicit ckpt path. "
                         "This is appended as '--resume <ckpt>' to the training command (training script must support it).")

    args = ap.parse_args(launcher_argv)

    # Default allocator config to reduce fragmentation (can still be overridden externally).
    if (not args.no_set_alloc_conf) and ("PYTORCH_CUDA_ALLOC_CONF" not in os.environ):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    # Select GPUs
    selected: List[int] = []
    if args.gpus.lower() != "auto":
        selected = _parse_gpu_list(args.gpus)
        if not selected:
            raise SystemExit(f"[LAUNCH][ERR] --gpus '{args.gpus}' parsed to empty list.")
        if len(selected) > args.max_gpus:
            selected = selected[: args.max_gpus]
    else:
        while True:
            try:
                selected = _select_gpus_auto(args.min_free_mem_mb, args.max_gpus)
            except Exception as e:
                _eprint(f"[LAUNCH][ERR] nvidia-smi query failed: {e}")
                selected = []
            if selected:
                break
            if not args.wait_for_gpu:
                raise SystemExit(f"[LAUNCH][ERR] No GPUs satisfy min_free_mem_mb={args.min_free_mem_mb}. "
                                 f"Use --wait_for_gpu or lower --min_free_mem_mb.")
            print(f"[LAUNCH] No eligible GPUs yet. Waiting {args.poll_interval:.1f}s ...")
            time.sleep(args.poll_interval)

    # Print GPU status
    try:
        gpus = {g["index"]: g for g in _query_gpus()}
        brief = []
        for gi in selected:
            g = gpus.get(gi, None)
            if g is None:
                brief.append(f"{gi}")
            else:
                used_mb = g["total_mb"] - g["free_mb"]
                brief.append(f"{gi}(used={used_mb}MiB free={g['free_mb']}MiB util={g['util']}%)")
        print("[LAUNCH] Selected GPUs:", ", ".join(brief))
    except Exception:
        print("[LAUNCH] Selected GPUs:", ",".join(map(str, selected)))

    # Map visible devices to selected list (torchrun local ranks map to 0..n-1)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, selected))
    nproc = len(selected)
    print("[LAUNCH] CUDA_VISIBLE_DEVICES=", os.environ["CUDA_VISIBLE_DEVICES"])

    # Determine training script
    train_script = Path(__file__).with_name("train_se3torsion_fm.py")
    if not train_script.exists():
        raise SystemExit(f"[LAUNCH][ERR] training script not found: {train_script}")

    # Ensure ddp flag exists
    if "--ddp" not in train_argv:
        train_argv = ["--ddp"] + train_argv

    # Optional resume
    if args.resume.lower() != "none":
        # only append if training argv doesn't already specify resume
        if ("--resume" not in train_argv) and (not any(a.startswith("--resume=") for a in train_argv)):
            ckpt_path: Optional[str] = None
            if args.resume.lower() == "auto":
                outdir_val = _find_arg_value(train_argv, "--outdir")
                if outdir_val:
                    p = _latest_ckpt_in_outdir(Path(outdir_val))
                    if p is not None:
                        ckpt_path = str(p)
                if ckpt_path is None:
                    print("[LAUNCH][WARN] --resume auto requested but no checkpoint found in outdir; launching without --resume.")
            else:
                ckpt_path = args.resume
                if not Path(ckpt_path).exists():
                    print(f"[LAUNCH][WARN] --resume path does not exist: {ckpt_path} (still passing through).")
            if ckpt_path is not None:
                train_argv = train_argv + ["--resume", ckpt_path]
                print(f"[LAUNCH] Resume: {ckpt_path}")

    cmd = ["torchrun", "--standalone", "--nnodes", "1", "--nproc_per_node", str(nproc), str(train_script)] + train_argv

    # Pretty print command
    printable = " ".join(shlex.quote(c) for c in cmd)
    print("[LAUNCH] cmd:", printable)

    # Execute
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
