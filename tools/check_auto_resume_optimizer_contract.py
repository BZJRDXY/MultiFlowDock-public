#!/usr/bin/env python
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "train_auto_oom_resume.py"
spec = importlib.util.spec_from_file_location("train_auto_oom_resume", SCRIPT)
if spec is None or spec.loader is None:
    raise RuntimeError(f"cannot import {SCRIPT}")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def last_value(cmd: list[str], key: str) -> str | None:
    values = [cmd[i + 1] for i, token in enumerate(cmd[:-1]) if token == key]
    return values[-1] if values else None


def main() -> None:
    args = argparse.Namespace(
        fixed_end_epoch=-1,
        resume_exact=1,
        resume_optimizer_on_restart=1,
        resume_scaler_on_restart=1,
        auto_oom_blacklist=1,
        sample_refresh_on_resume=1,
    )
    base = [
        "python", "train.py",
        "--resume_load_optimizer", "0",
        "--resume_load_scaler", "0",
        "--resume_override_optimizer_lrs_from_config", "1",
        "--outdir", "/tmp/out",
    ]
    with tempfile.TemporaryDirectory() as tmp:
        blacklist = Path(tmp) / "blacklist.txt"
        first = module.build_attempt_cmd(base, ckpt=None, blacklist_file=blacklist, args=args)
        if last_value(first, "--resume_load_optimizer") != "0":
            raise AssertionError("attempt 1 must preserve migration-time fresh optimizer semantics")
        resumed = module.build_attempt_cmd(
            base,
            ckpt=Path(tmp) / "ckpt_step500.pt",
            blacklist_file=blacklist,
            args=args,
        )
        emergency = module.build_attempt_cmd(
            base,
            ckpt=Path(tmp) / "ckpt_emergency_oom_E1_S4887.pt",
            blacklist_file=blacklist,
            args=args,
        )
    if last_value(resumed, "--resume_load_optimizer") != "1":
        raise AssertionError("restart did not override optimizer restore to 1")
    if last_value(resumed, "--resume_load_scaler") != "1":
        raise AssertionError("restart did not override scaler restore to 1")
    if last_value(resumed, "--resume_reset_epoch_counter") != "0":
        raise AssertionError("restart did not preserve exact intra-epoch counters")
    if last_value(resumed, "--resume_exact_within_epoch") != "1":
        raise AssertionError("restart did not enable exact intra-epoch resume")
    if last_value(emergency, "--resume_load_optimizer") != "0":
        raise AssertionError("model-only emergency checkpoint must reset optimizer")
    if last_value(emergency, "--resume_load_scaler") != "0":
        raise AssertionError("model-only emergency checkpoint must reset scaler")
    if last_value(emergency, "--resume_reset_optimizer_if_partial") != "1":
        raise AssertionError("emergency resume must allow a fresh optimizer")
    if last_value(resumed, "--resume_override_optimizer_lrs_from_config") != "1":
        raise AssertionError("regular restart must preserve absolute LR override")
    if last_value(emergency, "--resume_override_optimizer_lrs_from_config") != "0":
        raise AssertionError("model-only emergency restart must disable restore-only LR override")
    print(
        "[AUTO_RESUME_OPTIMIZER_CONTRACT_OK] "
        "first_optimizer=0 regular_restart_optimizer=1 regular_restart_scaler=1 "
        "emergency_restart_optimizer=0 emergency_restart_scaler=0"
    )


if __name__ == "__main__":
    main()
