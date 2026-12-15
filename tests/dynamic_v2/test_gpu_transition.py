from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location("gpu_transition_test", SCRIPTS / "run_dynamic_v2_gpu_transition.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
sys.path.pop(0)


@pytest.mark.parametrize("failed,user_stop", [(False, False), (True, False), (False, True)])
def test_scheduled_switch_only_after_clean_saved_stop(tmp_path, monkeypatch, failed, user_stop):
    outdir = tmp_path / "run"
    calls = []
    class Process:
        def __init__(self, command, env):
            calls.append((command, env))
            self.n = 0
            outdir.mkdir(exist_ok=True)
            (outdir / "run_config.json").write_text("{}")
            if user_stop:
                (outdir / "graceful_stop.request").write_text("user")
        def poll(self):
            self.n += 1
            return None if self.n == 1 else (1 if failed else 0)
        def wait(self):
            (outdir / "recovery").mkdir(exist_ok=True)
            (outdir / "recovery/training_state_latest.pt").write_bytes(b"test")
            Path(str(outdir) + ".auto_oom_state.json").write_text(json.dumps({"status": "stopped"}))
            return 1 if failed else 0
    monkeypatch.setattr(MODULE.subprocess, "Popen", Process)
    monkeypatch.setattr(MODULE.time, "sleep", lambda _: None)
    rc = MODULE.main(["--switch-at", "2020-01-01T09:30:00+08:00", "--",
                      "--outdir", str(outdir), "--batch-size", "1"])
    assert rc == (1 if failed else 130 if user_stop else 0)
    assert len(calls) == (1 if failed or user_stop else 2)
    assert calls[0][1]["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"
    if len(calls) == 2:
        assert calls[1][1]["CUDA_VISIBLE_DEVICES"] == "2,3"
        assert MODULE._find_option(calls[1][0], "--grad-accum-steps") == "2"
        assert MODULE._find_option(calls[1][0], "--allow-world-size-transition") == "1"


def test_transition_rejects_ambiguous_time():
    with pytest.raises(ValueError, match="timezone"):
        MODULE.main(["--switch-at", "2026-09-13T09:30:00", "--", "--outdir", "unused"])


@pytest.mark.parametrize("jump_to_end", [False, True])
def test_final_stop_saves_and_never_restarts(tmp_path, monkeypatch, jump_to_end):
    outdir = tmp_path / "run"
    outdir.mkdir()
    (outdir / "recovery").mkdir()
    (outdir / "recovery/training_state_latest.pt").write_bytes(b"saved")
    clock = [0.0]
    calls = []
    class Process:
        def __init__(self, command, env):
            calls.append((command, env))
            (outdir / "run_config.json").write_text("{}")
            (outdir / "graceful_stop.request").unlink(missing_ok=True)
            clock[0] = 21.0 if jump_to_end or len(calls) == 2 else 11.0
        def poll(self):
            return 0 if (outdir / "graceful_stop.request").exists() else None
        def wait(self):
            Path(str(outdir) + ".auto_oom_state.json").write_text('{"status":"stopped"}')
            return 0
    monkeypatch.setattr(MODULE.subprocess, "Popen", Process)
    monkeypatch.setattr(MODULE.time, "time", lambda: clock[0])
    monkeypatch.setattr(MODULE.time, "sleep", lambda _: None)
    rc = MODULE.main(["--switch-at", "1970-01-01T00:00:10+00:00",
                      "--stop-at", "1970-01-01T00:00:20+00:00", "--",
                      "--outdir", str(outdir), "--batch-size", "1", "--epochs", "100"])
    assert rc == 0
    assert len(calls) == (1 if jump_to_end else 2)
    assert (outdir / "graceful_stop.request").read_text().strip() == "scheduled_final_stop"
    assert MODULE._find_option(calls[0][0], "--epochs") == str(sys.maxsize)
    if not jump_to_end:
        assert calls[1][1]["CUDA_VISIBLE_DEVICES"] == "2,3"


def test_expired_final_deadline_does_not_launch(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("must not launch after final deadline")
    monkeypatch.setattr(MODULE.subprocess, "Popen", forbidden)
    assert MODULE.main(["--switch-at", "2020-01-01T09:30:00+08:00",
                        "--stop-at", "2020-01-01T16:00:00+08:00", "--",
                        "--outdir", str(tmp_path), "--batch-size", "1"]) == 0
