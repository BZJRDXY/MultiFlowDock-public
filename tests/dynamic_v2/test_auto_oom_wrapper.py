from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import json


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_dynamic_v2_auto_oom.py"
SPEC = importlib.util.spec_from_file_location("run_dynamic_v2_auto_oom", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
WRAPPER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(WRAPPER)


def test_edge_tile_route_advances_only_after_attested_failure(tmp_path, monkeypatch):
    outdir = tmp_path / "run"
    seed = tmp_path / "seed.txt"
    seed.write_text("historical\n", encoding="utf-8")
    tile = outdir / "activation_edge_tile_sample_uids.txt"
    quarantine = outdir / "oom_quarantine_sample_uids.txt"
    seen = []

    def attempt(command, *_):
        seen.append(command)
        assert WRAPPER._find_option(command, "--activation-edge-tile-ids-file") == str(tile)
        assert "historical" in WRAPPER._read_uid_list(tile)
        if len(seen) == 1:
            assert WRAPPER._read_uid_list(quarantine) == set()
            recovery = outdir / "recovery/training_state_latest.pt"
            recovery.parent.mkdir()
            recovery.write_bytes(b"state")
            return 1, True, [("new", "standard")]
        assert WRAPPER._find_option(command, "--resume-state") == str(outdir / "recovery/training_state_latest.pt")
        assert WRAPPER._read_uid_list(tile) == {"historical", "new"}
        if len(seen) == 2:
            assert WRAPPER._read_uid_list(quarantine) == set()
            return 1, True, [("new", "tile_offload")]
        assert WRAPPER._read_uid_list(quarantine) == {"new"}
        return 0, False, []

    monkeypatch.setattr(WRAPPER, "_stream_attempt", attempt)
    assert WRAPPER.main(["--outdir", str(outdir), "--sidecars-inside-run", "1",
                         "--sample-edge-tiling", "--initial-edge-tile-uids", str(seed),
                         "--sleep-after-oom-sec", "0", "--", "python", "train.py",
                         "--outdir", str(outdir)]) == 0
    assert len(seen) == 3


def test_edge_tile_list_membership_is_not_execution_proof(tmp_path, monkeypatch):
    outdir = tmp_path / "run"
    seed = tmp_path / "seed.txt"
    seed.write_text("historical\n", encoding="utf-8")

    def attempt(*_):
        recovery = outdir / "recovery/training_state_latest.pt"
        recovery.parent.mkdir()
        recovery.write_bytes(b"state")
        return 1, True, [("historical", "standard")]

    monkeypatch.setattr(WRAPPER, "_stream_attempt", attempt)
    assert WRAPPER.main(["--outdir", str(outdir), "--sidecars-inside-run", "1",
                         "--sample-edge-tiling", "--initial-edge-tile-uids", str(seed),
                         "--", "python", "train.py", "--outdir", str(outdir)]) == 34
    assert not (outdir / "oom_quarantine_sample_uids.txt").exists()


def test_sample_memory_reports_exclude_unattributed_errors():
    assert WRAPPER._extract_sample_memory_report("CUDA out of memory in collective") is None
    assert WRAPPER._extract_sample_memory_report(
        '[DYNAMIC_V2_OOM] sample_memory_route=unverified sample_uids=["sample"]'
    ) == ("", "unverified")
    assert WRAPPER._extract_sample_memory_report(
        '[rank1]: [DYNAMIC_V2_OOM] sample_memory_route=tile_offload sample_uids=["sample"]'
    ) == ("sample", "tile_offload")


def test_unlocalized_oom_stops_without_global_offload(tmp_path, monkeypatch):
    outdir = tmp_path / "run"
    def fail(*args):
        assert WRAPPER._find_option(args[0], "--activation-cpu-offload") == "0"
        (outdir / "recovery").mkdir(parents=True)
        (outdir / "recovery/training_state_latest.pt").write_bytes(b"state")
        return 1, True, []
    monkeypatch.setattr(WRAPPER, "_stream_attempt", fail)
    rc = WRAPPER.main(["--outdir", str(outdir), "--", "python", "train.py",
                       "--outdir", str(outdir), "--activation-cpu-offload", "1"])
    assert rc == 34
    assert json.loads(Path(str(outdir) + ".auto_oom_state.json").read_text())["status"] == "failed_unlocalized_or_quarantined_oom"


def test_more_than_five_isolations_continue(tmp_path, monkeypatch):
    outdir = tmp_path / "run"
    count = 0
    def attempt(command, *args):
        nonlocal count
        count += 1
        (outdir / "recovery").mkdir(parents=True, exist_ok=True)
        (outdir / "recovery/training_state_latest.pt").write_bytes(b"state")
        assert WRAPPER._find_option(command, "--activation-cpu-offload") == "0"
        if count <= 12:
            return 1, True, [f"sample{(count - 1) // 2}"]
        return 0, False, []
    monkeypatch.setattr(WRAPPER, "_stream_attempt", attempt)
    assert WRAPPER.main(["--outdir", str(outdir), "--max-restarts", "1",
                         "--sleep-after-oom-sec", "0", "--", "python", "train.py",
                         "--outdir", str(outdir)]) == 0
    assert len(WRAPPER._read_uid_list(Path(str(outdir) + ".oom_quarantine_sample_uids.txt"))) == 6
    assert count == 13


def test_resume_consumes_old_stop_and_reports_new_stop(tmp_path, monkeypatch):
    outdir = tmp_path / "run"
    (outdir / "recovery").mkdir(parents=True)
    (outdir / "recovery/training_state_latest.pt").write_bytes(b"state")
    stop = outdir / "graceful_stop.request"
    stop.write_text("old")
    def stopped(*args):
        assert not stop.exists()
        assert len(list((outdir / "recovery").glob("consumed_stop_*.request"))) == 1
        stop.write_text("new")
        return 0, False, []
    monkeypatch.setattr(WRAPPER, "_stream_attempt", stopped)
    assert WRAPPER.main(["--outdir", str(outdir), "--", "python", "train.py", "--outdir", str(outdir)]) == 0
    assert json.loads(Path(str(outdir) + ".auto_oom_state.json").read_text())["status"] == "stopped"


def test_replace_scalar_option_is_idempotent() -> None:
    command = ["torchrun", "train.py", "--activation-cpu-offload", "0", "--x=1"]
    updated = WRAPPER._replace_option(command, "--activation-cpu-offload", 1)
    assert updated.count("--activation-cpu-offload") == 1
    assert WRAPPER._find_option(updated, "--activation-cpu-offload") == "1"
    assert "--x=1" in updated


def test_wrapper_parser_preserves_child_command() -> None:
    args, child = WRAPPER._parse(
        [
            "--outdir", "/run/x",
            "--recovery-save-every-steps", "50",
            "--",
            "torchrun", "train.py", "--outdir", "/run/x",
        ]
    )
    assert args.outdir == "/run/x"
    assert args.recovery_save_every_steps == 50
    assert child == ["torchrun", "train.py", "--outdir", "/run/x"]


def test_inside_run_sidecars_resume_and_preserve_uid_lists(tmp_path, monkeypatch) -> None:
    outdir = tmp_path / "run"
    (outdir / "recovery").mkdir(parents=True)
    (outdir / "recovery/training_state_latest.pt").write_bytes(b"state")
    (outdir / "launcher.log").write_text("launcher\n", encoding="utf-8")
    (outdir / "oom_quarantine_sample_uids.txt").write_text("sample-1\n", encoding="utf-8")
    (outdir / "activation_cpu_offload_sample_uids.txt").write_text("sample-2\n", encoding="utf-8")

    def succeed(command, *args):
        assert WRAPPER._find_option(command, "--oom-quarantine-ids-file") == str(outdir / "oom_quarantine_sample_uids.txt")
        assert WRAPPER._find_option(command, "--activation-cpu-offload-ids-file") == str(outdir / "activation_cpu_offload_sample_uids.txt")
        return 0, False, []

    monkeypatch.setattr(WRAPPER, "_stream_attempt", succeed)
    assert WRAPPER.main(["--outdir", str(outdir), "--sidecars-inside-run", "1",
                         "--", "python", "train.py", "--outdir", str(outdir)]) == 0
    assert json.loads((outdir / "auto_oom_state.json").read_text())["status"] == "finished"
    assert (outdir / "auto_oom.log").is_file()
    assert len(list((outdir / "auto_oom_attempts").glob("*.log"))) == 1
    assert not Path(str(outdir) + ".auto_oom_state.json").exists()


def test_inside_run_accepts_launcher_only_for_fresh_run(tmp_path, monkeypatch) -> None:
    outdir = tmp_path / "run"
    outdir.mkdir()
    (outdir / "launcher.log").write_text("launcher\n", encoding="utf-8")
    monkeypatch.setattr(WRAPPER, "_stream_attempt", lambda *args: (0, False, []))
    assert WRAPPER.main(["--outdir", str(outdir), "--sidecars-inside-run", "1",
                         "--", "python", "train.py", "--outdir", str(outdir)]) == 0


def test_inside_run_oom_lists_and_events_stay_inside(tmp_path, monkeypatch) -> None:
    outdir = tmp_path / "run"
    (outdir / "recovery").mkdir(parents=True)
    (outdir / "recovery/training_state_latest.pt").write_bytes(b"state")
    attempts = 0

    def attempt(*args):
        nonlocal attempts
        attempts += 1
        return (1, True, ["large-1"]) if attempts <= 2 else (0, False, [])

    monkeypatch.setattr(WRAPPER, "_stream_attempt", attempt)
    monkeypatch.setattr(WRAPPER.time, "sleep", lambda _: None)
    assert WRAPPER.main(["--outdir", str(outdir), "--sidecars-inside-run", "1",
                         "--", "python", "train.py", "--outdir", str(outdir)]) == 0
    assert WRAPPER._read_uid_list(outdir / "oom_quarantine_sample_uids.txt") == {"large-1"}
    assert WRAPPER._read_uid_list(outdir / "activation_cpu_offload_sample_uids.txt") == {"large-1"}
    assert (outdir / "oom_quarantine_events.jsonl").is_file()
    assert len(list((outdir / "auto_oom_attempts").glob("*.log"))) == 3


def test_wrapper_restarts_only_after_oom_and_enables_offload(tmp_path: Path) -> None:
    outdir = tmp_path / "run"
    child = tmp_path / "child.py"
    child.write_text(
        """
import argparse
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--outdir', required=True)
p.add_argument('--resume-state')
p.add_argument('--activation-cpu-offload', default='0')
p.add_argument('--activation-cpu-offload-ids-file')
p.add_argument('--recovery-save-every-steps')
p.add_argument('--oom-quarantine-ids-file')
a = p.parse_args()
root = Path(a.outdir)
if a.resume_state is None:
    (root / 'recovery').mkdir(parents=True)
    (root / 'run_config.json').write_text('{}', encoding='utf-8')
    (root / 'recovery' / 'training_state_latest.pt').write_bytes(b'recovery')
    print('[DYNAMIC_V2_OOM] torch.OutOfMemoryError: CUDA out of memory sample_uids=["large-1"]', flush=True)
    raise SystemExit(1)
assert a.activation_cpu_offload == '0'
assert Path(a.resume_state).is_file()
assert Path(a.activation_cpu_offload_ids_file).read_text(encoding='utf-8').splitlines()[-1] == 'large-1'
print('[DUMMY_RESUME_PASS]', flush=True)
""".strip()
        + "\n",
        encoding="utf-8",
    )
    result = WRAPPER.main(
        [
            "--outdir", str(outdir),
            "--max-restarts", "1",
            "--sleep-after-oom-sec", "0",
            "--recovery-save-every-steps", "10",
            "--",
            sys.executable,
            str(child),
            "--outdir", str(outdir),
            "--activation-cpu-offload", "0",
        ]
    )
    assert result == 0
    attempts = sorted(Path(str(outdir) + ".auto_oom_attempts").glob("*.log"))
    assert len(attempts) == 2
    assert "[DUMMY_RESUME_PASS]" in attempts[1].read_text(encoding="utf-8")


def test_repeated_selective_oom_quarantines_without_global_offload(tmp_path: Path) -> None:
    outdir = tmp_path / "run"
    child = tmp_path / "child.py"
    child.write_text(
        """
import argparse
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--outdir', required=True)
p.add_argument('--resume-state')
p.add_argument('--activation-cpu-offload', default='0')
p.add_argument('--activation-cpu-offload-ids-file')
p.add_argument('--recovery-save-every-steps')
p.add_argument('--oom-quarantine-ids-file')
a = p.parse_args()
root = Path(a.outdir)
counter = Path(str(root) + '.counter')
n = int(counter.read_text()) + 1 if counter.exists() else 1
counter.write_text(str(n))
if n == 1:
    (root / 'recovery').mkdir(parents=True)
    (root / 'run_config.json').write_text('{}')
    (root / 'recovery' / 'training_state_latest.pt').write_bytes(b'recovery')
if n < 3:
    print('[DYNAMIC_V2_OOM] CUDA out of memory sample_uids=["large-1"]', flush=True)
    raise SystemExit(1)
assert a.activation_cpu_offload == '0'
assert 'large-1' in Path(a.oom_quarantine_ids_file).read_text()
print('[DUMMY_QUARANTINE_PASS]', flush=True)
""".strip()
        + "\n",
        encoding="utf-8",
    )
    result = WRAPPER.main(
        [
            "--outdir", str(outdir),
            "--max-restarts", "2",
            "--sleep-after-oom-sec", "0",
            "--",
            sys.executable, str(child), "--outdir", str(outdir),
        ]
    )
    assert result == 0
    attempts = sorted(Path(str(outdir) + ".auto_oom_attempts").glob("*.log"))
    assert len(attempts) == 3
    assert "[DUMMY_QUARANTINE_PASS]" in attempts[2].read_text(encoding="utf-8")
