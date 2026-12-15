#!/usr/bin/env python3
"""Run Static/center training with exact-resume sample-level OOM quarantine."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time
from typing import Sequence


OOM_MARKERS = ('CUDA out of memory', 'torch.OutOfMemoryError',
               'OutOfMemoryError: CUDA', '[CENTER_OOM]')


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def find_option(command: Sequence[str], name: str) -> str | None:
    for index, value in enumerate(command):
        if value == name and index + 1 < len(command):
            return command[index + 1]
        if value.startswith(name + '='):
            return value.split('=', 1)[1]
    return None


def replace_option(command: Sequence[str], name: str, value: object) -> list[str]:
    result, index = [], 0
    while index < len(command):
        if command[index] == name:
            index += 2
        elif command[index].startswith(name + '='):
            index += 1
        else:
            result.append(command[index])
            index += 1
    result.extend((name, str(value)))
    return result


def ensure_flag(command: Sequence[str], name: str) -> list[str]:
    return list(command) if name in command else [*command, name]


def read_uids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {line.split('#', 1)[0].strip() for line in path.read_text(encoding='utf-8').splitlines()
            if line.split('#', 1)[0].strip()}


def append_uids(path: Path, values: Sequence[str]) -> list[str]:
    existing = read_uids(path)
    added = sorted(set(values) - existing)
    if added:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a', encoding='utf-8') as stream:
            if not existing:
                stream.write('# Static Trunk training CUDA OOM quarantine sample UIDs\n')
            stream.writelines(value + '\n' for value in added)
    return added


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    temporary.replace(path)


def merge_sample_status(output_dir: Path, quarantine: Path) -> None:
    """Merge rank-local ledgers and expose explicit untrained sample lists."""
    status_dir = output_dir / 'sample_status'
    paths = sorted(status_dir.glob('rank_*.jsonl')) if status_dir.is_dir() else []
    events: list[dict] = []
    for path in paths:
        for line in path.read_text(encoding='utf-8').splitlines():
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict) and value.get('sample_uid'):
                events.append(value)
    events.sort(key=lambda value: (str(value.get('sample_uid')), int(value.get('epoch', 0)),
                                   int(value.get('slot', 0)), int(value.get('update', 0)),
                                   str(value.get('status', ''))))
    if events:
        target = output_dir / 'sample_status.jsonl'
        temporary = target.with_name(target.name + '.pending')
        temporary.write_text(''.join(json.dumps(value, sort_keys=True, ensure_ascii=False) + '\n'
                                      for value in events), encoding='utf-8')
        temporary.replace(target)

    by_uid: dict[str, list[dict]] = {}
    for event in events:
        by_uid.setdefault(str(event['sample_uid']), []).append(event)
    untrained: list[dict] = []
    ineligible: list[dict] = []
    for uid, values in by_uid.items():
        statuses = {str(value.get('status')) for value in values}
        if 'static_ineligible' in statuses or 'quarantined_static_ineligible' in statuses:
            latest = next(value for value in reversed(values)
                          if value.get('status') in ('static_ineligible', 'quarantined_static_ineligible'))
            ineligible.append({**latest, 'sample_uid': uid})
        if not statuses.intersection({'trained'}):
            untrained.append({**values[-1], 'sample_uid': uid,
                              'observed_statuses': sorted(statuses)})
    for uid in sorted(read_uids(quarantine)):
        if uid not in by_uid:
            untrained.append({'sample_uid': uid, 'status': 'oom_quarantine'})
    for name, values in (('untrained_samples.jsonl', untrained),
                         ('static_ineligible_samples.jsonl', ineligible),
                         ('oom_skipped_samples.jsonl',
                          [{'sample_uid': uid, 'status': 'oom_quarantine'}
                           for uid in sorted(read_uids(quarantine))])):
        target = output_dir / name
        temporary = target.with_name(target.name + '.pending')
        temporary.write_text(''.join(json.dumps(value, sort_keys=True, ensure_ascii=False) + '\n'
                                      for value in sorted(values, key=lambda value: value['sample_uid'])),
                             encoding='utf-8')
        temporary.replace(target)


def extract_oom_uids(line: str) -> list[str]:
    if '[CENTER_OOM]' not in line:
        return []
    match = re.search(r'sample_uids=(\[[^\]]*\])', line)
    if match is None:
        return []
    try:
        result = json.loads(match.group(1))
    except json.JSONDecodeError:
        return []
    return [str(value) for value in result] if isinstance(result, list) else []


def parse(argv: Sequence[str]) -> tuple[argparse.Namespace, list[str]]:
    if '--' not in argv:
        raise SystemExit('Usage: run_static_center_auto_oom.py --output-dir DIR --checkpoint-dir DIR -- <torchrun command>')
    split = list(argv).index('--')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--checkpoint-dir', type=Path, required=True)
    parser.add_argument('--sleep-after-oom-sec', type=float, default=10.)
    args = parser.parse_args(list(argv[:split]))
    command = list(argv[split + 1:])
    if not command:
        raise ValueError('CENTER_AUTO_CHILD_COMMAND_MISSING')
    return args, command


def stream_attempt(command: Sequence[str], combined_log: Path, attempt_log: Path,
                   output_dir: Path) -> tuple[int, bool, list[str]]:
    process = subprocess.Popen(list(command), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                               errors='replace', bufsize=1, start_new_session=(os.name == 'posix'),
                               env={**os.environ, 'PYTHONUNBUFFERED': '1',
                                    'TORCH_NCCL_ASYNC_ERROR_HANDLING': '1'})
    oom_seen, uids, signals = False, set(), 0

    def handle(signum, _frame):
        nonlocal signals
        signals += 1
        if signals == 1 and output_dir.is_dir():
            (output_dir/'graceful_stop.request').write_text(
                json.dumps({'time': now(), 'signal': signum, 'wrapper_pid': os.getpid()})+'\n',
                encoding='utf-8')
            print('[CENTER_AUTO][STOP_REQUESTED] waiting for checkpoint at update boundary', flush=True)
            return
        try:
            os.killpg(process.pid, signum) if os.name == 'posix' else process.send_signal(signum)
        except ProcessLookupError:
            pass

    previous = signal.signal(signal.SIGINT, handle), signal.signal(signal.SIGTERM, handle)
    try:
        with combined_log.open('a', encoding='utf-8', buffering=1) as combined, \
             attempt_log.open('a', encoding='utf-8', buffering=1) as attempt:
            assert process.stdout is not None
            for line in process.stdout:
                sys.stdout.write(line); sys.stdout.flush()
                combined.write(line); attempt.write(line)
                oom_seen = oom_seen or any(marker in line for marker in OOM_MARKERS)
                uids.update(extract_oom_uids(line))
        return int(process.wait()), oom_seen, sorted(uids)
    finally:
        signal.signal(signal.SIGINT, previous[0]); signal.signal(signal.SIGTERM, previous[1])


def main(argv: Sequence[str] | None = None) -> int:
    args, base_command = parse(sys.argv[1:] if argv is None else argv)
    output_dir, checkpoint_dir = args.output_dir.resolve(), args.checkpoint_dir.resolve()
    if Path(find_option(base_command, '--output-dir') or '').resolve() != output_dir:
        raise ValueError('CENTER_AUTO_OUTPUT_DIR_MISMATCH')
    if Path(find_option(base_command, '--checkpoint-dir') or '').resolve() != checkpoint_dir:
        raise ValueError('CENTER_AUTO_CHECKPOINT_DIR_MISMATCH')
    training_state = checkpoint_dir/'training_state_latest.pt'
    quarantine = output_dir.with_name(output_dir.name + '.auto_oom_blacklist.txt')
    combined_log = output_dir.with_name(output_dir.name + '.auto_oom.log')
    state_path = output_dir.with_name(output_dir.name + '.auto_resume_state.json')
    events_path = output_dir.with_name(output_dir.name + '.auto_resume_events.jsonl')
    attempts_dir = output_dir.with_name(output_dir.name + '.auto_oom_attempts')
    attempts_dir.mkdir(parents=True, exist_ok=True)
    resume = training_state.is_file()
    if output_dir.exists() and not resume:
        raise FileExistsError(f'CENTER_AUTO_OUTPUT_EXISTS_WITHOUT_RECOVERY:{output_dir}')
    stop_file = output_dir/'graceful_stop.request'
    if resume and stop_file.is_file():
        stop_file.replace(checkpoint_dir/f'consumed_stop_{time.time_ns()}.request')

    attempt = 0
    while True:
        attempt += 1
        command = replace_option(base_command, '--sample-exclude-ids-file', quarantine)
        if resume:
            command = ensure_flag(command, '--resume')
        attempt_log = attempts_dir/f'attempt_{attempt:03d}.log'
        event = {'time': now(), 'status': 'running', 'attempt': attempt,
                 'resume': resume, 'training_state': str(training_state) if resume else None,
                 'quarantined': sorted(read_uids(quarantine)), 'command': command}
        atomic_json(state_path, event)
        header = (f"\n[CENTER_AUTO][ATTEMPT_START] attempt={attempt} resume={int(resume)} time={event['time']}\n"
                  f"[CENTER_AUTO][COMMAND] {' '.join(shlex.quote(value) for value in command)}\n")
        print(header, end='', flush=True)
        with combined_log.open('a', encoding='utf-8') as stream: stream.write(header)
        code, oom, uids = stream_attempt(command, combined_log, attempt_log, output_dir)
        status = {'time': now(), 'attempt': attempt, 'return_code': code,
                  'oom': oom, 'sample_uids': uids, 'attempt_log': str(attempt_log)}
        with events_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(status, sort_keys=True)+'\n')
        merge_sample_status(output_dir, quarantine)
        if stop_file.exists() or code == 0:
            atomic_json(state_path, {**event, **status, 'status': 'stopped' if stop_file.exists() else 'finished'})
            return code
        existing = read_uids(quarantine)
        if not oom or not uids or existing.intersection(uids) or not training_state.is_file():
            atomic_json(state_path, {**event, **status, 'status': 'failed_unrecoverable'})
            return code if code else 34
        added = append_uids(quarantine, uids)
        print(f'[CENTER_AUTO][OOM_QUARANTINED] added={added} resume={training_state}', flush=True)
        resume = True
        time.sleep(max(0., args.sleep_after_oom_sec))


if __name__ == '__main__':
    raise SystemExit(main())
