"""Sequential production handoff: completion, receipt accounting, exit and lock gate."""
import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from acquire_sources import publish_json, source_lock, stamp


def parent_ready(parent):
    queue = json.loads((parent / 'queue_inventory.json').read_text())
    state = json.loads((parent / 'status.json').read_text())
    if state['accounted_requests'] != queue['request_count'] or state['remaining_batches'] != 0:
        return False, dict(reason='PARENT_IN_PROGRESS', accounted=state['accounted_requests'], total=queue['request_count'])
    if not any(json.loads(p.read_text()).get('all_scheduled_batches_accounted') is True for p in parent.glob('completion_*.json')):
        return False, dict(reason='COMPLETION_RECEIPT_PENDING')
    failed = []
    for batch in queue['batches']:
        path = parent / 'receipts' / (batch['name'] + '.json')
        if not path.exists():
            return False, dict(reason='BATCH_RECEIPT_MISSING', batch=batch['name'])
        row = json.loads(path.read_text())
        if row['count'] != batch['count'] or row['state'] not in ('COMPLETE', 'STAGE_FAILED'):
            return False, dict(reason='BATCH_ACCOUNTING_MISMATCH', batch=batch['name'])
        if row['state'] == 'STAGE_FAILED':
            failed.append(dict(batch=batch['name'], count=batch['count'], stage=row['failed_stage']))
    command_path = Path('/proc') / str(state['controller_pid']) / 'cmdline'
    if command_path.exists():
        command = command_path.read_bytes().decode(errors='replace').split('\0')
        if str(parent) in command and any('run_production_queue.py' in part for part in command):
            return False, dict(reason='PARENT_CONTROLLER_NOT_EXITED', pid=state['controller_pid'])
    with (parent / 'controller.lock').open('rb') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(lock, fcntl.LOCK_UN)
        except BlockingIOError:
            return False, dict(reason='PARENT_LOCK_HELD')
    return True, dict(reason='PARENT_ACCOUNTED_EXITED_UNLOCKED', total_requests=queue['request_count'],
                      completed_batches=state['completed_batches'], failed_batches=failed, controller_pid=state['controller_pid'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--parent-run', type=Path, required=True)
    p.add_argument('--next-run', type=Path, required=True)
    p.add_argument('--max-runs', type=int, default=0, help='Zero continues bounded batches until source snapshot exhausted')
    p.add_argument('--reserve-gib', type=int, default=50)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--prefetch-workers', type=int, default=2)
    p.add_argument('--network-slots', type=int, default=4)
    p.add_argument('--control-dir', type=Path, help='Reuse an existing durable continuation control directory after verified pause')
    args = p.parse_args()
    if not 1 <= args.workers <= 32 or not 1 <= args.prefetch_workers <= 4 or not 1 <= args.network_slots <= 8:
        raise ValueError('Use 1–32 CPU workers, 1–4 prefetch workers each and 1–8 shared network slots')
    root, parent, next_run = args.root.resolve(), args.parent_run.resolve(), args.next_run.resolve()
    if root not in parent.parents or root not in next_run.parents:
        raise ValueError('Production chain stays inside the named durable Atlas root')
    code = Path(__file__).resolve().parent
    control = args.control_dir.resolve() if args.control_dir else parent / 'continuation_control'
    if root not in control.parents:
        raise ValueError('Continuation control must remain under the named Atlas root')
    control.mkdir(exist_ok=True)
    stop = control / 'stop_after_current_batch.requested'
    config = dict(started_at=stamp(), pid=os.getpid(), command=sys.argv, cwd=os.getcwd(), recipe=str(code),
                  parent_run=str(parent), first_next_run=str(next_run), max_runs=args.max_runs,
                  workers=args.workers, prefetch_workers=args.prefetch_workers, network_slots=args.network_slots,
                  control_dir=str(control),
                  stop_file=str(stop), completion_gate='All frozen batch receipts accounted, controller exited, OS lock released')
    count = 0
    with source_lock(control / 'continuation.lock'):
        publish_json(control / ('launch_' + str(os.getpid()) + '.json'), config)
        while not args.max_runs or count < args.max_runs:
            while True:
                if stop.exists():
                    publish_json(control / 'status.json', dict(state='STOP_AFTER_CURRENT_BATCH', updated_at=stamp(), pid=os.getpid()))
                    return
                ready, proof = parent_ready(parent)
                publish_json(control / 'status.json', dict(state='WAITING_PARENT' if not ready else 'PARENT_READY', updated_at=stamp(),
                             pid=os.getpid(), parent_run=str(parent), next_run=str(next_run), parent_gate=proof, completed_followup_runs=count))
                if ready:
                    break
                time.sleep(30)
            if shutil.disk_usage(root).free < args.reserve_gib * (1 << 30):
                publish_json(control / 'status.json', dict(state='BLOCKED_DISK_RESERVE', updated_at=stamp(), pid=os.getpid(), reserve_gib=args.reserve_gib))
                return
            if not (next_run / 'queue_inventory.json').exists():
                subprocess.run([sys.executable, str(code / 'prepare_production_queue.py'), '--root', str(root), '--output', str(next_run),
                                '--after-run', str(parent), '--per-source', '2000', '--microbatch-size', '10'], check=True)
            queue = json.loads((next_run / 'queue_inventory.json').read_text())
            if queue.get('parent_run') != str(parent):
                raise ValueError('Next frozen queue parent mismatch')
            if not queue['request_count']:
                publish_json(control / 'status.json', dict(state='SOURCE_SNAPSHOT_EXHAUSTED', updated_at=stamp(), pid=os.getpid()))
                return
            (next_run / 'logs').mkdir(exist_ok=True)
            log_path = next_run / 'logs' / ('chain_controller_' + str(time.time_ns()) + '.log')
            command = [sys.executable, '-u', str(code / 'run_production_queue.py'), '--root', str(root), '--run', str(next_run),
                       '--workers', str(args.workers), '--prefetch-workers', str(args.prefetch_workers), '--network-slots', str(args.network_slots)]
            with log_path.open('xb') as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=str(code))
                launch = dict(state='NEXT_CONTROLLER_LAUNCHED', launched_at=stamp(), continuation_pid=os.getpid(),
                              controller_pid=child.pid, command=command, cwd=str(code), log=str(log_path),
                              parent_run=str(parent), run=str(next_run), parent_gate=proof)
                publish_json(next_run / 'handoff_launch.json', launch)
                publish_json(control / 'status.json', launch)
                rc = child.wait()
            if rc:
                publish_json(control / 'status.json', dict(state='CONTROLLER_EXIT_ERROR', updated_at=stamp(), pid=os.getpid(), controller_exit_code=rc, run=str(next_run)))
                return
            count += 1
            parent = next_run
            next_run = root / 'production' / ('batch4000_' + time.strftime('%Y%m%d_%H%M%S'))


if __name__ == '__main__':
    main()
