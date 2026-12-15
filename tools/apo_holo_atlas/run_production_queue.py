"""Bounded CPU workers over durable microbatches; stage receipts enable resume."""
import argparse
import collections
import concurrent.futures
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from acquire_sources import publish_json, source_lock, stamp
from collection_policy import POLICY_ID


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--prefetch-workers', type=int, default=2)
    p.add_argument('--network-slots', type=int, default=4)
    p.add_argument('--stop-after-batches', type=int, default=0, help='Explicit engineering smoke only')
    args = p.parse_args()
    if not 1 <= args.workers <= 32 or not 1 <= args.prefetch_workers <= 4 or not 1 <= args.network_slots <= 8:
        raise ValueError('Use 1–32 CPU workers, 1–4 prefetch workers each and 1–8 shared network slots')
    run, root = args.run.resolve(), args.root.resolve()
    if root not in run.parents:
        raise ValueError('Production run must stay under the durable Atlas root')
    queue = json.loads((run / 'queue_inventory.json').read_text())
    if queue.get('parent_run'):
        parent = Path(queue['parent_run'])
        if not any(json.loads(p.read_text()).get('all_scheduled_batches_accounted') is True for p in parent.glob('completion_*.json')):
            raise RuntimeError('Previous bounded run is still in progress; do not start an overlapping controller')
    code = Path(__file__).resolve().parent
    config = dict(started_at=stamp(), pid=os.getpid(), command=sys.argv, cwd=os.getcwd(), code=str(code),
                  policy=POLICY_ID, workers=args.workers, prefetch_workers=args.prefetch_workers, network_slots=args.network_slots,
                  root=str(root), queue=str(run / 'queue_inventory.json'),
                  total_requests=queue['request_count'], total_batches=len(queue['batches']),
                  retry_policy='Completed receipts reused; unfinished extraction cases resume into new attempt folders; failed stages recorded and next batch continues')
    config_path = run / 'execution_config.json'
    if not config_path.exists():
        publish_json(config_path, config)
    (run / 'logs').mkdir(exist_ok=True)
    (run / 'receipts').mkdir(exist_ok=True)
    network_directory = root / 'work/atlas_network_slots'
    network_directory.mkdir(exist_ok=True)
    child_env = dict(os.environ, ATLAS_NETWORK_SLOT_DIR=str(network_directory), ATLAS_NETWORK_SLOTS=str(args.network_slots))
    state_lock = threading.Lock()
    snapshots = root / 'work/pilot_new_snapshot_plan_merged_20261012.json'
    state = {}
    for path in (run / 'receipts').glob('*.json'):
        state[path.stem] = json.loads(path.read_text())

    def status():
        finished = [r for r in state.values() if r['state'] in ('COMPLETE', 'STAGE_FAILED')]
        counts, sites, graphs, by_source, failures = (collections.Counter() for _ in range(5))
        for row in finished:
            counts.update(row.get('collection_counts', {}))
            sites.update(row.get('apo_site_counts', {}))
            graphs.update(row.get('graph_status_counts', {}))
            by_source[row['source']] += row['count']
            if row['state'] == 'STAGE_FAILED':
                failures[row['failed_stage']] += row['count']
                counts['候选待确认'] += row['count']
                sites['UNKNOWN'] += row['count']
        publish_json(run / 'status.json', dict(updated_at=stamp(), controller_pid=os.getpid(),
            total_requests=queue['request_count'], accounted_requests=sum(r['count'] for r in finished),
            completed_batches=sum(r['state']=='COMPLETE' for r in finished), failed_batches=sum(r['state']=='STAGE_FAILED' for r in finished),
            remaining_batches=len(queue['batches'])-len(finished), requests_by_source=dict(by_source),
            observed_coordinate_sets=sum(r.get('observed_coordinate_sets', 0) for r in finished),
            sdf_complete=sum(r.get('sdf_complete', 0) for r in finished), collection_counts=dict(counts),
            apo_site_counts=dict(sites), graph_status_counts=dict(graphs), stage_failure_requests=dict(failures),
            active=[r for r in state.values() if r['state']=='RUNNING']))

    def process(item):
        name = item['name']
        if name in state and state[name]['state'] in ('COMPLETE', 'STAGE_FAILED'):
            return
        batch = run / 'batches' / name
        batch.parent.mkdir(exist_ok=True)
        attempt = str(time.time_ns())
        row = dict(name=name, source=item['source'], count=item['count'], state='RUNNING', started_at=stamp(), stage='extract', logs=[])
        with state_lock:
            state[name] = row
            status()
        stages = [
            ('extract', batch / 'summary.json', [sys.executable, str(code / 'extract_pilot.py'), '--root', str(root), '--manifest', item['manifest'],
                '--output-dir', str(batch), '--resume', '--prefetch-workers', str(args.prefetch_workers), '--view-pool', str(root / 'structures/shared_views_collection_v2'),
                '--snapshot-plan', str(snapshots)]),
            ('audit', batch / 'coordinate_audit.json', [sys.executable, str(code / 'audit_pilot.py'), '--root', str(root), '--pilot', str(batch), '--output', str(batch / 'coordinate_audit.json')]),
            ('assess', batch / 'collection_assessment/assessment.json', [sys.executable, str(code / 'review_pilot_relations.py'), '--root', str(root), '--pilot', str(batch),
                '--baseline', str(batch), '--output', str(batch / ('collection_assessment' if not (batch / 'collection_assessment').exists() else 'collection_assessment_retry_' + attempt))]),
        ]
        for label, receipt, command in stages:
            if receipt.exists():
                continue
            log = run / 'logs' / f'{name}_{label}_{attempt}.log'
            row['stage'] = label
            row['logs'].append(str(log.relative_to(root)))
            with log.open('xb') as output:
                child = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, cwd=str(code), env=child_env)
                row['child_pid'] = child.pid
                row['child_command'] = command
                with state_lock:
                    status()
                rc = child.wait()
            if label == 'assess' and rc == 0:
                actual = Path(command[-1]) / 'assessment.json'
                row['assessment'] = str(actual.relative_to(root))
            if rc != 0:
                row.update(state='STAGE_FAILED', failed_stage=label, exit_code=rc, completed_at=stamp())
                break
        if row['state']=='RUNNING':
            assessment = Path(root / row['assessment']) if row.get('assessment') else batch / 'collection_assessment/assessment.json'
            result = json.loads(assessment.read_text())
            row.update(state='COMPLETE', completed_at=stamp(), assessment=str(assessment.relative_to(root)),
                       observed_coordinate_sets=result['observed_coordinate_sets'], sdf_complete=result['graph_status_counts'].get('complete',0),
                       collection_counts=result['collection_counts'], apo_site_counts=result['apo_site_counts'], graph_status_counts=result['graph_status_counts'])
        with state_lock:
            publish_json(run / 'receipts' / (name + '.json'), row)
            state[name] = row
            status()
        print(json.dumps(row, ensure_ascii=False), flush=True)

    def guarded_process(item):
        try:
            process(item)
        except Exception as exc:
            with state_lock:
                row = state.get(item['name'], dict(name=item['name'], source=item['source'], count=item['count']))
                row.update(state='STAGE_FAILED', failed_stage=row.get('stage', 'controller'),
                           error=type(exc).__name__ + ':' + str(exc), completed_at=stamp())
                publish_json(run / 'receipts' / (item['name'] + '.json'), row)
                state[item['name']] = row
                status()
            print('[BATCH_STAGE_ERROR] ' + json.dumps(row, ensure_ascii=False), flush=True)

    with source_lock(run / 'controller.lock'):
        publish_json(run / ('launch_' + str(os.getpid()) + '.json'), config)
        todo = [b for b in queue['batches'] if b['name'] not in state or state[b['name']]['state'] not in ('COMPLETE','STAGE_FAILED')]
        if args.stop_after_batches:
            todo = todo[:args.stop_after_batches]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(guarded_process, item) for item in todo]
            for future in concurrent.futures.as_completed(futures):
                future.result()
        with state_lock:
            status()
        publish_json(run / ('completion_' + str(os.getpid()) + '.json'), dict(completed_at=stamp(), smoke=bool(args.stop_after_batches),
                     all_scheduled_batches_accounted=all(b['name'] in state and state[b['name']]['state'] in ('COMPLETE','STAGE_FAILED') for b in queue['batches'])))


if __name__ == '__main__':
    main()
