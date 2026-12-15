"""Compare bounded cached production requests without changing formal outputs."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from acquire_sources import publish_json, stamp


def read(path):
    return json.loads(path.read_text())


def tree_rss(pid):
    total = 0
    pending = [pid]
    seen = set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        base = Path('/proc') / str(current)
        try:
            status = (base / 'status').read_text()
            total += int(status.split('VmRSS:')[1].split()[0]) * 1024 if 'VmRSS:' in status else 0
            for task in (base / 'task').iterdir():
                pending.extend(map(int, (task / 'children').read_text().split()))
        except (FileNotFoundError, ProcessLookupError):
            pass
    return total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, nargs='+', default=[2, 4, 8])
    args = p.parse_args()
    if any(not 1 <= worker <= 16 for worker in args.workers) or len(set(args.workers)) != len(args.workers):
        raise ValueError('Distinct worker counts from 1 to 16 required')
    if args.root.resolve() not in args.output.resolve().parents:
        raise ValueError('Engineering results must remain under the Atlas dataset root')
    args.output.mkdir(exist_ok=False)
    chosen = []
    names = ('plinder-00000', 'plinder-00025', 'plinder-00065', 'plinder-00140',
             'ahoj-00005', 'ahoj-00030', 'ahoj-00080', 'ahoj-00100')
    for name in names:
        batch = args.baseline / 'batches' / name
        old = read(batch / 'collection_assessment/assessment.json')['records']
        candidates = read(args.baseline / 'queue' / (name + '.json'))['candidates']
        index = next(i for i, row in enumerate(old) if row['observed_coordinate_set'] and row['graph_status'] in ('complete', 'partial'))
        chosen.append((candidates[index], old[index], args.root / old[index]['original_directory']))
    publish_json(args.output / 'selection.json', [dict(candidate_id=c['candidate_id'], baseline=str(folder)) for c, _, folder in chosen])
    metrics = []
    keys = ('candidate_id', 'coordinate_status', 'observed_coordinate_set', 'graph_status', 'relation_support',
            'site_occupancy_status', 'collection_status', 'definite_problems', 'chemical_review_signals', 'site_mapping_evidence')
    for workers in args.workers:
        run = args.output / ('workers_' + str(workers))
        (run / 'queue').mkdir(parents=True)
        batches = []
        for index, (candidate, _, _) in enumerate(chosen):
            name = 'cached-' + str(index)
            manifest = run / 'queue' / (name + '.json')
            publish_json(manifest, dict(candidates=[candidate]))
            batches.append(dict(name=name, source=candidate['source'], count=1, manifest=str(manifest)))
        publish_json(run / 'queue_inventory.json', dict(request_count=len(chosen), batches=batches, engineering_only=True))
        log = run / 'controller.log'
        command = [sys.executable, '-u', str(Path(__file__).with_name('run_production_queue.py')), '--root', str(args.root),
                   '--run', str(run), '--workers', str(workers), '--prefetch-workers', '1', '--network-slots', '4']
        started = time.monotonic()
        peak, load = 0, 0
        with log.open('xb') as output:
            child = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
            while child.poll() is None:
                peak = max(peak, tree_rss(child.pid))
                load = max(load, os.getloadavg()[0])
                time.sleep(0.5)
        elapsed = time.monotonic() - started
        if child.returncode:
            raise RuntimeError('Benchmark controller failed: ' + str(log))
        state = read(run / 'status.json')
        if state['failed_batches'] or state['accounted_requests'] != len(chosen):
            raise RuntimeError('Benchmark batch failure: ' + str(run))
        comparisons = []
        for index, (_, baseline, old_folder) in enumerate(chosen):
            batch = run / 'batches' / ('cached-' + str(index))
            new = read(batch / 'collection_assessment/assessment.json')['records'][0]
            new_folder = args.root / new['original_directory']
            files = ('apo_protein.cif', 'holo_protein.cif', 'ligand_observed.cif', 'environment.cif', 'residue_mapping.tsv')
            exact = {name: (old_folder/name).read_bytes() == (new_folder/name).read_bytes() for name in files}
            if (old_folder/'ligand_bound.sdf').exists() != (new_folder/'ligand_bound.sdf').exists():
                raise RuntimeError('SDF existence mismatch: ' + new['candidate_id'])
            if (old_folder/'ligand_bound.sdf').exists():
                exact['ligand_bound.sdf'] = (old_folder/'ligand_bound.sdf').read_bytes() == (new_folder/'ligand_bound.sdf').read_bytes()
            decision = all(new.get(k) == baseline.get(k) for k in keys)
            comparisons.append(dict(candidate_id=new['candidate_id'], exact_files=exact, decision_equal=decision))
            if not all(exact.values()) or not decision:
                raise RuntimeError('Equivalence mismatch: ' + json.dumps(comparisons[-1]))
        downloads = sum(f.read_text(errors='replace').count('[DOWNLOAD]') for f in (run/'logs').glob('*extract*.log'))
        if downloads:
            raise RuntimeError('Expected entirely cached inputs; downloads found')
        row = dict(workers=workers, elapsed_seconds=elapsed, requests=len(chosen), requests_per_minute=60*len(chosen)/elapsed,
                   sampled_peak_tree_rss_bytes=peak, max_host_load1=load, completed_at=stamp(), state=state,
                   equivalence=comparisons, new_downloads=downloads)
        metrics.append(row)
        publish_json(args.output / 'benchmark.json', dict(engineering_only=True, results=metrics,
                     scope='Eight cached relations across two sources including large multicopy assemblies; not full-source throughput'))
        print(json.dumps({k:row[k] for k in ('workers','elapsed_seconds','requests_per_minute','sampled_peak_tree_rss_bytes','max_host_load1','new_downloads')}), flush=True)


if __name__ == '__main__':
    main()
