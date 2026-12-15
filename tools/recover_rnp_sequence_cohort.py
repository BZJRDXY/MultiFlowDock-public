#!/usr/bin/env python3
"""RCSB recovery of the original RNP no-candidate cohort, incrementally audited.

First prioritize entries without nonpolymer entities, then broad sequence
discovery for unresolved targets. The priority is not an admission gate.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.prepare_runs_n_poses import write_json
from tools.prepare_runs_n_poses_pilot_pairs import read_rows
from tools.recover_runs_n_poses_followup import manifest_cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--baseline-registry', action='append', type=Path, required=True)
    p.add_argument('--esm-model', type=Path, required=True)
    p.add_argument('--physical-gpus', required=True)
    p.add_argument('--batch-targets', type=int, default=12)
    p.add_argument('--entry-budget', type=int, default=100)
    a = p.parse_args()
    gpus = a.physical_gpus.split(',')
    if len(set(gpus)) != len(gpus) or any(not g.isdecimal() for g in gpus) or a.batch_targets < 1:
        p.error('unique explicit GPUs and positive batch required')
    targets = {r['case_id'] for r in read_rows(a.task/'preparation_v2/targets.jsonl')}
    accepted, known_uids = set(), set()
    for path in a.baseline_registry:
        for row in json.loads(path.read_text())['roots']:
            cases, uids = manifest_cases(Path(row['pt_root']), targets)
            if len(cases) != row['sample_n'] or cases & accepted or uids & known_uids:
                raise ValueError('BASELINE_REGISTRY_DISAGREES')
            accepted.update(cases); known_uids.update(uids)
    if len(accepted) != 760:
        raise ValueError('BASELINE_CHANGED_REVIEW_REQUIRED:' + str(len(accepted)))
    cohort = sorted({r['case_id'] for r in read_rows(a.task/'full_20261004_223655/all_targets_disposition.jsonl')
        if r['status'] in {'QUERY_COMPLETE_CANDIDATES_NOT_ADMITTED', 'NO_UNIPROT_CANDIDATES_IN_THIS_SIFTS_SOURCE'}} - accepted)
    native = {r['case_id'] for r in read_rows(a.task/'full_20261004_223655/native_queries.jsonl')}
    if set(cohort) - native:
        raise ValueError('COHORT_NATIVE_QUERY_MISSING')
    groups = [cohort[i:i+a.batch_targets] for i in range(0, len(cohort), a.batch_targets)]
    a.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(a.output_dir/'run_config.json', dict(args=vars(a), baseline_pt=760,
        selected_targets=len(cohort), selected_cases=cohort, training=False,
        automatic_training_injection=False, model_loss_schema_changed=False, rmsd_ceiling=None,
        sequence_identity_discovery=.90, priority_filter_not_admission_rule=True,
        source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in (
            'tools/recover_rnp_sequence_cohort.py','tools/search_rnp_apo_sequence.py',
            'tools/admit_rnp_sequence_candidates.py','tools/prepare_runs_n_poses_multichain.py')}))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    events, stop = queue.Queue(), threading.Event()
    reports, roots, errors = [], [], []
    new_cases, new_uids = set(), set()
    def snapshot(status):
        write_json(a.output_dir/'verified_pt_roots.json', dict(roots=roots, baseline_registries=a.baseline_registry,
            baseline_pt=760, added_verified_pt=sum(r['sample_n'] for r in roots)))
        write_json(a.output_dir/'status.json', dict(status=status, baseline_pt=760, selected_targets=len(cohort),
            completed_batches=len(reports), total_batches=len(groups), added_verified_pt=sum(r['sample_n'] for r in roots),
            batches=reports, errors=errors, training=False, physical_gpus=gpus))
    def command(cmd, path):
        with path.open('w') as log:
            subprocess.run([sys.executable, '-u']+cmd, cwd=ROOT, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    def worker(gpu, assigned):
        for index, group in assigned:
            if stop.is_set():
                return
            batch = a.output_dir/'batches'/f'{index:04d}'
            batch.mkdir(parents=True, exist_ok=False)
            info = dict(batch=str(batch), case_ids=group, physical_gpu=gpu)
            registry = []
            try:
                unresolved = group
                for stage, priority in [('ligandfree', True), ('broad', False)]:
                    if not unresolved or stop.is_set():
                        break
                    discovery, admission = batch/(stage+'_discovery'), batch/(stage+'_admission')
                    cmd = ['tools/search_rnp_apo_sequence.py', '--task', str(a.task), '--output-dir', str(discovery),
                           '--entry-budget', str(a.entry_budget), '--identity', '0.9']
                    if priority:
                        cmd += ['--without-nonpolymer']
                    for case in unresolved:
                        cmd += ['--case-id', case]
                    command(cmd, batch/(stage+'_search.log'))
                    command(['tools/admit_rnp_sequence_candidates.py', '--task', str(a.task),
                        '--discovery', str(discovery), '--discovery-pid', str(os.getpid()),
                        '--output-dir', str(admission), '--esm-model', str(a.esm_model), '--physical-gpus', gpu],
                        batch/(stage+'_admission.log'))
                    s = json.loads((admission/'status.json').read_text())
                    source = json.loads((discovery/'status.json').read_text())
                    info[stage] = dict(status=s['status'], verified_pt=s.get('verified_pt', 0),
                        candidate_targets=source['candidate_targets'], candidate_records=source['candidate_records'],
                        source_review_targets=source.get('source_review_targets', 0))
                    if s['status'] == 'SEQUENCE_PT_COMPLETE':
                        rows = json.loads((admission/'verified_pt_roots.json').read_text())['roots']
                        recovered = set()
                        for row in rows:
                            cases, uids = manifest_cases(Path(row['pt_root']), targets)
                            if not cases <= set(unresolved) or cases & accepted or uids & known_uids:
                                raise ValueError('RECOVERY_ROOT_CASE_DISAGREES')
                            recovered.update(cases)
                        registry.extend(rows)
                        unresolved = sorted(set(unresolved)-recovered)
                info.update(status='BATCH_COMPLETE', verified_pt=sum(r['sample_n'] for r in registry))
                events.put((info, registry))
            except Exception as exc:
                stop.set()
                events.put((dict(info, status='FAILED_UNACCEPTED', error=f'{type(exc).__name__}:{exc}'), registry))
                return
    snapshot('SEQUENCE_COHORT_RUNNING')
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(worker, gpu, list(enumerate(groups, 1))[i::len(gpus)]) for i, gpu in enumerate(gpus)]
        while not all(f.done() for f in futures) or not events.empty():
            try:
                info, rows = events.get(timeout=1)
            except queue.Empty:
                continue
            for row in rows:
                cases, uids = manifest_cases(Path(row['pt_root']), targets)
                if cases & new_cases or uids & new_uids:
                    stop.set(); errors.append(dict(error='DUPLICATE_NEW_ROOT', pt_root=row['pt_root'])); break
                new_cases.update(cases); new_uids.update(uids); roots.append(row)
            reports.append(info)
            if info['status']=='FAILED_UNACCEPTED':
                errors.append(info)
            snapshot('FAILED_REQUIRES_REVIEW' if stop.is_set() else 'SEQUENCE_COHORT_RUNNING')
            print('[SEQUENCE_COHORT_BATCH]', json.dumps(info), flush=True)
        for f in futures:
            f.result()
    snapshot('FAILED_REQUIRES_REVIEW' if errors else 'SEQUENCE_COHORT_COMPLETE_WITH_REVIEW_DISPOSITIONS')
    return 1 if errors else 0


if __name__=='__main__':
    raise SystemExit(main())
