#!/usr/bin/env python3
"""Continue interrupted RNP recovery into new, audited, train-only roots.

Reuse prepared pairs, not unaudited PT. Existing registries are read-only;
unknown build/audit failures stop new work rather than silently skip targets.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.prepare_runs_n_poses import write_json, write_jsonl
from tools.prepare_runs_n_poses_pilot_pairs import (
    read_rows, require_apo_input_frames, verify_prepared_pocket_mapping,
)


def manifest_cases(pt_root, target_ids):
    manifest = json.loads((pt_root / 'root_manifest.json').read_text())
    cases, uids = set(), set()
    for sample in manifest['samples']:
        case = sample['raw_sample_id'].rsplit('__', 1)[0]
        if case not in target_ids or case in cases or sample['sample_uid'] in uids:
            raise ValueError('MANIFEST_TARGET_OR_UID_NOT_UNIQUE:' + str(pt_root))
        cases.add(case); uids.add(sample['sample_uid'])
    if len(cases) != manifest['n_published']:
        raise ValueError('MANIFEST_COUNT_DISAGREES:' + str(pt_root))
    return cases, uids


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--esm-model', type=Path, required=True)
    p.add_argument('--physical-gpus', required=True)
    p.add_argument('--batch-targets', type=int, default=24)
    a = p.parse_args()
    gpus = a.physical_gpus.split(',')
    if not gpus or len(set(gpus)) != len(gpus) or any(not g.isdecimal() for g in gpus) or a.batch_targets < 1:
        p.error('explicit unique physical GPUs and positive batch size required')
    previous = a.task / 'multichain_partial_full_20261007_2035'
    full = a.task / 'full_20261004_223655'
    additive = a.task / 'relaxed_additives_retry_20261007_2000'
    pending = additive / 'retry_candidates_pending_admission.jsonl'
    target_ids = {r['case_id'] for r in read_rows(a.task / 'preparation_v2/targets.jsonl')}
    accepted, uids = set(), set()
    registries = [d / 'verified_pt_roots.json' for d in (full, additive, previous)]
    for ledger in registries:
        for row in json.loads(ledger.read_text())['roots']:
            c, u = manifest_cases(Path(row['pt_root']), target_ids)
            if len(c) != row['sample_n'] or c & accepted or u & uids:
                raise ValueError('BASELINE_REGISTRY_DUPLICATE_OR_COUNT_DISAGREES')
            accepted.update(c); uids.update(u)
    if len(accepted) != 677:
        raise ValueError('BASELINE_CHANGED_REVIEW_REQUIRED:' + str(len(accepted)))
    old_status = json.loads((previous / 'status.json').read_text())
    completed = {case for r in old_status['batches'] if r['status'] == 'BATCH_COMPLETE' for case in r['case_ids']}
    remaining = {r['case_id'] for r in read_rows(full / 'all_targets_disposition.jsonl')
                 if 'MULTICHAIN_PILOT_DEFERRED' in (r.get('error') or '')} - completed - accepted
    new_candidates = {r['case_id'] for r in read_rows(pending)} - accepted
    selected = remaining | new_candidates
    cached = {}
    for ledger in sorted((previous / 'batches').glob('*/pairs/selected.jsonl')):
        for row in read_rows(ledger):
            if row['case_id'] in selected:
                cached.setdefault(row['case_id'], row)
    # Give the seven unaudited full-frame products first access to a build.
    valid_cache = set()
    cache_reviews = []
    for case, row in cached.items():
        try:
            require_apo_input_frames(Path(row['sample_dir']))
            valid_cache.add(case)
        except ValueError as exc:
            if not str(exc).startswith('APO_INPUT_NO_VALID_RESIDUE_FRAME:'):
                raise
            cache_reviews.append(dict(case_id=case, sample_dir=row['sample_dir'], error=str(exc)))
    ordered = sorted(valid_cache) + sorted(selected - valid_cache)
    groups = [ordered[i:i+a.batch_targets] for i in range(0, len(ordered), a.batch_targets)]
    a.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(a.output_dir / 'run_config.json', dict(args=vars(a), baseline_pt=len(accepted),
        baseline_registries=registries, selected_cases=ordered, new_candidate_targets=len(new_candidates),
        automatic_training_injection=False, model_loss_schema_changed=False, rmsd_ceiling=None,
        source_sha256={n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in (
            'tools/recover_runs_n_poses_followup.py', 'tools/prepare_runs_n_poses_multichain.py',
            'tools/prepare_runs_n_poses_pilot_pairs.py', 'tools/build_runs_n_poses_pt_pilot.py')}))
    write_json(a.output_dir / 'cached_candidate_reviews.json', cache_reviews)
    cpu = threading.Semaphore(2)
    stop = threading.Event()
    reports, registry, errors = [], [], []
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')

    def snapshot(status):
        write_json(a.output_dir / 'verified_pt_roots.json', dict(roots=registry, baseline_pt=677,
            added_verified_pt=sum(r['sample_n'] for r in registry), baseline_registries=registries))
        write_json(a.output_dir / 'status.json', dict(status=status, baseline_pt=677,
            selected_targets=len(selected), completed_batches=len(reports), total_batches=len(groups),
            added_verified_pt=sum(r['sample_n'] for r in registry), batches=reports, errors=errors,
            physical_gpus=gpus, training=False))

    def command(cmd, log_path, cmd_env):
        with log_path.open('w') as log:
            subprocess.run([sys.executable, '-u'] + cmd, cwd=ROOT, env=cmd_env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    def worker(gpu, items):
        for index, group in items:
            if stop.is_set():
                return
            batch = a.output_dir / 'batches' / f'{index:04d}'
            batch.mkdir(parents=True, exist_ok=False)
            info = dict(batch=str(batch), case_ids=group, physical_gpu=gpu)
            try:
                pairs = batch / 'pairs'
                samples = pairs / 'prepared/samples'
                samples.mkdir(parents=True)
                ready, fresh = [], []
                for case in group:
                    if case not in valid_cache:
                        fresh.append(case); continue
                    row = dict(cached[case]); source = Path(row['sample_dir'])
                    destination = samples / source.name
                    shutil.copytree(source, destination)
                    row.update(sample_dir=str(destination), reused_prepared_from=str(source))
                    row['input_frame_check'] = require_apo_input_frames(destination)
                    row['bridge_readback'] = verify_prepared_pocket_mapping(destination)
                    write_json(destination / 'rnp_provenance.json', row)
                    ready.append(row)
                if fresh:
                    cmd = ['tools/prepare_runs_n_poses_multichain.py', '--task', str(a.task),
                           '--output-dir', str(batch / 'fresh_pairs'), '--max-targets', '0',
                           '--candidate-manifest', str(pending)]
                    for case in fresh:
                        cmd += ['--case-id', case]
                    with cpu:
                        command(cmd, batch / 'pairs.log', env)
                    for row in read_rows(batch / 'fresh_pairs/selected.jsonl'):
                        row = dict(row); source = Path(row['sample_dir']); destination = samples / source.name
                        shutil.copytree(source, destination)
                        row.update(sample_dir=str(destination), prepared_source=str(source))
                        write_json(destination / 'rnp_provenance.json', row)
                        ready.append(row)
                write_jsonl(pairs / 'selected.jsonl', ready)
                write_json(pairs / 'status.json', dict(status='PILOT_PAIR_PREPARATION_COMPLETE',
                    prepared=len(ready), attempted=len(group), pt_count=0))
                info['prepared'] = len(ready)
                result = None
                if ready and not stop.is_set():
                    command(['tools/build_runs_n_poses_pt_pilot.py', '--pair-root', str(pairs),
                             '--output-dir', str(batch / 'pt'), '--esm-model', str(a.esm_model),
                             '--physical-gpus', gpu, '--release', 'RNP_followup_'+a.output_dir.name+'_'+batch.name],
                            batch / 'pt.log', dict(env, CUDA_VISIBLE_DEVICES=gpu))
                    command(['tools/audit_runs_n_poses_target_decode.py', '--pt-workspace', str(batch / 'pt'),
                             '--output-dir', str(batch / 'pt/target_decode_audit')], batch / 'teacher.log', env)
                    v = json.loads((batch / 'pt/status.json').read_text())
                    t = json.loads((batch / 'pt/target_decode_audit/summary.json').read_text())
                    n = v['verification']['n_training_samples_verified']
                    if t['decoded'] != n or t['failures']:
                        raise ValueError('TEACHER_COUNT_OR_FAILURE')
                    c, u = manifest_cases(Path(v['pt_root']), target_ids)
                    if len(c) != n or not c <= set(group) or c & accepted or u & uids:
                        raise ValueError('NEW_ROOT_TARGET_OR_BASELINE_DISAGREES')
                    info.update(verified_pt=n, verified_case_ids=sorted(c))
                    result = dict(pt_root=v['pt_root'], sample_n=n, train_only=True,
                        verification=v['verification'], teacher_audit=str(batch / 'pt/target_decode_audit/summary.json'))
                info['status'] = 'BATCH_COMPLETE' if not stop.is_set() or result else 'PREPARED_NOT_BUILT_AFTER_FAILURE'
                yield info, result
            except Exception as exc:
                stop.set()
                yield dict(info, status='FAILED_UNACCEPTED', error=f'{type(exc).__name__}:{exc}'), None
                return

    # A queue lets one owner publish the registry while GPU workers continue.
    import queue
    events = queue.Queue()
    def run_worker(gpu, items):
        for info, result in worker(gpu, items):
            events.put((info, result))
    snapshot('FOLLOWUP_RUNNING')
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(run_worker, gpu, list(enumerate(groups, 1))[i::len(gpus)])
                   for i, gpu in enumerate(gpus)]
        while not all(f.done() for f in futures) or not events.empty():
            try:
                info, result = events.get(timeout=1)
            except queue.Empty:
                continue
            reports.append(info)
            if result:
                registry.append(result)
            if info['status'] == 'FAILED_UNACCEPTED':
                errors.append(info)
            snapshot('FAILED_REQUIRES_REVIEW' if stop.is_set() else 'FOLLOWUP_RUNNING')
            print('[FOLLOWUP_BATCH]', json.dumps(info), flush=True)
        for f in futures:
            f.result()
    snapshot('FAILED_REQUIRES_REVIEW' if errors else 'FOLLOWUP_COMPLETE_WITH_REVIEW_DISPOSITIONS')
    return 1 if errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
