#!/usr/bin/env python3
"""Wait for explicit sequence discovery, then prepare/build/audit new RNP PT.

Discovery is not apo admission. Uses the existing relaxed native-assembly and
partial-target path; does not change old roots or training manifests.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.prepare_runs_n_poses import write_json
from tools.prepare_runs_n_poses_pilot_pairs import read_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', type=Path, required=True)
    p.add_argument('--discovery', type=Path, required=True)
    p.add_argument('--discovery-pid', type=int, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--esm-model', type=Path, required=True)
    p.add_argument('--physical-gpus', required=True)
    p.add_argument('--case-id', action='append', default=[],
                   help='Restrict admission to unresolved cases when resuming discovery')
    p.add_argument('--prepared-pair-root', type=Path,
                   help='Reuse completed preparation read-only; build/audit PT in the new output')
    p.add_argument('--after-admission', type=Path,
                   help='Wait for earlier admission and exclude its verified targets; no duplicate PT')
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(a.output_dir/'run_config.json', dict(args=vars(a), training=False,
        automatic_training_injection=False, model_loss_schema_changed=False, rmsd_ceiling=None))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    def status(value, **extra):
        write_json(a.output_dir/'status.json', dict(status=value, training=False, **extra))
    def command(cmd, log_name, cmd_env=env):
        with (a.output_dir/log_name).open('w') as log:
            subprocess.run([sys.executable, '-u']+cmd, cwd=ROOT, env=cmd_env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    try:
        status('WAITING_FOR_DISCOVERY')
        deadline = time.monotonic()+6*3600
        while True:
            f = a.discovery/'status.json'
            if f.is_file() and json.loads(f.read_text())['status']=='DISCOVERY_COMPLETE_NOT_PT':
                break
            if not Path('/proc/'+str(a.discovery_pid)).is_dir() or time.monotonic()>deadline:
                raise RuntimeError('DISCOVERY_DID_NOT_COMPLETE')
            time.sleep(15)
        excluded = set()
        if a.after_admission:
            status('WAITING_FOR_PRIOR_ADMISSION')
            while True:
                f = a.after_admission/'status.json'
                prior = json.loads(f.read_text())
                if prior['status'] == 'FAILED_REQUIRES_REVIEW':
                    raise RuntimeError('PRIOR_ADMISSION_REQUIRES_REVIEW')
                if prior['status'] in {'SEQUENCE_PT_COMPLETE', 'CANDIDATES_REVIEW_NOT_PT', 'NO_CANDIDATES_NO_PT'}:
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError('PRIOR_ADMISSION_DID_NOT_COMPLETE')
                time.sleep(15)
            if prior['status'] == 'SEQUENCE_PT_COMPLETE':
                registry = json.loads((a.after_admission/'verified_pt_roots.json').read_text())
                for root in registry['roots']:
                    manifest = json.loads((Path(root['pt_root'])/'root_manifest.json').read_text())
                    excluded.update(s['raw_sample_id'].rsplit('__', 1)[0] for s in manifest['samples'])
        discovery_status = json.loads((a.discovery/'status.json').read_text())
        if not discovery_status['candidate_records']:
            status('NO_CANDIDATES_NO_PT', verified_pt=0)
            return 0
        candidates = a.discovery/'candidates_pending_site_qa.jsonl'
        cases = sorted({r['case_id'] for r in read_rows(candidates)} - excluded)
        if a.case_id:
            cases = sorted(set(cases) & set(a.case_id))
        if not cases:
            status('NO_CANDIDATES_NO_PT', verified_pt=0)
            return 0
        pair_root = a.prepared_pair_root or a.output_dir/'pairs'
        if a.prepared_pair_root:
            prior = json.loads((pair_root/'status.json').read_text())
            prepared = read_rows(pair_root/'selected.jsonl')
            if prior['status'] != 'PILOT_PAIR_PREPARATION_COMPLETE' or not prepared:
                raise ValueError('REUSED_PREPARATION_NOT_COMPLETE')
            if not {r['case_id'] for r in prepared} <= set(cases):
                raise ValueError('REUSED_PREPARATION_HAS_RESOLVED_OR_UNREQUESTED_CASES')
            if a.task.resolve() not in pair_root.resolve().parents:
                raise ValueError('REUSED_PREPARATION_OUTSIDE_TASK')
            status('REUSING_PREPARED_PAIRS', pair_root=str(pair_root), selected_cases=cases)
        else:
            status('PREPARING_SEQUENCE_CANDIDATES', selected_cases=cases)
            cmd = ['tools/prepare_runs_n_poses_multichain.py', '--task', str(a.task),
                   '--output-dir', str(pair_root), '--max-targets', '0',
                   '--candidate-manifest', str(candidates), '--allow-rcsb-entity-candidates']
            for case in cases:
                cmd += ['--case-id', case]
            command(cmd, 'pairs.log')
            prepared = read_rows(pair_root/'selected.jsonl')
        if not prepared:
            status('CANDIDATES_REVIEW_NOT_PT', verified_pt=0)
            return 0
        status('WAITING_FOR_IDLE_GPU', prepared=len(prepared))
        authorized = a.physical_gpus.split(',')
        deadline = time.monotonic()+12*3600
        while True:
            gpu_rows = subprocess.check_output(['nvidia-smi', '-i', a.physical_gpus,
                '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'], text=True)
            available = [str(i) for i, memory in (map(int, line.split(',')) for line in gpu_rows.splitlines())
                         if memory <= 1024 and str(i) in authorized]
            if available:
                gpu = available[0]; break
            if time.monotonic() > deadline:
                raise TimeoutError('NO_AUTHORIZED_IDLE_GPU_NO_JOB_STOPPED')
            time.sleep(15)
        status('BUILDING_PT', prepared=len(prepared), physical_gpu=gpu)
        command(['tools/build_runs_n_poses_pt_pilot.py', '--pair-root', str(pair_root),
                 '--output-dir', str(a.output_dir/'pt'), '--esm-model', str(a.esm_model),
                 '--physical-gpus', gpu, '--release', 'RNP_sequence_'+a.output_dir.name],
                'pt.log', dict(env, CUDA_VISIBLE_DEVICES=gpu))
        command(['tools/audit_runs_n_poses_target_decode.py', '--pt-workspace', str(a.output_dir/'pt'),
                 '--output-dir', str(a.output_dir/'pt/target_decode_audit')], 'teacher.log')
        v = json.loads((a.output_dir/'pt/status.json').read_text())
        t = json.loads((a.output_dir/'pt/target_decode_audit/summary.json').read_text())
        n = v['verification']['n_training_samples_verified']
        if n != t['decoded'] or t['failures']:
            raise ValueError('TEACHER_COUNT_OR_FAILURE')
        write_json(a.output_dir/'verified_pt_roots.json', dict(roots=[dict(pt_root=v['pt_root'],
            sample_n=n, train_only=True, verification=v['verification'],
            teacher_audit=str(a.output_dir/'pt/target_decode_audit/summary.json'))]))
        status('SEQUENCE_PT_COMPLETE', verified_pt=n, physical_gpu=gpu)
        print('[SEQUENCE_PT_COMPLETE]', n, flush=True)
        return 0
    except Exception as exc:
        status('FAILED_REQUIRES_REVIEW', error=f'{type(exc).__name__}:{exc}')
        raise


if __name__=='__main__':
    raise SystemExit(main())
