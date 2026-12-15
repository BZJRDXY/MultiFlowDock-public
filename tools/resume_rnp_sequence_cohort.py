#!/usr/bin/env python3
"""Resume original RNP discovery batches in a new workspace, reusing evidence.

Preserves completed roots, queries and preparation. Only incomplete admission
is rebuilt and audited. No change to scientific rules or training population.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.prepare_runs_n_poses import write_json
from tools.prepare_runs_n_poses_pilot_pairs import read_rows
from tools.recover_runs_n_poses_followup import manifest_cases

TERMINAL = {'SEQUENCE_PT_COMPLETE', 'CANDIDATES_REVIEW_NOT_PT', 'NO_CANDIDATES_NO_PT'}


def resume_plan(config, status, accepted):
    cases = config['selected_cases']
    size = config['args']['batch_targets']
    if len(cases) != len(set(cases)) or size < 1:
        raise ValueError('INVALID_ORIGINAL_COHORT')
    completed = {int(Path(r['batch']).name) for r in status['batches']
                 if r['status'] == 'BATCH_COMPLETE'}
    groups = [(i // size + 1, cases[i:i+size]) for i in range(0, len(cases), size)]
    if completed - {i for i, _ in groups}:
        raise ValueError('COMPLETED_BATCH_OUTSIDE_COHORT')
    pending = [(i, sorted(set(group)-accepted)) for i, group in groups
               if i not in completed and set(group)-accepted]
    return groups, completed, pending


def reusable_pairs(pair_root, unresolved):
    if not (pair_root/'status.json').is_file():
        return False
    if json.loads((pair_root/'status.json').read_text())['status'] != 'PILOT_PAIR_PREPARATION_COMPLETE':
        return False
    prepared = read_rows(pair_root/'selected.jsonl')
    return bool(prepared) and {r['case_id'] for r in prepared} <= set(unresolved)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--resume-from', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--physical-gpus', required=True)
    p.add_argument('--plan-only', action='store_true')
    a = p.parse_args()
    # One serial builder uses the existing task-wide GPU lock. Other training
    # GPUs are never inherited from the historical launcher.
    if not a.physical_gpus.isdecimal():
        p.error('one explicitly authorized physical GPU required')
    original = json.loads((a.resume_from/'run_config.json').read_text())
    prior = json.loads((a.resume_from/'status.json').read_text())
    task = Path(original['args']['task'])
    targets = {r['case_id'] for r in read_rows(task/'preparation_v2/targets.jsonl')}
    registries = [Path(r) for r in original['args']['baseline_registry']]
    registries.append(a.resume_from/'verified_pt_roots.json')
    accepted, known_uids = set(), set()
    for path in registries:
        for row in json.loads(path.read_text())['roots']:
            cases, uids = manifest_cases(Path(row['pt_root']), targets)
            if len(cases) != row['sample_n'] or cases & accepted or uids & known_uids:
                raise ValueError('BASELINE_REGISTRY_DISAGREES')
            accepted.update(cases); known_uids.update(uids)
    expected = original['baseline_pt'] + prior['added_verified_pt']
    if len(accepted) != expected:
        raise ValueError('BASELINE_COUNT_DISAGREES')
    groups, completed, pending = resume_plan(original, prior, accepted)
    plan = dict(baseline_pt=len(accepted), original_batches=len(groups),
                reused_completed_batches=len(completed), pending_batches=len(pending),
                pending_targets=sum(len(g) for _, g in pending), physical_gpus=[a.physical_gpus])
    print('[RESUME_PLAN]', json.dumps(plan), flush=True)
    if a.plan_only:
        return 0
    # The source parent/children must be stopped before launching. Do not treat
    # an old status file as proof that no process is still writing it.
    for proc in Path('/proc').iterdir():
        if proc.name.isdecimal() and int(proc.name) != os.getpid():
            try:
                argv = (proc/'cmdline').read_bytes().split(b'\0')
            except (OSError, PermissionError):
                continue
            if any(s.endswith((b'recover_rnp_sequence_cohort.py', b'admit_rnp_sequence_candidates.py',
                               b'resume_rnp_sequence_cohort.py')) for s in argv):
                if any(s.decode(errors='replace').startswith(str(a.resume_from)) for s in argv):
                    raise RuntimeError('SOURCE_COHORT_STILL_RUNNING:PID='+proc.name)
    a.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(a.output_dir/'run_config.json', dict(args=vars(a), source_config=original,
        baseline_registries=registries, **plan, training=False, automatic_training_injection=False,
        scientific_rules_changed=False, rmsd_ceiling=None,
        source_sha256={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in (
            'tools/resume_rnp_sequence_cohort.py', 'tools/admit_rnp_sequence_candidates.py',
            'tools/search_rnp_apo_sequence.py', 'tools/prepare_runs_n_poses_multichain.py',
            'tools/build_runs_n_poses_pt_pilot.py')}))
    reports, roots = [], []
    new_cases, new_uids = set(), set()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONUNBUFFERED='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')

    def snapshot(value, **extra):
        write_json(a.output_dir/'verified_pt_roots.json', dict(roots=roots,
            baseline_registries=registries, baseline_pt=len(accepted),
            added_verified_pt=sum(r['sample_n'] for r in roots)))
        write_json(a.output_dir/'status.json', dict(status=value, **plan,
            completed_pending_batches=len(reports), added_verified_pt=sum(r['sample_n'] for r in roots),
            batches=reports, training=False, **extra))

    def command(cmd, log):
        with log.open('w') as f:
            subprocess.run([sys.executable, '-u']+cmd, cwd=ROOT, env=env,
                           stdout=f, stderr=subprocess.STDOUT, check=True)

    snapshot('RESUMED_COHORT_RUNNING')
    try:
        for index, group in pending:
            batch = a.output_dir/'batches'/f'{index:04d}'
            batch.mkdir(parents=True, exist_ok=False)
            unresolved = group
            info = dict(batch=str(batch), original_index=index, case_ids=group)
            snapshot('RESUMED_COHORT_RUNNING', active_batch=index)
            for stage, priority in [('ligandfree', True), ('broad', False)]:
                if not unresolved:
                    break
                old = a.resume_from/'batches'/f'{index:04d}'
                old_admission = old/(stage+'_admission')
                state_path = old_admission/'status.json'
                state = json.loads(state_path.read_text()) if state_path.is_file() else {}
                if state.get('status') in TERMINAL:
                    if state['status'] == 'SEQUENCE_PT_COMPLETE':
                        for row in json.loads((old_admission/'verified_pt_roots.json').read_text())['roots']:
                            cases, uids = manifest_cases(Path(row['pt_root']), targets)
                            if not cases <= accepted or not uids <= known_uids:
                                raise ValueError('COMPLETED_STAGE_NOT_IN_BASELINE')
                    info[stage] = dict(reused_terminal=str(old_admission), status=state['status'])
                    continue
                discovery = old/(stage+'_discovery')
                source = discovery/'status.json'
                if not source.is_file() or json.loads(source.read_text())['status'] != 'DISCOVERY_COMPLETE_NOT_PT':
                    discovery = batch/(stage+'_discovery')
                    cmd = ['tools/search_rnp_apo_sequence.py', '--task', str(task),
                        '--output-dir', str(discovery), '--entry-budget', str(original['args']['entry_budget']),
                        '--identity', str(original['sequence_identity_discovery'])]
                    if priority:
                        cmd += ['--without-nonpolymer']
                    for case in unresolved:
                        cmd += ['--case-id', case]
                    command(cmd, batch/(stage+'_search.log'))
                admission = batch/(stage+'_admission')
                cmd = ['tools/admit_rnp_sequence_candidates.py', '--task', str(task),
                    '--discovery', str(discovery), '--discovery-pid', str(os.getpid()),
                    '--output-dir', str(admission), '--esm-model', original['args']['esm_model'],
                    '--physical-gpus', a.physical_gpus]
                if reusable_pairs(old_admission/'pairs', unresolved):
                    cmd += ['--prepared-pair-root', str(old_admission/'pairs')]
                for case in unresolved:
                    cmd += ['--case-id', case]
                command(cmd, batch/(stage+'_admission.log'))
                state = json.loads((admission/'status.json').read_text())
                if state['status'] not in TERMINAL:
                    raise ValueError('ADMISSION_NOT_COMPLETE')
                info[stage] = dict(status=state['status'], verified_pt=state.get('verified_pt', 0),
                                   discovery=str(discovery), admission=str(admission))
                if state['status'] == 'SEQUENCE_PT_COMPLETE':
                    for row in json.loads((admission/'verified_pt_roots.json').read_text())['roots']:
                        cases, uids = manifest_cases(Path(row['pt_root']), targets)
                        if len(cases) != row['sample_n'] or not cases <= set(unresolved):
                            raise ValueError('RESUME_ROOT_CASE_DISAGREES')
                        if cases & (accepted | new_cases) or uids & (known_uids | new_uids):
                            raise ValueError('DUPLICATE_RESUME_ROOT')
                        roots.append(row); new_cases.update(cases); new_uids.update(uids)
                        unresolved = sorted(set(unresolved)-cases)
                    snapshot('RESUMED_COHORT_RUNNING', active_batch=index)
            info['status'] = 'BATCH_COMPLETE'
            reports.append(info)
            snapshot('RESUMED_COHORT_RUNNING')
            print('[RESUMED_BATCH]', json.dumps(info), flush=True)
        snapshot('RESUMED_COHORT_COMPLETE_WITH_REVIEW_DISPOSITIONS')
        return 0
    except Exception as exc:
        snapshot('FAILED_REQUIRES_REVIEW', error=f'{type(exc).__name__}:{exc}')
        raise


if __name__ == '__main__':
    raise SystemExit(main())
