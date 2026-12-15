#!/usr/bin/env python3
"""Focused reference repair, then locked-candidate observed-structure publication."""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.run_experimental_apo_unresolved_recovery import read_jsonl, write_json, write_jsonl, run_target


def repair_reasons(row):
    reasons = []
    if 'RAW_REFERENCE_FRAME_NOT_CONFIRMED' in row.get('issues',[]):
        reasons.append('reference_frame')
    if any('404' in s for s in row.get('issues',[])):
        reasons.append('identity_query')
    if any('OFFICIAL_REFERENCE_COUNT' in s for s in row.get('errors',[])):
        reasons.append('official_reference')
    return reasons


def _load_job_holo(job):
    from tools.refine_experimental_apo_results import load_official_posebusters_holo, val
    if job['dataset'] == 'posebusters':
        return load_official_posebusters_holo(job['selected']['target_pdb_id'],
            Path(job['official_dir']), Path(job['raw_dir']), search_parent=True)[0]
    return val.load_holo_files(Path(job['holo_protein']), Path(job['holo_ligand']))


def materialize(job):
    from tools.refine_experimental_apo_results import export_selected_pair
    from tools.expand_experimental_apo_candidates import review_entry
    from tools.summarize_experimental_apo_readiness import classify_candidate
    from multiflowdock.apo_pair_export import verify_pair, validate_mapping
    selected = dict(job['selected'])
    holo = _load_job_holo(job)
    destination = Path(job['destination'])
    reuse_errors = []
    # Read back existing exports. A recorded path is not proof of correctness.
    for sample in [destination, Path(selected['sample_dir']) if selected.get('sample_dir') else None]:
        if sample is None or not sample.is_dir():
            continue
        try:
            pair = json.loads((sample/'pair.json').read_text(encoding='utf-8'))
            restored = dict(selected, contact_chain_mapping=pair['contact_chain_mapping'])
            counts = verify_pair(sample, restored, holo)
            if sample != destination:
                if destination.exists():
                    destination.rename(destination.with_name(destination.name+'.incomplete_'+datetime.now().strftime('%H%M%S_%f')))
                shutil.copytree(sample, destination)
                verify_pair(destination, restored, holo)
            return dict(target_pdb_id=selected['target_pdb_id'], state='EXPORTED',
                        selected=restored, sample_dir=str(destination), atom_counts=counts,
                        reused=True, warnings=reuse_errors)
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            reuse_errors.append(f'INVALID_PRIOR_EXPORT:{sample}:{type(exc).__name__}:{exc}')
    # No search and no min(candidate). Re-evaluate ONLY the selected apo entry;
    # preserve the exact anchor candidate identity, including label/auth namespaces.
    rows = review_entry(Path(selected['apo_path']), selected['apo_pdb_id'],
                        selected['target_pdb_id'], holo, final_rescue=True)
    matches = [r for r in rows if r['candidate_id'] == selected['candidate_id']]
    if len(matches) != 1:
        raise ValueError('LOCKED_CANDIDATE_NOT_PRESENT_AT_OFFICIAL_SITE')
    restored = matches[0]
    validate_mapping(restored, holo)
    allowed = {'READY_STRICT_CLEAN_SCREEN','READY_MAPPED_POCKET_EMPTY',
               'READY_NATIVE_SITE_CONTEXT','CONDITIONAL_SIMPLE_COMPONENT_REVIEW'}
    if not restored.get('sequence_pocket_eligible') or classify_candidate(restored) not in allowed:
        raise ValueError('LOCKED_PAIR_RECHECK_CONFLICT:'+classify_candidate(restored))
    # Keep original admission; a fresh check is evidence, not a new selection.
    restored.update({k:v for k,v in selected.items() if k.startswith('admission_')})
    folder = Path(job['work_dir'])
    sample = Path(export_selected_pair(folder, restored, holo))
    counts = verify_pair(sample, restored, holo)
    if destination.exists():
        destination.rename(destination.with_name(destination.name+'.incomplete_'+datetime.now().strftime('%H%M%S_%f')))
    shutil.copytree(sample, destination)
    verify_pair(destination, restored, holo)
    return dict(target_pdb_id=selected['target_pdb_id'], state='EXPORTED', selected=restored,
                sample_dir=str(destination), atom_counts=counts, reused=False, warnings=reuse_errors)


def export_worker(job_path):
    job = json.loads(job_path.read_text(encoding='utf-8'))
    try:
        if job.get('deposited_assembly'):
            from multiflowdock.apo_assembly_export import materialize_assembly
            result = materialize_assembly(job)
        else:
            result = materialize(job)
    except Exception as exc:
        result = dict(target_pdb_id=job['selected']['target_pdb_id'], state='EXPORT_PENDING',
                      candidate_id=job['selected']['candidate_id'], errors=[f'{type(exc).__name__}:{exc}'])
    write_json(job_path.parent/'result.json', result)


def isolated_export(job, output, timeout):
    target = job['selected']['target_pdb_id']
    folder = output/'export_attempts'/f"{target}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    folder.mkdir(parents=True)
    job = dict(job, work_dir=str(folder))
    write_json(folder/'job.json', job)
    try:
        with (folder/'run.log').open('w',encoding='utf-8') as log:
            proc = subprocess.run([sys.executable, __file__, '--export-job', str(folder/'job.json')],
                stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f'EXPORT_PROCESS_EXIT:{proc.returncode}')
        result = json.loads((folder/'result.json').read_text(encoding='utf-8'))
    except Exception as exc:
        result = dict(target_pdb_id=target, state='EXPORT_PENDING',
                      candidate_id=job['selected']['candidate_id'], errors=[f'{type(exc).__name__}:{exc}'])
    result['log_path'] = str(folder/'run.log')
    write_json(output/'export_results'/f'{target}.json', result)
    return result


def closeout(args):
    from multiflowdock.plinder_apo_discovery import locate_pdbbind_sample_dirs
    base = args.base.resolve()
    dataset = 'PDBbind_2020_timesplit' if args.dataset == 'pdbbind' else 'PoseBustersV2'
    root = base/'datasets/raw/test'/dataset/'experimental_apo_holo'
    release = root/f'experimental_apo_final_{args.source_stamp}'
    previous = root/f'final_rescue_{args.source_stamp}'
    output = root/f'structure_closeout_{args.stamp}'
    if output.exists() and not args.resume:
        raise ValueError(f'OUTPUT_EXISTS_USE_RESUME:{output}')
    accepted = read_jsonl(release/'accepted_pairs.jsonl')
    remaining = read_jsonl(release/'unresolved_targets.jsonl')
    accepted_ids = {r['target_pdb_id'] for r in accepted}
    if len(accepted_ids) != len(accepted):
        raise ValueError('DUPLICATE_ACCEPTED_TARGET')
    todo = {r['target_pdb_id']:repair_reasons(r)
            for r in read_jsonl(previous/'target_results.jsonl')
            if r['target_pdb_id'] not in accepted_ids and repair_reasons(r)}
    output.mkdir(parents=True,exist_ok=args.resume)
    write_json(output/'repair_scope.json', todo)
    print(f'[CLOSEOUT] {dataset} accepted={len(accepted)} focused={len(todo)}', flush=True)
    official = base/'datasets/raw/posebusters_paper_data/posebusters_benchmark_set'
    raw = base/'datasets/raw/PoseBustersV2'
    if args.dataset == 'posebusters':
        targets = root/'discovery_20260916_110254_1054974/posebusters_targets.jsonl'
        passthrough = ['--posebusters-targets',str(targets),'--posebusters-official-dir',str(official),
                       '--posebusters-raw-dir',str(raw)]
    else:
        targets = base/'datasets/raw/pdbbind2020_timesplit_test_ids.txt'
        passthrough = ['--target-ids',str(targets),'--pdbbind-root',str(base/'datasets/raw/PDBbind_v2020')]
    repairs = output/'reference_repair'
    repairs.mkdir(exist_ok=True)

    def repair(target):
        saved = repairs/'targets'/target/'result.json'
        # One bounded attempt per target in this closeout, including failures.
        if args.resume and saved.is_file():
            return json.loads(saved.read_text(encoding='utf-8'))
        flags = [*passthrough,'--final-rescue','--closeout-reference']
        if 'identity_query' not in todo[target]:
            flags.append('--review-only')
        return run_target(target=target,previous_dir=previous,previous_dirs=[previous],
            output_dir=repairs,refine_script=Path(__file__).with_name('refine_experimental_apo_results.py'),
            python=Path(sys.executable),passthrough=flags,entry_budget=20,timeout_sec=args.timeout)

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(repair,t):t for t in todo}
        for future in as_completed(jobs):
            t = jobs[future]
            try:
                row = future.result()
            except Exception as exc:
                row = dict(target_pdb_id=t,state='PROCESSING_INCOMPLETE',errors=[str(exc)])
                write_json(repairs/'targets'/t/'result.json',row)
            results.append(row)
            print(f'[REFERENCE_REPAIR] {len(results)}/{len(todo)} {t} {row["state"]}',flush=True)
    write_jsonl(repairs/'target_results.jsonl', results)
    selection = output/'selection'
    if not (selection/'summary.json').is_file():
        if selection.exists():
            selection.rename(output/('selection.incomplete_'+datetime.now().strftime('%H%M%S_%f')))
        subprocess.run([sys.executable,str(Path(__file__).with_name('finalize_experimental_apo_pairs.py')),
            '--dataset',dataset,'--target-list',str(targets),'--preserve-release',str(release),
            '--result-dir',str(repairs),'--include-simple-components','--require-apo-path-exists',
            '--require-new-export','--output-dir',str(selection)],check=True)
    # Targets outside the focused set retain their prior scientific reasons.
    revised = read_jsonl(selection/'unresolved_targets.jsonl')
    old = {r['target_pdb_id']:r for r in remaining}
    revised = [r if r['target_pdb_id'] in todo else old[r['target_pdb_id']] for r in revised]
    write_jsonl(selection/'unresolved_targets.jsonl',revised)
    selection_summary = json.loads((selection/'summary.json').read_text(encoding='utf-8'))
    selection_summary['states'] = dict(Counter(r['release_state'] for r in revised))
    selection_summary['states']['ACCEPTED_EXPERIMENTAL_APO'] = selection_summary['accepted_n']
    write_json(selection/'summary.json',selection_summary)
    selected = read_jsonl(selection/'accepted_pairs.jsonl')
    locations = {}
    if args.dataset == 'pdbbind':
        locations, _ = locate_pdbbind_sample_dirs(base/'datasets/raw/PDBbind_v2020',
                                                 [r['target_pdb_id'] for r in selected])
    (output/'samples').mkdir(exist_ok=True)
    exports = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {}
        for row in selected:
            target = row['target_pdb_id']
            job = dict(dataset=args.dataset,selected=row,destination=str(output/'samples'/target),
                       official_dir=str(official),raw_dir=str(raw))
            if args.dataset == 'pdbbind':
                paths = locations.get(target,[])
                if len(paths) != 1:
                    exports.append(dict(target_pdb_id=target,state='EXPORT_PENDING',
                        candidate_id=row['candidate_id'],errors=['PDBBIND_SOURCE_MISSING_OR_AMBIGUOUS']))
                    continue
                job.update(holo_protein=str(paths[0]/f'{target}_protein.pdb'),
                           holo_ligand=str(paths[0]/f'{target}_ligand.sdf'))
            jobs[pool.submit(isolated_export,job,output,args.timeout)] = target
        for future in as_completed(jobs):
            target = jobs[future]
            try:
                row = future.result()
            except Exception as exc:
                row = dict(target_pdb_id=target,state='EXPORT_PENDING',errors=[str(exc)])
            exports.append(row)
            print(f'[STRUCTURE_EXPORT] {len(exports)}/{len(selected)} {target} {row["state"]}',flush=True)
    good = [r for r in exports if r['state']=='EXPORTED']
    write_jsonl(output/'samples.jsonl', [dict(r['selected'],sample_dir=r['sample_dir'],
        export_verified=True,protein_heavy_atom_counts=r['atom_counts']) for r in good])
    write_jsonl(output/'export_pending.jsonl',[r for r in exports if r['state']!='EXPORTED'])
    summary = dict(dataset=dataset,source_accepted_n=len(accepted),focused_repair_n=len(todo),
                   selected_n=len(selected),new_selected_n=len(selected)-len(accepted),
                   exported_verified_n=len(good),export_pending_n=len(exports)-len(good),
                   scientifically_unresolved_n=len(read_jsonl(selection/'unresolved_targets.jsonl')),
                   states=dict(Counter(r['state'] for r in exports)),source_release=str(release))
    write_json(output/'summary.json',summary)
    print('[SUMMARY]',json.dumps(summary,ensure_ascii=False),flush=True)
    archive = base/'outputs'/f'apo_structure_closeout_{args.dataset}_{args.stamp}_{datetime.now().strftime("%H%M%S_%f")}_evidence.tar.gz'
    archive.parent.mkdir(exist_ok=True)
    with tarfile.open(archive,'x:gz') as tar:
        for path in sorted(output.rglob('*')):
            if path.is_file() and path.suffix in {'.json','.jsonl','.log'}:
                tar.add(path,arcname=path.relative_to(base),recursive=False)
    print('[DATASET]',output,flush=True)
    print('[EVIDENCE]',archive,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export-job',type=Path)
    parser.add_argument('--base',type=Path)
    parser.add_argument('--dataset',choices=['pdbbind','posebusters'])
    parser.add_argument('--source-stamp',default='20260917_233855_1142696')
    parser.add_argument('--stamp')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--timeout',type=int,default=600)
    args = parser.parse_args()
    if args.export_job:
        export_worker(args.export_job)
        return
    if not args.base or not args.dataset or not args.stamp:
        parser.error('--base, --dataset and --stamp required')
    if not 1 <= args.workers <= 8 or args.timeout < 60:
        parser.error('workers 1..8 and timeout >=60 required')
    if any(c not in '0123456789_' for c in args.stamp+args.source_stamp):
        parser.error('stamps must contain digits and underscores only')
    closeout(args)


if __name__ == '__main__':
    main()
