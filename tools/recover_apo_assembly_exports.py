#!/usr/bin/env python3
"""Only retry closeout contact-mapping failures against deposited assemblies."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
from pathlib import Path
import sys
import tarfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.closeout_experimental_apo_dataset import isolated_export
from tools.run_experimental_apo_unresolved_recovery import read_jsonl, write_json, write_jsonl

MAPPING_ERROR = 'ValueError:EXPORT_INCOMPLETE_OR_NONINJECTIVE_CONTACT_MAPPING'


def recover(args):
    dataset = 'PDBbind_2020_timesplit' if args.dataset == 'pdbbind' else 'PoseBustersV2'
    root = args.base/'datasets/raw/test'/dataset/'experimental_apo_holo'
    source = root/f'structure_closeout_{args.source_stamp}'
    output = root/f'assembly_exports_{args.stamp}'
    if output.exists() and not args.resume:
        raise ValueError('OUTPUT_EXISTS_USE_RESUME')
    prior_summary = json.loads((source/'summary.json').read_text(encoding='utf-8'))
    prior_samples = read_jsonl(source/'samples.jsonl')
    pending = read_jsonl(source/'export_pending.jsonl')
    targets = [r for r in pending if MAPPING_ERROR in r.get('errors',[])]
    prior_assembly_stamp = getattr(args, 'prior_assembly_stamp', None)
    baseline = source
    if prior_assembly_stamp:
        baseline = root/f'assembly_exports_{prior_assembly_stamp}'
        prior_samples = read_jsonl(baseline/'samples.jsonl')
        pending = read_jsonl(baseline/'export_pending.jsonl')
        pending_ids = {r['target_pdb_id'] for r in pending}
        targets = [r for r in targets if r['target_pdb_id'] in pending_ids]
    if len({r['target_pdb_id'] for r in pending}) != len(pending):
        raise ValueError('DUPLICATE_PENDING_TARGET')
    if {r['target_pdb_id'] for r in pending} & {r['target_pdb_id'] for r in prior_samples}:
        raise ValueError('SUCCESS_PENDING_OVERLAP')
    # Preflight all locked jobs before starting any work.
    jobs = {}
    for row in targets:
        target = row['target_pdb_id']
        path = Path(row['log_path']).parent/'job.json'
        job = json.loads(path.read_text(encoding='utf-8'))
        if job['selected']['candidate_id'] != row['candidate_id'] or job['selected']['target_pdb_id'] != target:
            raise ValueError(f'SOURCE_JOB_IDENTITY_MISMATCH:{target}')
        job.update(deposited_assembly=True,destination=str(output/'samples'/target))
        jobs[target] = job
    output.mkdir(parents=True,exist_ok=args.resume)
    (output/'samples').mkdir(exist_ok=True)
    print(f'[ASSEMBLY_START] {dataset} targets={len(jobs)} preserved={len(prior_samples)} workers={args.workers}',flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for target,job in jobs.items():
            saved = output/'export_results'/f'{target}.json'
            if args.resume and saved.is_file():
                result = json.loads(saved.read_text(encoding='utf-8'))
                if result['state'] == 'EXPORTED':
                    from tools.closeout_experimental_apo_dataset import _load_job_holo
                    from multiflowdock.apo_pair_export import verify_pair
                    verify_pair(result['sample_dir'],result['selected'],_load_job_holo(job))
                results.append(result)
                print(f'[REUSED] {target} {result["state"]}',flush=True)
            else:
                # Preserve any interrupted partial sample instead of overwriting it.
                partial = Path(job['destination'])
                if partial.exists():
                    partial.rename(partial.with_name(partial.name+'.incomplete_'+datetime.now().strftime('%H%M%S_%f')))
                futures[pool.submit(isolated_export,job,output,args.timeout)] = target
        for future in as_completed(futures):
            row = future.result()
            results.append(row)
            print(f'[ASSEMBLY_PROGRESS] {len(results)}/{len(jobs)} {row["target_pdb_id"]} {row["state"]}',flush=True)
    good = [r for r in results if r['state']=='EXPORTED']
    combined = prior_samples + [dict(r['selected'],sample_dir=r['sample_dir'],
        export_verified=True,protein_heavy_atom_counts=r['atom_counts']) for r in good]
    unresolved = [r for r in pending if r['target_pdb_id'] not in jobs]
    unresolved += [r for r in results if r['state']!='EXPORTED']
    write_jsonl(output/'samples.jsonl',combined)
    write_jsonl(output/'export_pending.jsonl',unresolved)
    summary = dict(dataset=dataset,source_closeout=str(source),preserved_from=str(baseline),attempted_n=len(jobs),
        preserved_exported_n=len(prior_samples),new_exported_n=len(good),
        exported_verified_n=len(combined),export_pending_n=len(unresolved),
        selected_n=prior_summary['selected_n'],
        scientifically_unresolved_n=prior_summary['scientifically_unresolved_n'])
    write_json(output/'summary.json',summary)
    archive = args.base/'outputs'/f'apo_assembly_{args.dataset}_{args.stamp}_evidence.tar.gz'
    archive.parent.mkdir(exist_ok=True)
    if archive.exists():
        archive = archive.with_name(archive.name.replace('_evidence',datetime.now().strftime('_%H%M%S_%f_evidence')))
    with tarfile.open(archive,'x:gz') as tar:
        for path in sorted(output.rglob('*')):
            if path.is_file() and path.suffix in {'.json','.jsonl','.log'}:
                tar.add(path,arcname=path.relative_to(args.base),recursive=False)
    print('[SUMMARY]',json.dumps(summary),flush=True)
    print('[DATASET]',output,flush=True)
    print('[EVIDENCE]',archive,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--dataset',choices=['pdbbind','posebusters'],required=True)
    p.add_argument('--source-stamp',default='20260918_102127_1147329')
    p.add_argument('--prior-assembly-stamp',help='Preserve successful prior assembly exports; retry only remaining mapping targets')
    p.add_argument('--stamp',required=True)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--timeout',type=int,default=600)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if not 1<=args.workers<=8 or args.timeout<60:
        p.error('workers 1..8 and timeout >=60 required')
    if any(c not in '0123456789_' for c in args.stamp+args.source_stamp+(args.prior_assembly_stamp or '')):
        p.error('stamps must contain digits and underscores')
    recover(args)


if __name__=='__main__':
    main()
