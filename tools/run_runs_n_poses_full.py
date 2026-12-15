#!/usr/bin/env python3
"""All-proper RNP discovery/admission ledger with streaming, serial PT batches.

No network training. Reuse existing verified PTs and in-flight continuation.
Every proper target receives a disposition, including unavailable native query,
no candidates, scientific review, infrastructure retries and successful PT.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from tools.prepare_runs_n_poses import write_json,write_jsonl,native_queries
from tools.continue_runs_n_poses_preparation import ahoj_candidates


def read_rows(path):
    if not path.is_file():return []
    # Only complete producer records, never a half-written JSON line.
    data=path.read_text();data=data.rpartition('\n')[0]
    return [json.loads(s) for s in data.splitlines() if s.strip()]


def query_map(native):
    grouped=defaultdict(list)
    for row in native:
        if row.get('ahoj_query'):grouped[row['ahoj_query']].append(row['case_id'])
    return dict(grouped)


def reuse_records(records,mapping):
    selected={}
    for row in records:
        if row['query'] not in mapping:continue
        selected[row['query']]=dict(row,case_ids=mapping[row['query']],original_case_ids=row['case_ids'])
    return list(selected.values())


def accepted_roots(task,continuation,batches):
    roots=[task/'pilot_pt']+list(continuation.glob('*_pt'))+list(batches.glob('*/pt'))
    accepted={};registry=[]
    for root in roots:
        status=root/'status.json'
        if not status.is_file():continue
        d=json.loads(status.read_text())
        if d['status']!='PT_BUILT_AND_AUDITED':continue
        teacher=root/'target_decode_audit/summary.json'
        if not teacher.is_file():continue
        witness=json.loads(teacher.read_text())
        if witness['failures'] or witness['decoded']!=witness['requested']:continue
        manifest=json.loads((root/'pt_v2/root_manifest.json').read_text())
        verified=d['verification']['n_training_samples_verified']
        if verified!=len(manifest['samples']):raise ValueError('VERIFIED_COUNT_MANIFEST_MISMATCH:'+str(root))
        registry.append(dict(pt_root=str(root/'pt_v2'),sample_n=verified,verification=str(status)))
        for row in manifest['samples']:
            case=row['raw_sample_id'].rsplit('__',1)[0]
            accepted.setdefault(case,dict(pt_root=str(root/'pt_v2'),sample_id=row['raw_sample_id'],sample_uid=row['sample_uid']))
    return accepted,registry


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',type=Path,required=True)
    p.add_argument('--continuation',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--esm-model',type=Path,required=True)
    p.add_argument('--ahoj-root',type=Path,required=True)
    p.add_argument('--ahoj-python',type=Path,required=True)
    p.add_argument('--sifts-source',type=Path,required=True)
    p.add_argument('--batch-targets',type=int,default=24)
    args=p.parse_args()
    if args.batch_targets<1:p.error('batch-targets must be positive')
    task=args.task;out=args.output_dir;prep=task/'preparation_v2';cont=args.continuation
    targets={r['case_id']:r for r in read_rows(prep/'targets.jsonl') if r['proper']}
    if len(targets)!=3026:raise ValueError('OFFICIAL_PROPER_CENSUS_MISMATCH:'+str(len(targets)))
    out.mkdir(parents=True,exist_ok=False);batches=out/'batches';batches.mkdir()
    write_json(out/'run_config.json',dict(args=vars(args),eligible_proper_n=len(targets),
        scope='every official proper target; not a guarantee of 3026 successful PTs',
        training=False,physical_gpus=[6,7],full_ahoj_includes_failed_plinder=True))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    native=read_rows(prep/'native_queries.jsonl');retrydir=out/'native_retry';retrydir.mkdir()
    pending=[r for r in native if r['status']=='NATIVE_QUERY_RETRY_REQUIRED']
    recovered=[]
    for record in pending:
        case=record['case_id'];target=targets[case]
        recovered.extend(native_queries(target['pdb_id'],[target],retrydir))
    replacement={r['case_id']:r for r in recovered}
    native=[replacement.get(r['case_id'],r) for r in native]
    write_jsonl(out/'native_queries.jsonl',native);write_jsonl(out/'native_retry_results.jsonl',recovered)
    mapping=query_map(native);native_by_case={r['case_id']:r for r in native}
    early=read_rows(task/'ahoj_pilot32_early/query_status.jsonl')
    reuse=reuse_records(early,mapping);write_jsonl(out/'reused_query_records.jsonl',reuse)
    command=[sys.executable,'-u','tools/run_runs_n_poses_ahoj.py','--preparation',str(prep),
        '--native-manifest',str(out/'native_queries.jsonl'),'--output-dir',str(out/'ahoj_all'),
        '--ahoj-root',str(args.ahoj_root),'--ahoj-python',str(args.ahoj_python),
        '--sifts-source',str(args.sifts_source),'--workers','4','--query-timeout','1800',
        '--include-plinder-targets','--exclude-query-ledger',str(out/'reused_query_records.jsonl'),'--limit','0']
    log=(out/'ahoj_all.log').open('w')
    search=subprocess.Popen(command,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
    write_json(out/'search_process.json',dict(pid=search.pid,command=command))
    print('[FULL_SEARCH_STARTED]',search.pid,'targets',len(targets),'native_unique_queries',len(mapping),flush=True)
    handled=set();attempts={};attempt_sources={};batch_reports=[];batch_id=0
    seeded_existing_ahoj=False
    def current_records():
        # Retry records supersede the early timed-out query for the same site.
        completed=dict((r['query'],r) for r in reuse)
        for path in [cont/'ahoj_retry/query_status.jsonl',out/'ahoj_all/query_status.jsonl']:
            for r in reuse_records(read_rows(path),mapping):completed[r['query']]=r
        return list(completed.values())
    def snapshot(stage):
        accepted,registry=accepted_roots(task,cont,batches)
        records=current_records();bycase={c:r for r in records for c in r['case_ids']}
        ledger=[]
        for case in sorted(targets):
            row=dict(case_id=case,proper=True)
            if case in accepted:row.update(status='VERIFIED_PT',**accepted[case])
            elif case in attempts:
                row.update(status=attempts[case]['status'],attempt_ledger=attempt_sources[case],
                    error=attempts[case].get('error'))
            elif case in handled:row.update(status='PAIR_PENDING_OR_BATCH_FAILED')
            elif case in bycase:
                r=bycase[case]
                row.update(status=('CANDIDATES_PENDING_ADMISSION' if r.get('apo_rows') else r['status']),query=r['query'])
            elif not native_by_case[case].get('ahoj_query'):
                row.update(status=native_by_case[case]['status'],error=native_by_case[case].get('error'))
            else:row.update(status='AHOJ_QUERY_PENDING',query=native_by_case[case]['ahoj_query'])
            ledger.append(row)
        write_jsonl(out/'all_targets_disposition.jsonl',ledger)
        write_json(out/'verified_pt_roots.json',dict(roots=registry,unique_proper_targets=len(accepted)))
        write_json(out/'status.json',dict(status=stage,eligible_proper_n=len(ledger),
            dispositions=dict(Counter(r['status'] for r in ledger)),completed_queries=len(records),
            native_unique_queries=len(mapping),batch_reports=batch_reports,training=False))
        return accepted,records
    try:
        while True:
            contstatus=json.loads((cont/'status.json').read_text())
            contdone=contstatus['status'] in {'CONTINUATION_COMPLETE','FAILED_REQUIRES_REVIEW'}
            if contdone and not seeded_existing_ahoj:
                for route in ['ahoj_pairs','ahoj_retry_pairs']:
                    for r in read_rows(cont/route/'attempts.jsonl'):
                        handled.add(r['case_id']);attempts[r['case_id']]=r
                        attempt_sources[r['case_id']]=str(cont/route/'attempts.jsonl')
                seeded_existing_ahoj=True
            accepted,records=snapshot('FULL_DISCOVERY_AND_ADMISSION_RUNNING')
            # Existing continuation owns GPU6/7 until it exits its construction.
            if contdone:
                candidates,reviews=ahoj_candidates(records)
                available={r['case_id'] for r in candidates}-set(accepted)-handled
                if available:
                    usage=subprocess.check_output(['nvidia-smi','-i','6,7',
                        '--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
                    if any(int(v.strip())>1024 for v in usage.splitlines()):
                        time.sleep(30);continue # Do not consume cases or take another GPU.
                    cases=sorted(available)[:args.batch_targets];handled.update(cases)
                    batch_id+=1;batch=batches/f'{batch_id:04d}';batch.mkdir()
                    write_jsonl(batch/'candidates.jsonl',[r for r in candidates if r['case_id'] in cases])
                    report=dict(batch=str(batch),case_ids=cases,status='RUNNING')
                    try:
                        with (batch/'pairs.log').open('w') as f:
                            subprocess.run([sys.executable,'-u','tools/prepare_runs_n_poses_pilot_pairs.py',
                                '--preparation',str(prep),'--output-dir',str(batch/'pairs'),
                                '--count','0','--max-targets','0','--candidate-manifest',str(batch/'candidates.jsonl')],
                                cwd=REPO,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
                        for r in read_rows(batch/'pairs/attempts.jsonl'):
                            attempts[r['case_id']]=r;attempt_sources[r['case_id']]=str(batch/'pairs/attempts.jsonl')
                        pair=json.loads((batch/'pairs/status.json').read_text())
                        report.update(prepared=pair['prepared'])
                        if pair['prepared']:
                            with (batch/'pt.log').open('w') as f:
                                subprocess.run([sys.executable,'-u','tools/build_runs_n_poses_pt_pilot.py',
                                    '--pair-root',str(batch/'pairs'),'--output-dir',str(batch/'pt'),
                                    '--esm-model',str(args.esm_model),'--release','RNP_v6_'+out.name+'_'+batch.name],
                                    cwd=REPO,env=dict(env,CUDA_VISIBLE_DEVICES='6,7'),stdout=f,stderr=subprocess.STDOUT,check=True)
                            with (batch/'teacher.log').open('w') as f:
                                subprocess.run([sys.executable,'-u','tools/audit_runs_n_poses_target_decode.py',
                                    '--pt-workspace',str(batch/'pt'),'--output-dir',str(batch/'pt/target_decode_audit')],
                                    cwd=REPO,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
                        report.update(status='BATCH_COMPLETE')
                    except Exception as exc:
                        report.update(status='BATCH_FAILED_UNACCEPTED',error=str(exc))
                        # Unrelated batches can finish; failure remains explicit.
                    write_json(batch/'batch_status.json',report);batch_reports.append(report)
                    print('[FULL_BATCH]',batch.name,report['status'],report.get('prepared'),flush=True)
                    continue
            if search.poll() is not None and contdone:
                if search.returncode!=0:raise RuntimeError('FULL_SEARCH_COORDINATOR_FAILED:'+str(search.returncode))
                snapshot('FULL_PASS_COMPLETE_WITH_DISPOSITIONS')
                print('[FULL_PASS_COMPLETE]',len(targets),'targets accounted; not all are successful PT',flush=True)
                break
            time.sleep(30)
    except Exception as exc:
        snapshot('FAILED_REQUIRES_REVIEW')
        write_json(out/'failure.json',dict(error=str(exc),search_pid=search.pid,search_exit_code=search.poll()))
        raise
    finally:log.close()


if __name__=='__main__':main()
