#!/usr/bin/env python3
"""Extend RNP experimental-pair admission in new durable roots; no training.

Independent CPU routes, serial authorized GPU6/7 PT builds, explicit failures.
Previously admitted pilot and attempted cases remain immutable.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from tools.prepare_runs_n_poses import write_json,write_jsonl


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def ahoj_candidates(records):
    """AHoJ concatenates PDB id and AUTHOR chain; do not guess label namespace."""
    selected={}; review=[]
    for record in records:
        if record['status']!='QUERY_COMPLETE_CANDIDATES_NOT_ADMITTED': continue
        for meta in record.get('apo_rows',[]):
            match=re.fullmatch(r'([0-9A-Za-z]{4})([^\s]+)',meta.get('apo_chain',''))
            if match is None:
                review.append(dict(query=record['query'],row=meta,error='AHOJ_APO_AUTHOR_CHAIN_NOT_PARSEABLE'));continue
            pdb,chain=match.group(1).lower(),match.group(2)
            if pdb==record['query'].split()[0].lower(): continue
            for case in record['case_ids']:
                key=(case,pdb,chain)
                if key not in selected:
                    selected[key]=dict(case_id=case,apo_id=pdb+'_'+chain,source='AHoJ',
                        chain_namespace='author',metadata=meta,source_query=record['query'],
                        source_query_record=record['output'])
    return list(selected.values()),review


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--esm-model',type=Path,required=True)
    parser.add_argument('--ahoj-root',type=Path,required=True)
    parser.add_argument('--ahoj-python',type=Path,required=True)
    parser.add_argument('--sifts-source',type=Path,required=True)
    args=parser.parse_args()
    out=args.output_dir; task=args.task
    preparation=task/'preparation_v2'; early=task/'ahoj_pilot32_early'
    if json.loads((early/'status.json').read_text())['status']!='SEARCH_FINISHED_NOT_PT':
        raise RuntimeError('EARLY_AHOJ_NOT_FINISHED_NO_CONTINUATION_STARTED')
    if json.loads((task/'pilot_pt/status.json').read_text())['status']!='PT_BUILT_AND_AUDITED':
        raise RuntimeError('PILOT_NOT_VERIFIED_NO_CONTINUATION_STARTED')
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'run_config.json',dict(args=vars(args),training=False,physical_gpus=[6,7],
        previous_pilot=str(task/'pilot_pt/pt_v2'),scientific_contract='unchanged single-protein bridge; no RMSD ceiling',
        retry_timeout_sec=1800))
    write_json(out/'status.json',dict(status='CPU_ROUTES_RUNNING',training=False))
    records=rows(early/'query_status.jsonl')
    candidates,reviews=ahoj_candidates(records)
    write_jsonl(out/'ahoj_candidates.jsonl',candidates)
    write_jsonl(out/'ahoj_source_reviews.jsonl',reviews)
    timeout_queries={r['query'] for r in records if r['status'] in {'QUERY_TIMEOUT_RETRY_REQUIRED','QUERY_FAILED_RETRY_REQUIRED'}}
    retry_native=[r for r in rows(preparation/'native_queries.jsonl') if r.get('ahoj_query') in timeout_queries]
    write_jsonl(out/'retry_native_queries.jsonl',retry_native)
    native_retry=[r for r in rows(preparation/'native_query_attempts.jsonl') if r['status']=='NATIVE_QUERY_RETRY_REQUIRED']
    write_jsonl(out/'native_network_retry_pending.jsonl',native_retry)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONUNBUFFERED='1')
    handles=[]; processes=[]
    def start(name,cmd):
        handle=(out/(name+'.log')).open('w');handles.append(handle)
        process=subprocess.Popen(cmd,cwd=REPO,env=env,stdout=handle,stderr=subprocess.STDOUT)
        processes.append(process)
        write_json(out/(name+'_process.json'),dict(pid=process.pid,command=cmd))
        print('[START]',name,process.pid,flush=True);return process
    base=[sys.executable,'-u','tools/prepare_runs_n_poses_pilot_pairs.py','--preparation',str(preparation),
        '--count','0','--max-targets','0']
    try:
        plinder=start('plinder_pairs',base+['--output-dir',str(out/'plinder_pairs'),
            '--exclude-attempts',str(task/'pilot_pairs/attempts.jsonl')])
        ahoj=start('ahoj_pairs',base+['--output-dir',str(out/'ahoj_pairs'),
            '--candidate-manifest',str(out/'ahoj_candidates.jsonl')])
        retry=None
        if timeout_queries:
            retry=start('ahoj_retry',[sys.executable,'-u','tools/run_runs_n_poses_ahoj.py',
                '--preparation',str(preparation),'--native-manifest',str(out/'retry_native_queries.jsonl'),
                '--output-dir',str(out/'ahoj_retry'),'--ahoj-root',str(args.ahoj_root),
                '--ahoj-python',str(args.ahoj_python),'--sifts-source',str(args.sifts_source),
                '--workers','2','--query-timeout','1800','--limit','0'])
        routes=[('plinder',plinder),('ahoj',ahoj)]
        completed=[]
        # As soon as a CPU route finishes, build it. GPU routes never overlap.
        while routes or retry is not None:
            if retry is not None and retry.poll() is not None:
                if retry.returncode!=0: raise RuntimeError('AHOJ_RETRY_COORDINATOR_FAILED:'+str(retry.returncode))
                more,review=ahoj_candidates(rows(out/'ahoj_retry/query_status.jsonl'))
                write_jsonl(out/'ahoj_retry_candidates.jsonl',more)
                write_jsonl(out/'ahoj_retry_source_reviews.jsonl',review)
                if more:
                    routes.append(('ahoj_retry',start('ahoj_retry_pairs',base+['--output-dir',str(out/'ahoj_retry_pairs'),
                        '--candidate-manifest',str(out/'ahoj_retry_candidates.jsonl')])))
                retry=None
            ready=[(name,p) for name,p in routes if p.poll() is not None]
            for name,p in ready:
                if p.returncode!=0: raise RuntimeError(name+'_PAIR_PROCESS_FAILED:'+str(p.returncode))
                pairroot=out/(name+'_pairs');status=json.loads((pairroot/'status.json').read_text())
                if status['status']!='PILOT_PAIR_PREPARATION_COMPLETE': raise RuntimeError('PAIR_ROUTE_NOT_COMPLETE:'+name)
                if status['prepared']:
                    pt=out/(name+'_pt');gpuenv=dict(env,CUDA_VISIBLE_DEVICES='6,7')
                    with (out/(name+'_pt.log')).open('w') as log:
                        subprocess.run([sys.executable,'-u','tools/build_runs_n_poses_pt_pilot.py',
                            '--pair-root',str(pairroot),'--output-dir',str(pt),'--esm-model',str(args.esm_model),
                            '--release','RNP_Zenodo18366081_v6_'+out.name+'_'+name],cwd=REPO,env=gpuenv,
                            stdout=log,stderr=subprocess.STDOUT,check=True)
                    with (out/(name+'_teacher.log')).open('w') as log:
                        subprocess.run([sys.executable,'-u','tools/audit_runs_n_poses_target_decode.py',
                            '--pt-workspace',str(pt),'--output-dir',str(pt/'target_decode_audit')],
                            cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                    status['verified_pt']=json.loads((pt/'status.json').read_text())['verification']['n_training_samples_verified']
                else: status['verified_pt']=0
                completed.append(dict(route=name,**status))
                routes.remove((name,p));write_json(out/'status.json',dict(status='CONTINUATION_RUNNING',routes=completed,training=False))
                print('[ROUTE_COMPLETE]',name,status['verified_pt'],flush=True)
            if routes or retry is not None: time.sleep(15)
        write_json(out/'status.json',dict(status='CONTINUATION_COMPLETE',routes=completed,
            added_verified_pt=sum(r['verified_pt'] for r in completed),training=False,
            native_network_retry_pending=len(native_retry)))
        print('[COMPLETE]',sum(r['verified_pt'] for r in completed),flush=True)
    except Exception as exc:
        write_json(out/'status.json',dict(status='FAILED_REQUIRES_REVIEW',error=str(exc),training=False,
            cpu_children=[dict(pid=p.pid,exit_code=p.poll()) for p in processes]))
        # Let independent CPU searches finish their evidence; never kill a
        # coordinator alone and leave its AHoJ worker descendants unaccounted.
        # No further GPU builds are started after a failed route.
        raise
    finally:
        for handle in handles: handle.close()


if __name__=='__main__':main()
