"""Fixed A/B/A/B prefilter-to-extraction parity and cost experiment (CPU only)."""
import collections
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time


def read(p): return json.loads(Path(p).read_text())


def main():
    root, work = map(Path, sys.argv[1:])
    recipe = Path(__file__).resolve().parent
    cohort = read(work/'cache8.json')['records']
    assert len(cohort) <= 64
    outputs = []
    for name, reuse in [('A0',False),('B0',True),('A1',False),('B1',True)]:
        out=work/('connection_'+name); out.mkdir(exist_ok=False)
        (out/'dbref_context_cohort.json').write_text(json.dumps(dict(records=cohort)))
        cache=out/'sequence_maps.json'
        def stage(label, script, args):
            cmd=[sys.executable,str(recipe/'measure_existing_stage.py'),str(out/(label+'_measure.json')),str(recipe/script)]+args
            if reuse:cmd+=['--sequence-cache',str(cache)]
            def limit():resource.setrlimit(resource.RLIMIT_CPU,(600,610))
            with (out/(label+'.log')).open('x') as f:
                rc=subprocess.call(cmd,stdout=f,stderr=subprocess.STDOUT,preexec_fn=limit)
            if rc:raise RuntimeError(name+':'+label+':rc='+str(rc))
        stage('prefilter','prefilter_existing_context.py',['--root',str(root),'--work',str(out),'--cpu-seconds','550'])
        selected=read(out/'context_prefilter/selection.json')['records']
        assert {x['candidate_id'] for x in selected}=={x['candidate_id'] for x in cohort}
        stage('extract','run_existing_evidence.py',['--root',str(root),'--selection',str(out/'context_prefilter/selection.json'),'--output',str(out/'native'),'--cpu-seconds','550'])
        completion=read(out/'native/completion.json')
        assert completion['processed']==len(cohort) and not completion['budget_reached']
        outputs.append(out)
        print(name,json.dumps({label:read(out/(label+'_measure.json'))['cpu_seconds'] for label in ('prefilter','extract')}),flush=True)
    def normalize(v,out):
        if isinstance(v,dict):return {k:normalize(x,out) for k,x in v.items() if k not in ('completed_at','started_at','updated_at','frozen_at')}
        if isinstance(v,list):return [normalize(x,out) for x in v]
        if isinstance(v,str):return v.replace(str(out.relative_to(root)),'<BRANCH>')
        return v
    def science(out):
        values={};completion=read(out/'native/completion.json')
        for d in completion['details']:
            cid=d['candidate_id'];m=read(root/d['current_metadata']);au=next(x for x in read(root/d['current_audit'])['records'] if x['candidate_id']==cid);rec=next(x for x in read(root/d['current_assessment'])['records'] if x['candidate_id']==cid)
            folder=(root/d['current_metadata']).parent
            hashes={name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in ('holo_protein.cif','apo_protein.cif','ligand_observed.cif','residue_mapping.tsv')}
            values[cid]=dict(metadata=normalize(m,out),audit=normalize(au,out),assessment=normalize(rec,out),native_file_hashes=hashes)
        return values
    base=science(outputs[0]);parity=[]
    for out in outputs[1:]:
        current=science(out)
        mismatch=[cid for cid in base if current[cid]!=base[cid]]
        parity.append(dict(branch=out.name,equal=not mismatch,mismatch_ids=mismatch))
    report=dict(order=[p.name for p in outputs],relations_per_branch=len(cohort),native_extraction_executions=len(cohort)*4,
        prefilter_relation_executions=len(cohort)*4,parity=parity,branches=[])
    for out in outputs:
        d=dict(branch=out.name)
        for label in ('prefilter','extract'):d[label]=read(out/(label+'_measure.json'))
        d['outcomes']=read(out/'native/completion.json')['outcomes'];d['sequence_cache']=read(out/'native/completion.json').get('shared_sequence_counts');report['branches'].append(d)
    with (work/'connection_comparison.json').open('x') as f:json.dump(report,f,indent=2)
    assert all(x['equal'] for x in parity),'Scientific parity failed; do not promote cache'
    print(json.dumps(dict(parity=parity,native_executions=report['native_extraction_executions'])),flush=True)


if __name__=='__main__':main()
