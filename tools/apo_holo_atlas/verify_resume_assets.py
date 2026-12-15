"""Verify frozen committed results and re-audit the36 saved recoveries once."""
import argparse
import collections
import json
from pathlib import Path
import resource
import sys
import time
from contextlib import redirect_stdout
import acquire_sources as ac
import audit_pilot as au
import review_pilot_relations as rv
from existing_evidence_runtime import OfflineRuntime


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def invoke(module,args):
    previous=sys.argv
    try:sys.argv=[module.__file__]+args;module.main()
    finally:sys.argv=previous


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(exist_ok=False);start=time.monotonic();cpu=time.process_time();rows={};selected=[];files={}
    for stage in ('representatives97','contact_representatives21','query_contact_bulk'):
        for path in sorted((a.previous/stage).glob('batch-*/verified.json')):
            d=read(path);assert d['candidate_ids']==[x['candidate_id'] for x in d['details']]
            for x in d['details']:
                cid=x['candidate_id'];assert cid not in rows;rows[cid]=x
                if x['before']!='可收录' and x['after']=='可收录':selected.append(x)
    assert len(rows)==206 and len(selected)==36
    wanted={x['candidate_id'] for x in selected};found=set()
    baseline=a.root/'releases/offline_existing_assets_20261016_0955'
    for line in (baseline/'candidates.jsonl').open():
        x=json.loads(line)
        if x['candidate_id'] in wanted:assert x['collection_status']=='候选待确认';found.add(x['candidate_id'])
    assert found==wanted
    summaries=[];old_records={}
    for x in selected:
        cid=x['candidate_id'];m=read(a.root/x['current_metadata']);old=read(a.root/x['original_metadata'])
        rec=next(v for v in read(a.root/x['current_assessment'])['records'] if v['candidate_id']==cid)
        assert rec['collection_status']=='可收录' and rec['coordinate_status']=='PASS' and rec['relation_support']=='SUPPORTED'
        assert rec['site_occupancy_status'] in ('SITE_APO_SUPPORTED','SITE_APO_WITH_ENVIRONMENT') and rec['site_mapping_evidence']['complete_visible_selected_site']
        assert rec['independent_experimental_pair'] and not rec['definite_problems']
        assert all(s.startswith('CHEMISTRY:CCD_COORDINATE_STEREO_CONFLICT:') for s in rec['chemical_review_signals'])
        assert m['candidate_id']==cid and old['candidate_id']==cid
        for role in ('apo','holo'):
            assert m[role+'_asset']==old[role+'_asset']
            f=a.root/m[role+'_asset'];proof=read(f.with_name(f.name+'.source.json'));assert proof['bytes']==f.stat().st_size
        for field in ('ligand_instance_chains','ligand_ccd_code'):assert m['source_record']['annotation'][field]==old['source_record']['annotation'][field]
        for name in ('apo_protein.cif','holo_protein.cif','ligand_observed.cif','residue_mapping.tsv','metadata.json'):
            f=(a.root/x['current_metadata']).parent/name;s=f.stat();assert s.st_size;files[str(f)]=[s.st_ino,s.st_size,s.st_mtime_ns]
        summaries.append(dict(candidate_id=cid,source=m['source'],status=m['status'],directory=str((a.root/x['current_metadata']).parent.relative_to(a.root))))
        old_records[cid]=rec
    ac.publish_json(a.output/'summary.json',dict(records=summaries))
    runtime=OfflineRuntime(a.root);runtime.entries={read(a.root/x['current_metadata'])['source_record'][role+'_entry'] for x in selected for role in ('holo','apo')}
    for module,name,args in [(au,'native_audit',['--root',str(a.root),'--pilot',str(a.output),'--output',str(a.output/'coordinate_audit.json')]),(rv,'relation_review',['--root',str(a.root),'--pilot',str(a.output),'--baseline',str(a.output),'--output',str(a.output/'assessment')])]:
        with (a.output/(name+'.log')).open('x') as log:
            with redirect_stdout(log):invoke(module,args)
    assert all(x['coordinate_status']=='PASS' for x in read(a.output/'coordinate_audit.json')['records'])
    for rec in read(a.output/'assessment/assessment.json')['records']:
        old=old_records[rec['candidate_id']]
        assert rec==old,'Saved scientific assessment changed:'+rec['candidate_id']
    for f,prev in files.items():s=Path(f).stat();assert [s.st_ino,s.st_size,s.st_mtime_ns]==prev
    ac.publish_json(a.output/'verified_prior36.json',dict(completed_at=ac.stamp(),previous_committed_unique_ids=len(rows),recovered36_validated=len(selected),all36_original_pending_ids=True,
        fresh_native_audits_passed=36,fresh_relation_site_reviews_identical=36,original_files_unchanged=len(files),publication_status='VERIFIED_NOT_YET_PUBLISHED',
        selected=selected,wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,counts=dict(runtime.counts)))


if __name__=='__main__':main()
