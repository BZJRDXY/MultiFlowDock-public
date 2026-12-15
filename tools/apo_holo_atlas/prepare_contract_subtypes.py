"""Exclude actually reviewed contexts and freeze remaining specific subtypes."""
import collections
import csv
import json
from pathlib import Path
import sys
import time
from acquire_sources import publish_json, stamp
from screen_current_pending import assessments, read


def main():
    root,work=map(Path,sys.argv[1:3]);out=work/'continuation_20261023_1345';start=time.process_time()
    q={x['candidate_id']:x for x in read(out/'triage/ahoj_query_untried.json')['records']}
    old=root/'work/backlog_recovery_20261020_2225'
    recent={x['candidate_id'] for x in read(old/'ahoj_scope_context_20261021/dbref_context_cohort.json')['records']}
    uncovered=read(old/'uncovered_context.json')['records'];eligible=[];skip=collections.Counter()
    for x in uncovered:
        cid=x['candidate_id']
        if cid not in q:continue
        if cid in recent:skip['already_oct21_context_reviewed']+=1;continue
        row=q[cid];m=read(root/row['metadata_ref']);sr=m['source_record'];link=sr['link']
        if sr['source']!='AHoJ-DB':continue
        if sr.get('query_chain_recovery_scope') or sr.get('native_context_chain_recovery') or sr.get('reference_context_chain_recovery'):
            skip['current_input_already_recovered']+=1;continue
        if len(link.get('source_chain_instances',[]))!=1:
            skip['original_source_apo_group_not_singleton']+=1;continue
        if m['holo_assembly']['assembly_id']!='ASU' or m['apo_assembly']['assembly_id']!='ASU':
            skip['not_native_ASU_contract']+=1;continue
        row['apply_query_context']=True;eligible.append(row)
    ctx=out/'new_context';ctx.mkdir(exist_ok=False)
    publish_json(ctx/'dbref_context_cohort.json',dict(frozen_at=stamp(),records=eligible,scope='Current nonduplicated source-query/context cases only; prior completed ordinary context cohort excluded. Same approved ASU exactSEQRES/DBREF rules, all native target contacts required.'))
    current={}
    with (root/'releases/glua2_competition_20261021_2045/asset_relation_index.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['collection_status']=='候选待确认' and row['source']=='AHoJ-DB':current[row['candidate_id']]=row
    polymer=[];groups={}
    for line in (root/'work/offline_evidence_20261016_1055/grouping/relations.jsonl').open():
        x=json.loads(line);cid=x['candidate_id']
        if cid not in current or not x['native']:continue
        row=current[cid];rec=assessments(root/row['assessment_ref'])[cid]
        if rec['relation_support']!='SUPPORTED' or not (rec.get('site_mapping_evidence') or {}).get('complete_visible_selected_site'):continue
        unknown=[c for c in rec.get('mapped_site_environment',[]) if c.get('environment_role')!='structural_receptor_polymer']
        if not unknown or any(c['role']!='other_polymer_context' for c in unknown):continue
        z=dict(x,**{k:row[k] for k in ('metadata_ref','assessment_ref','audit_ref')},current_unconfirmed_contacts=unknown)
        polymer.append(z)
        key=row['apo_version_asset'];g=groups.setdefault(key,dict(ids=[],holo_versions=set(),targets=set(),examples=[]));g['ids'].append(cid);g['holo_versions'].add(row['holo_version_asset']);g['targets'].add(x['target_ccd'])
        if len(g['examples'])<2:g['examples'].append(cid)
    publish_json(out/'foreign_polymer_cohort.json',dict(frozen_at=stamp(),records=polymer))
    report=dict(completed_at=stamp(),source_query_historical_flags_not_current_attempts=True,new_context_relations=len(eligible),context_source_scopes=dict(collections.Counter(x['scope'] for x in eligible)),context_source_holo_tasks=len({x['holo_task_key'] for x in eligible}),context_exact_versions=len({v['path'] for x in eligible for v in x['raw'].values()}),excluded=dict(skip),foreign_polymer_relations=len(polymer),top_foreign_polymer_apo_groups=[dict(apo_asset=k,source_requests=len(g['ids']),holo_versions=len(g['holo_versions']),target_ccds=sorted(g['targets']),examples=g['examples']) for k,g in sorted(groups.items(),key=lambda kv:-len(kv[1]['ids']))[:20]],cpu_seconds=time.process_time()-start,scientific_updates=0,raw_cif_parses=0)
    publish_json(out/'subtype_scope.json',report);print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
