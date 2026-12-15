"""Freeze existing-input recovery cohort and at most128 representative controls."""
import argparse
import collections
import json
from pathlib import Path
from acquire_sources import publish_json, stamp


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    a=p.parse_args()
    records=[json.loads(line) for line in (a.work/'grouping/relations.jsonl').open()]
    tasks=collections.Counter(x['holo_task_key'] for x in records)
    cohort, retries, exclusions=[],[],collections.Counter()
    for x in records:
        if x['error'].startswith('RuntimeError:Download failed'):
            retries.append(dict(x,apply_query_context=False,recovery_class='cached_transient_extraction'))
        if 'source_chain_group_pending' not in x['flags']:
            continue
        m=read(a.root/x['metadata_ref']);sr=m['source_record'];link=sr['link']
        query=[c for c in link.get('source_declared_holo_chain_instances',[]) if m['holo_assembly']['operators'][c]['source_auth_asym_id']==sr['query_auth_chain']]
        if len(query)!=1 or len(link.get('source_chain_instances',[]))!=1:
            exclusions['source_query_or_sole_apo_not_unique']+=1
            continue
        cohort.append(dict(x,apply_query_context=True,recovery_class='source_query_and_unique_native_context'))
    cohort.sort(key=lambda x:(x['holo_task_key'],x['task_key'],x['candidate_id']))
    publish_json(a.work/'query_context_cohort.json',dict(frozen_at=stamp(),records=cohort,excluded=dict(exclusions),scope='Existing source query must be unique with sole explicitly linked apo; remaining native chains require unique full exact SEQRES and source receptor role. Unknown site remains unknown.'))
    publish_json(a.work/'cached_transient_cohort.json',dict(frozen_at=stamp(),records=retries))
    # Input-only strata, sorted high reuse first; bounded two requests per holo.
    bins=collections.defaultdict(list)
    for x in cohort:
        size=(a.root/x['raw']['holo']['path']).stat().st_size
        bins[(x['scope'],len(x['target_instances'] or []),size>=1024**2)].append(x)
    for key in bins:
        bins[key].sort(key=lambda x:(-tasks[x['holo_task_key']],x['holo_task_key'],x['candidate_id']))
    selected=[];used=set();hcount=collections.Counter()
    while len(selected)<64:
        changed=False
        for key, group in sorted(bins.items(),key=lambda kv:str(kv[0])):
            while group and hcount[group[0]['holo_task_key']]>=2:
                group.pop(0)
            if not group:continue
            x=group.pop(0);selected.append(dict(x,representative_role='recovery'));used.add(x['candidate_id']);hcount[x['holo_task_key']]+=1;changed=True
            if len(selected)==64:break
        if not changed:break
    controls=collections.Counter()
    for x in records:
        if x['candidate_id'] in used:continue
        categories=[]
        for flag in ('observed_contact_atoms_missing_in_apo','protein_identity_evidence_conflict','occupancy:FOREIGN_SITE_COMPONENT_ROLE_UNCONFIRMED','derived_extraction_or_audit_missing'):
            if flag in x['flags']:categories.append(flag)
        for category in categories:
            k=(x['source'],category)
            if controls[k]>=3:continue
            selected.append(dict(x,apply_query_context=False,representative_role='negative:'+category));used.add(x['candidate_id']);controls[k]+=1;break
    for x in retries:
        if x['candidate_id'] not in used:selected.append(dict(x,representative_role='cached_transient_recovery'));used.add(x['candidate_id'])
    # Existing positive and truly occupied controls, retaining same exact assets.
    base=a.root/'releases/stopped_existing_assets_20261014_1103'
    for filename,role in [('collectable.jsonl','positive'),('rejected_relations.jsonl','occupied')]:
        entries=set();n=0
        for line in (base/filename).open():
            x=json.loads(line);m=read(a.root/x['metadata_ref']);sr=m['source_record']
            if sr['holo_entry'] in entries:continue
            raw={}
            for which in ('holo','apo'):
                f=a.root/m[which+'_asset'];proof=read(f.with_name(f.name+'.source.json'));rev=sr[which+'_revision']
                assert f.stat().st_size==proof['bytes']
                raw[which]=dict(path=str(f.relative_to(a.root)),entry=sr[which+'_entry'],revision=[rev['source_mmcif_major_revision'],rev['source_mmcif_minor_revision']],available=True)
            selected.append(dict(candidate_id=x['candidate_id'],source=x['source'],metadata_ref=x['metadata_ref'],assessment_ref=x['latest_verified_assessment_ref'],audit_ref=x['coordinate_evidence']['audit_ref'],raw=raw,coordinate_assets=x['coordinate_assets'],apply_query_context=False,representative_role=role))
            entries.add(sr['holo_entry']);n+=1
            if n==4:break
    assert len(selected)<=128
    paths={}
    for x in selected:
        for path in [x['metadata_ref'],x['assessment_ref'],x['audit_ref']]+[v['path'] for v in x['coordinate_assets'].values()]+[v['path'] for v in x['raw'].values()]:
            f=a.root/path
            if f.is_file():
                s=f.stat();paths[path]=[s.st_ino,s.st_size,s.st_mtime_ns]
    publish_json(a.work/'representative_selection.json',dict(frozen_at=stamp(),records=selected,file_states=paths,selection='Before new outcomes: source/scope/target-instance count/raw scale, high shared-holo reuse with2-per-holo maximum; real unknown/identity/occupied and existing accepted controls. No replacement after outcomes.'))
    report=dict(frozen_at=stamp(),cohort=len(cohort),cohort_sources=dict(collections.Counter(x['source'] for x in cohort)),query_uniqueness_exclusions=dict(exclusions),cached_transient=len(retries),representatives=len(selected),representative_roles=dict(collections.Counter(x['representative_role'] for x in selected)),representative_sources=dict(collections.Counter(x['source'] for x in selected)),original_file_states=len(paths))
    publish_json(a.work/'preparation.json',report);print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
