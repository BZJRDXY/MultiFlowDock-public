"""Select current untried contract subtypes from existing metadata evidence only."""
import collections
import csv
import json
from pathlib import Path
import sys
import time

from acquire_sources import publish_json, stamp
from screen_current_pending import assessments, read


def main():
    root, work, out = map(Path, sys.argv[1:4])
    release = root/'releases/glua2_competition_20261021_2045'
    start = time.process_time()
    current = {}
    with (release/'asset_relation_index.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['collection_status']=='候选待确认': current[row['candidate_id']]=row
    assert len(current)==114344
    groups = {}
    selected = collections.defaultdict(list)
    primary = collections.Counter()
    facts = root/'work/offline_evidence_20261016_1055/grouping/relations.jsonl'
    seen = set()
    for line in facts.open(encoding='utf-8'):
        x=json.loads(line);cid=x['candidate_id']
        if cid not in current: continue
        seen.add(cid);row=current[cid];rec=assessments(root/row['assessment_ref'])[cid]
        site=rec.get('site_mapping_evidence') or {}
        annotations=rec.get('annotations') or []
        if rec['coordinate_status']!='PASS':category='native_gap'
        elif rec['relation_support']!='SUPPORTED':
            category='identity' if rec.get('identity_review_reason') else 'independent' if not rec.get('independent_experimental_pair') else 'correspondence'
        elif not site.get('complete_visible_selected_site'): category='visibility'
        else: category='environment'
        primary[category]+=1
        if category not in ('correspondence','visibility','environment'):continue
        pairchains={p['holo_chain'] for p in rec.get('protein_identity_annotations',[])}
        missing=site.get('missing_contact_residues') or []
        atoms=site.get('missing_contact_atoms') or []
        missing_unmapped=sorted({v[0] for v in missing}-pairchains)
        ambiguous=tuple(sorted(s for s in annotations if s and ('AMBIGUOUS' in s or 'CHAIN_GROUP_CORRESPONDENCE_UNRESOLVED' in s)))
        unconfirmed=[c for c in rec.get('mapped_site_environment',[]) if c.get('environment_role')!='structural_receptor_polymer']
        subtype=('fully_visible' if site.get('complete_visible_selected_site') else 'unmapped_chains' if missing_unmapped else 'missing_mapped_residues' if missing else 'missing_contact_atoms' if atoms else 'no_contacts')
        rolekind=tuple(sorted({c.get('role') for c in unconfirmed})) if category=='environment' else ()
        key=(category,x['source'],x.get('scope'),subtype,ambiguous,rolekind,bool(x.get('query_recovery_already_applied')),bool(x.get('context_recovery_already_applied')))
        g=groups.setdefault(key,dict(ids=[],holo_tasks=set(),pairs=set(),versions=set(),examples=[]))
        g['ids'].append(cid);g['holo_tasks'].add(x['holo_task_key']);g['pairs'].add(row['declared_relation_reference_key']);g['versions'].update(v['path'] for v in x['raw'].values())
        frozen=dict(x,**{k:row[k] for k in ('metadata_ref','assessment_ref','audit_ref')},current_site=site,current_unconfirmed_contacts=unconfirmed,current_annotations=annotations)
        if len(g['examples'])<2:g['examples'].append(dict(candidate_id=cid,metadata_ref=row['metadata_ref'],raw=x['raw'],missing_unmapped_chains=missing_unmapped))
        # Reuse the already approved unique source-query recovery, including
        # retained boundary ligands; selection is not a scientific upgrade.
        if category=='correspondence' and x['source']=='AHoJ-DB' and not x.get('query_recovery_already_applied') and not rec.get('identity_review_reason'):
            selected['ahoj_query_untried'].append(frozen)
        if category=='visibility' and not missing and atoms:
            selected['contact_atoms_only'].append(frozen)
        if category=='correspondence' and site.get('complete_visible_selected_site'):
            selected['visible_but_ambiguous'].append(frozen)
        if category=='environment' and any(c['component']==x['target_ccd'] for c in unconfirmed):
            selected['same_target_unknown_role'].append(frozen)
    assert len(seen)==88193
    out.mkdir(exist_ok=False)
    table=[]
    for key,g in sorted(groups.items(),key=lambda kv:-len(kv[1]['ids'])):
        table.append(dict(category=key[0],source=key[1],source_scope=key[2],subtype=key[3],ambiguity=list(key[4]),role_kinds=list(key[5]),query_already_applied=key[6],context_already_applied=key[7],source_requests=len(g['ids']),source_scoped_holo_target_keys=len(g['holo_tasks']),declared_pair_keys=len(g['pairs']),exact_version_assets=len(g['versions']),examples=g['examples']))
    for name,rows in selected.items():publish_json(out/(name+'.json'),dict(frozen_at=stamp(),release=str(release),records=rows))
    report=dict(completed_at=stamp(),release=str(release),material_candidates=len(seen),primary_categories=dict(primary),subgroups=table,selected={k:len(v) for k,v in selected.items()},cpu_seconds=time.process_time()-start,raw_cif_parses=0,scope='Current assessment/CSV pointers over existing material facts; no inferred new accepted relations. Source references and keys are not independent sample counts.')
    publish_json(out/'triage.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='subgroups'},ensure_ascii=False),flush=True)
    print(json.dumps(table[:12],ensure_ascii=False),flush=True)


if __name__=='__main__':main()
