"""Freeze contact-scope subcohorts before further coordinate outcomes."""
import argparse
import collections
import functools
import json
from pathlib import Path
from acquire_sources import publish_json, stamp


def read(p):return json.loads(p.read_text(encoding='utf-8'))


@functools.lru_cache(maxsize=64)
def assessments(p):return {r['candidate_id']:r for r in read(p)['records']}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--work',type=Path,required=True);a=p.parse_args()
    rows=read(a.work/'query_context_cohort.json')['records'];query,context=[],[];counts=collections.Counter()
    for x in rows:
        m=read(a.root/x['metadata_ref']);sr=m['source_record'];link=sr['link']
        q=[c for c in link['source_declared_holo_chain_instances'] if m['holo_assembly']['operators'][c]['source_auth_asym_id']==sr['query_auth_chain']][0]
        rec=assessments(a.root/x['assessment_ref'])[x['candidate_id']];contacts=rec['site_mapping_evidence']['missing_contact_residues']
        if contacts and all(k[0]==q for k in contacts):
            query.append(dict(x,contact_scope='all_target_contacts_on_source_query'))
            counts['query_only_contacts']+=1
        else:
            used=set(link['source_chain_instances']);remaining=[c for c,role in sr['apo_chain_role_annotations'].items() if '1.'+c not in used and role.get('chain_is_ligand_like') is False and role.get('chain_receptor_type')=='protein']
            if remaining:
                context.append(dict(x,apply_dbref_context=True,contact_scope='additional_contact_chains_with_native_apo_receptor_options'))
                counts['context_with_remaining_native_protein_options']+=1
            else:counts['context_no_remaining_native_protein_options']+=1
    publish_json(a.work/'query_contact_cohort.json',dict(frozen_at=stamp(),records=query,scope='Source query contains every originally observed target contact; still verify residue/atom visibility and occupancy independently.'))
    publish_json(a.work/'dbref_context_cohort.json',dict(frozen_at=stamp(),records=context,scope='Remaining same-model native apo protein options exist; unique DBREF and per-contact mapping not yet established.'))
    old=read(a.work/'representative_selection.json');used={x['candidate_id'] for x in old['records']};selected=[]
    for cohort,limit in [(query,16),(context,15)]:
        bins=collections.defaultdict(list)
        for x in cohort:
            if x['candidate_id'] in used:continue
            bins[(x['scope'],len(x['target_instances'] or []),(a.root/x['raw']['holo']['path']).stat().st_size>=1024**2)].append(x)
        n=0;holos=collections.Counter()
        while n<limit:
            changed=False
            for k,group in sorted(bins.items(),key=lambda t:str(t[0])):
                while group and holos[group[0]['holo_task_key']]>=2:group.pop(0)
                if not group:continue
                x=group.pop(0);selected.append(dict(x,representative_role='dbref_input_stratum' if x.get('apply_dbref_context') else 'query_contact_input_stratum'));used.add(x['candidate_id']);holos[x['holo_task_key']]+=1;n+=1;changed=True
                if n==limit:break
            if not changed:break
    states={}
    for x in selected:
        for path in [x['metadata_ref'],x['assessment_ref'],x['audit_ref']]+[v['path'] for v in x['coordinate_assets'].values()]+[v['path'] for v in x['raw'].values()]:
            f=a.root/path
            if f.is_file():s=f.stat();states[path]=[s.st_ino,s.st_size,s.st_mtime_ns]
    assert len(selected)+len(old['records'])<=128
    publish_json(a.work/'contact_representative_selection.json',dict(frozen_at=stamp(),records=selected,file_states=states,selection='Additional input strata missing from initial reuse-prioritized selection: source query-only observed contacts, or remaining native receptor options for approved DBREF. No prior selected relation replaced; all outcomes retained.'))
    publish_json(a.work/'contact_preparation.json',dict(frozen_at=stamp(),counts=dict(counts),extra_representatives=len(selected),total_distinct_representatives=len(used)))
    print(json.dumps(dict(counts=counts,extra_representatives=len(selected)),ensure_ascii=False))


if __name__=='__main__':main()
