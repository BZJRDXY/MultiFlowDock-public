"""Join existing material facts to the latest formal references before scheduling."""
import argparse
import collections
import csv
import functools
import json
from pathlib import Path
import resource
import time
from acquire_sources import publish_json, stamp


def read(p):return json.loads(p.read_text(encoding='utf-8'))


@functools.lru_cache(maxsize=64)
def assessments(p):return {x['candidate_id']:x for x in read(p)['records']}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--release',type=Path,required=True);p.add_argument('--facts',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(exist_ok=False);start=time.monotonic();cpu=time.process_time()
    current={};partition=collections.Counter()
    with (a.release/'asset_relation_index.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            partition[row['collection_status']]+=1
            if row['collection_status']=='候选待确认':current[row['candidate_id']]=row
    assert partition['候选待确认']==114373 and partition['可收录']==179533
    counts=collections.Counter();axes=collections.Counter();sources=collections.Counter();seen=set();assets=set();tasks=collections.defaultdict(set);envgroups={};smallgroups={};role_candidates=[];contradictions=[];stale_refs=0
    allowed=('protein','rna','dna','protein+rna','protein+dna')
    for line in (a.facts/'relations.jsonl').open():
        x=json.loads(line);cid=x['candidate_id']
        if cid not in current:continue
        assert cid not in seen;seen.add(cid);row=current[cid];rec=assessments(a.root/row['assessment_ref'])[cid];assert rec['collection_status']=='候选待确认'
        stale_refs+=int(any(x.get(k)!=row[k] for k in ('metadata_ref','assessment_ref','audit_ref')))
        site=rec.get('site_mapping_evidence') or {};contacts=rec.get('mapped_site_environment') or [];unknown=[c for c in contacts if c.get('environment_role')!='structural_receptor_polymer'];sources[(x['source'],x.get('scope','UNANNOTATED'))]+=1;assets.update(v['path'] for v in x['raw'].values() if v.get('available'))
        if rec['coordinate_status']!='PASS':category='derived_extraction_or_native_audit_missing'
        elif rec['relation_support']!='SUPPORTED':
            category='identity_evidence_unresolved' if rec.get('identity_review_reason') else 'independent_source_unconfirmed' if not rec.get('independent_experimental_pair') else 'chain_or_contact_correspondence_unresolved'
        elif not site.get('complete_visible_selected_site'):category='critical_contact_visibility_or_mapping_incomplete'
        elif unknown:category='foreign_environment_role_unconfirmed'
        else:category='site_gate_inconsistent_with_recorded_visible_evidence'
        counts[category]+=1;tasks[category].add(x['task_key']);axes.update(x['flags'])
        if category=='site_gate_inconsistent_with_recorded_visible_evidence':
            contradictions.append(dict(x,**{k:row[k] for k in ('metadata_ref','assessment_ref','audit_ref')},current_scientific_axes=rec))
        if category!='foreign_environment_role_unconfirmed':continue
        all_polymer=all(c.get('role')=='other_polymer_context' for c in unknown)
        m=read(a.root/row['metadata_ref']) if all_polymer else None;eligible=all_polymer
        for c in unknown:
            k=(row['apo_version_asset'],row['apo_model'],row['apo_assembly'],c['chain_instance'],c['component'],str(c['auth_seq']),c.get('role'),c.get('environment_role'))
            g=envgroups.setdefault(k,dict(count=0,examples=[]));g['count']+=1
            if len(g['examples'])<2:g['examples'].append(dict(candidate_id=cid,metadata_ref=row['metadata_ref'],assessment_ref=row['assessment_ref'],target_ccd=x['target_ccd']))
            if all_polymer:
                op=m['apo_assembly']['operators'].get(c['chain_instance'],{});role=m['source_record'].get('apo_chain_role_annotations',{}).get(op.get('source_asym_id'),{})
                eligible=eligible and role.get('chain_is_ligand_like') is False and role.get('chain_receptor_type') in allowed
        if eligible:
            role_candidates.append(dict(x,**{k:row[k] for k in ('metadata_ref','assessment_ref','audit_ref')},current_unknown_contacts=unknown,role_evidence='Every unconfirmed contact is an observed source polymer with explicit nonligand receptor role already required by current extractor. Re-extraction is a compatibility check, not a new role policy.'))
        elif not all_polymer:
            for c in unknown:
                if c.get('role')!='nonpolymer':continue
                k=(row['apo_version_asset'],row['apo_model'],row['apo_assembly'],c['chain_instance'],c['component'],str(c['auth_seq']))
                g=smallgroups.setdefault(k,dict(count=0,examples=[]));g['count']+=1
                if len(g['examples'])<2:g['examples'].append(dict(candidate_id=cid,metadata_ref=row['metadata_ref'],assessment_ref=row['assessment_ref'],target_ccd=x['target_ccd']))
    assert len(seen)==88222
    publish_json(a.output/'role_compatibility_candidates.json',dict(frozen_at=stamp(),records=role_candidates))
    publish_json(a.output/'recorded_site_contradictions.json',dict(frozen_at=stamp(),records=contradictions))
    report=dict(completed_at=stamp(),formal_partition=dict(partition),material_candidates_covered=len(seen),new_material_or_declaration_suspended=len(current)-len(seen),current_reference_changes_from_historical_facts=stale_refs,primary_exclusive_groups=dict(counts),historical_overlapping_axes=dict(axes),source_scope_counts=[dict(source=k[0],original_scope=k[1],count=v) for k,v in sources.items()],independent_version_assets=len(assets),source_scoped_declared_tasks={k:len(v) for k,v in tasks.items()},polymer_role_compatibility_candidates=len(role_candidates),recorded_site_contradictions=len(contradictions),shared_environment_units=len(envgroups),top_environment_units=[dict(apo_asset=k[0],model=k[1],assembly=k[2],chain_instance=k[3],component=k[4],auth_seq=k[5],observed_role=k[6],environment_role=k[7],**v) for k,v in sorted(envgroups.items(),key=lambda z:-z[1]['count'])[:12]],top_nonpolymer_units=[dict(apo_asset=k[0],model=k[1],assembly=k[2],chain_instance=k[3],component=k[4],auth_seq=k[5],**v) for k,v in sorted(smallgroups.items(),key=lambda z:-z[1]['count'])[:12]],cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,scope='One metadata/assessment pass joined to current formal CSV, no full CIF parse or large database scan. Prior issue flags remain historical overlapping axes. Scheduling candidates are not new collection labels.')
    publish_json(a.output/'screening.json',report);print(json.dumps({k:v for k,v in report.items() if k not in ('top_environment_units','top_nonpolymer_units','historical_overlapping_axes')},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
