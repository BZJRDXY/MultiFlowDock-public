"""Trace committed possible-to-zero-mapping records without replaying CIFs."""
import argparse
import collections
import copy
import csv
import hashlib
import json
from pathlib import Path
import time
from acquire_sources import publish_json, stamp


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();cpu=time.process_time();w=a.output;w.mkdir(exist_ok=False)
    selection=read(a.previous/'full_native_v5/selection.json')['records'];rows=read(a.previous/'full_native_v5/native/completion.json')['details'];by={x['candidate_id']:x for x in selection};assert len(rows)==len(by)==88
    groups=collections.defaultdict(list);examples=[];types=set();assetset=set();targets=set();paths={}
    for d in rows:
        x=by[d['candidate_id']];m=read(a.root/d['current_metadata']);sr=m['source_record'];link=sr['link'];pairs=x['preflight_expected_pairs'];query=sr['query_chain_recovery_scope']['recovered_source_declared_query_pair']
        assert link['declared_holo_apo_chain_pairs']==pairs and pairs and link['chain_correspondence_pending'] is True
        assert not m['chain_mapping'] and not m['mapped_holo_chains']
        assert m['holo_assembly']['operators'][query[0]]['source_auth_asym_id']==sr['query_auth_chain']
        assert m['apo_assembly']['operators'][query[1]]['source_auth_asym_id']==sr['upstream']['chains3']
        needed={v[0] for v in d['site_evidence']['missing_contact_residues']};assert needed<={v[0] for v in pairs}
        with ((a.root/d['current_metadata']).parent/'residue_mapping.tsv').open() as f:
            mapping=list(csv.DictReader(f,delimiter='\t'))
        assert all(v['correspondence']=='missing' for v in mapping)
        sourcekey=(m['holo_asset'],m['holo_assembly']['model'],m['holo_assembly']['assembly_id'],tuple(sr['annotation']['ligand_instance_chains']),tuple(sorted(needed)),len(pairs))
        groups[sourcekey].append(d['candidate_id']);assetset.update((m['holo_asset'],m['apo_asset']));targets.add((m['holo_asset'],tuple(sr['annotation']['ligand_instance_chains'])))
        if sourcekey not in types and len(examples)<4:
            # Input diversity: both target entries and one/two validated pairs.
            if len(examples)<2 or m['holo_asset']!=examples[0]['holo_asset'] or sourcekey[3]!=tuple(examples[0]['target_instances']):
                types.add(sourcekey);examples.append(dict(candidate_id=d['candidate_id'],holo_asset=m['holo_asset'],target_instances=sr['annotation']['ligand_instance_chains'],preflight_ref=x['preflight_ref'],expected_pairs=pairs,input_metadata=x['metadata_ref'],result_metadata=d['current_metadata'],pending=link['chain_correspondence_pending'],executed_chain_mapping=m['chain_mapping'],observed_contacts=d['site_evidence']['observed_target_contact_residues'],paired_contacts=d['site_evidence']['paired_observed_contact_residues'],required_contact_chains=sorted(needed),source_query_author=sr['query_auth_chain'],source_apo_author=sr['upstream']['chains3']))
        for ref in [d['current_metadata'],d['current_assessment'],d['current_audit']]+[str((Path(d['current_metadata']).parent)/n) for n in ('apo_protein.cif','holo_protein.cif','ligand_observed.cif','residue_mapping.tsv')]:
            f=a.root/ref;s=f.stat();paths[ref]=[s.st_ino,s.st_size,s.st_mtime_ns]
    # Ensure all target-entry/whole-target types have a fixed representative.
    covered={(e['holo_asset'],tuple(e['target_instances'])) for e in examples}
    for x in selection:
        m=read(a.root/x['metadata_ref']);tk=(m['holo_asset'],tuple(m['source_record']['annotation']['ligand_instance_chains']))
        if tk not in covered and len(examples)<4:
            d=next(v for v in rows if v['candidate_id']==x['candidate_id']);sr=m['source_record'];examples.append(dict(candidate_id=x['candidate_id'],holo_asset=m['holo_asset'],target_instances=sr['annotation']['ligand_instance_chains'],preflight_ref=x['preflight_ref'],expected_pairs=x['preflight_expected_pairs'],input_metadata=x['metadata_ref'],result_metadata=d['current_metadata'],pending=True,executed_chain_mapping=[],observed_contacts=d['site_evidence']['observed_target_contact_residues'],paired_contacts=0,required_contact_chains=sorted({v[0] for v in d['site_evidence']['missing_contact_residues']})));covered.add(tk)
    selected=[copy.deepcopy(by[x['candidate_id']]) for x in examples]
    controls=read(a.previous.parent/'plinder_representatives7_selection.json')['records'][-2:]
    for c in controls:
        m=read(a.root/c['metadata_ref']);x=dict(c,raw={},coordinate_assets={})
        for role in ('holo','apo'):
            rev=m['source_record'][role+'_revision'];x['raw'][role]=dict(path=m[role+'_asset'],entry=m['source_record'][role+'_entry'],revision=[rev['source_mmcif_major_revision'],rev['source_mmcif_minor_revision']],available=True)
        for name in ('apo_protein.cif','holo_protein.cif','ligand_observed.cif','residue_mapping.tsv'):
            f=(a.root/c['metadata_ref']).parent/name;x['coordinate_assets'][name]=dict(path=str(f.relative_to(a.root)),bytes=f.stat().st_size,available=True)
        x['audit_ref']=str(((a.root/c['metadata_ref']).parent.parent/'coordinate_audit.json').relative_to(a.root));selected.append(x)
    source=a.previous.parent/'recipe';fragments={}
    for name,needle in [('extract_pilot.py','candidates = [] if correspondence_pending'),('run_existing_evidence.py',"source['link']['declared_holo_apo_chain_pairs']")]:
        f=source/name;lines=f.read_text().splitlines();i=next(i for i,s in enumerate(lines) if needle in s);fragments[name]=dict(path=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),lines=[dict(line=j+1,text=lines[j]) for j in range(max(0,i-2),min(len(lines),i+8))])
    publish_json(w/'representative_selection.json',dict(frozen_at=stamp(),records=selected,scope='Input-diverse stale-pending representatives plus prior positive/occupied controls; no outcome-based replacement'))
    publish_json(w/'frozen88_selection.json',dict(frozen_at=stamp(),records=selection))
    publish_json(w/'prior_file_states.json',paths)
    report=dict(completed_at=stamp(),relations=88,stale_pending_with_nonempty_validated_pairs=88,zero_mapping_records=88,actual_target_groups=len(targets),independent_version_assets=len(assetset),input_dependency_groups=[dict(holo_asset=k[0],model=k[1],assembly=k[2],target_instances=k[3],required_contact_chains=k[4],validated_pair_count=k[5],affected_relations=len(v),examples=v[:2]) for k,v in groups.items()],representatives=examples,source_fragments=fragments,cpu_seconds=time.process_time()-cpu,scope='Metadata and existing residue-map trace only. No coordinate parsing/replay or collection-status changes. Stale execution flag proven; downstream site sufficiency not inferred.')
    publish_json(w/'zero_mapping_trace.json',report);print(json.dumps({k:v for k,v in report.items() if k not in ('representatives','source_fragments','input_dependency_groups')},ensure_ascii=False))


if __name__=='__main__':main()
