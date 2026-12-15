"""Publish immutable ID overrides and a resolved existing-asset reference view."""
import argparse
import collections
import copy
import csv
import functools
import hashlib
import json
from pathlib import Path
import resource
import re
import time
import gemmi
from acquire_sources import publish_json, stamp


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def key(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


@functools.lru_cache(maxsize=64)
def assessments(p):return {x['candidate_id']:x for x in read(p)['records']}


@functools.lru_cache(maxsize=512)
def component_type(root,ccd):
    if not re.fullmatch('[A-Za-z0-9]+',ccd or ''):return 'CCD_TYPE_UNAVAILABLE'
    path=root/'sources/CCD'/(ccd+'.cif')
    if not path.is_file():return 'CCD_TYPE_UNAVAILABLE'
    b=gemmi.cif.read(str(path)).sole_block();value=b.get_mmcif_category('_chem_comp.')
    return (value.get('type') or ['CCD_TYPE_UNAVAILABLE'])[0]


def identity_keys(m):
    sr=m['source_record'];ha,aa=m['holo_assembly'],m['apo_assembly'];ann=sr['annotation'];namespace='AHOJ_ASU_AUTHOR_CHAIN_GROUP' if m['source']=='AHoJ-DB' else 'PLINDER_ASSEMBLY_INSTANCE_ASYM'
    raw={}
    for role in ('holo','apo'):
        revision=sr[role+'_revision'];path=m[role+'_asset'];raw[role]=dict(path=path,entry=sr[role+'_entry'],revision=[revision['source_mmcif_major_revision'],revision['source_mmcif_minor_revision']],available=True,source_receipt_ref=path+'.source.json')
    protein=ann.get('ligand_protein_chains_asym_id') or ann['system_protein_chains_asym_id'];apo=sr['link'].get('source_chain_instances',[sr['link']['source_chain_instance']]);ligand=ann['ligand_instance_chains']
    hview=key([namespace,raw['holo'],ha['model'],ha['assembly_id'],[(c,ha['operators'][c]) for c in protein]])
    aview=key([namespace,raw['apo'],aa['model'],aa['assembly_id'],[(c,aa['operators'][c]) for c in apo]])
    target=key([namespace,raw['holo'],ha['model'],ha['assembly_id'],[(c,ha['operators'][c]) for c in ligand],m.get('ligand_altloc'),ann.get('ligand_ccd_code'),'whole declared connected target; no cross-source/symmetry equivalence'])
    pair=key([namespace,sr['source_release'],hview,aview,target,m.get('chain_mapping'),m.get('evidence_scope'),m.get('coordinate_contract'),sr['link'].get('declared_holo_apo_chain_pairs')])
    return target,pair


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--release',type=Path,required=True);a=p.parse_args();r,w,out=a.root,a.work,a.release;start=time.monotonic();cpu=time.process_time()
    assert (r/'production/first4000_20261013_0230/continuation_control/stop_after_current_batch.requested').is_file()
    assert read(w/'prior36/verified_prior36.json')['recovered36_validated']==36
    base=r/'releases/offline_existing_assets_20261016_0955';out.mkdir(exist_ok=False)
    stages=[a.previous/name for name in ('representatives97','contact_representatives21','query_contact_bulk')]+[w/f'query_remaining_{i}' for i in range(2)]+[w/f'context_worker_{i}' for i in range(4)]
    assert all((w/f'query_remaining_{i}/completion.json').is_file() for i in range(2))
    assert all((w/f'context_worker_{i}/completion.json').is_file() for i in range(4)), 'Only closed workers may publish'
    details={};stage_metrics=[]
    for stage in stages:
        for f in sorted(stage.glob('batch-*/verified.json')):
            for d in read(f)['details']:
                assert d['candidate_id'] not in details;details[d['candidate_id']]=dict(d,stage=stage.name)
        if (stage/'completion.json').exists():
            value=read(stage/'completion.json');stage_metrics.append(dict(stage=stage.name,**{k:v for k,v in value.items() if k!='details'}))
    old36={x['candidate_id'] for x in read(w/'prior36/verified_prior36.json')['selected']};updates={};outcomes=collections.defaultdict(collections.Counter);phase=collections.defaultdict(collections.Counter);ccd_outcomes=collections.defaultdict(collections.Counter);native_max_delta=0.;new_conflict_review=0
    science=('collection_status','relation_support','site_occupancy_status','site_mapping_evidence','protein_identity_annotations','relation_type','independent_experimental_pair','mapped_site_environment','occupancy_connection_evidence','chemical_review_signals','definite_problems','graph_status')
    for cid,d in details.items():
        m=read(r/d['current_metadata']);old=assessments(r/d['original_assessment'])[cid];rec=assessments(r/d['current_assessment'])[cid];d['source']=m['source'];d['source_scope']=m['source_record'].get('scope','UNANNOTATED');d['declared_ligand_type']=m['source_record'].get('annotation',{}).get('ligand_molecule_type') or 'SOURCE_TYPE_NOT_ANNOTATED'
        label='failed_or_not_exported' if d['native_audit']!='PASS' else 'new_collectable' if d['before']=='候选待确认' and d['after']=='可收录' else 'new_occupied' if d['before']=='候选待确认' and d['after']=='明确不符合' else 'correspondence_only' if d['relation_before']!='SUPPORTED' and d['relation_after']=='SUPPORTED' else 'still_unknown' if d['after']=='候选待确认' else 'unchanged_control'
        outcomes[(d['source'],d['source_scope'],d['declared_ligand_type'])][label]+=1;phase[d['stage']][label]+=1
        ccd=m['source_record'].get('annotation',{}).get('ligand_ccd_code') or m['source_record'].get('query_ccd');ccd_outcomes[(d['source'],d['source_scope'],component_type(r,ccd))][label]+=1
        audit_record=assessments(r/d['current_audit'])[cid]
        for role in ('apo','holo','ligand','environment'):
            native_max_delta=max(native_max_delta,(audit_record.get(role) or {}).get('max_source_coordinate_delta',0.))
        if d['before']!='候选待确认' or d['native_audit']!='PASS':continue
        if not any(old.get(k)!=rec.get(k) for k in science):continue
        assert d.get('original_observed_atoms_preserved') is True
        if old.get('graph_status')=='conflict_review':assert rec['graph_status']=='conflict_review' and rec['chemical_review_signals']==old['chemical_review_signals']
        if rec['collection_status']=='可收录':
            assert rec['relation_support']=='SUPPORTED' and rec['site_occupancy_status'] in ('SITE_APO_SUPPORTED','SITE_APO_WITH_ENVIRONMENT') and rec['site_mapping_evidence']['complete_visible_selected_site']
            assert rec['independent_experimental_pair'] and not rec['definite_problems']
            assert all(v.startswith('CHEMISTRY:CCD_COORDINATE_STEREO_CONFLICT:') for v in rec['chemical_review_signals'])
            new_conflict_review+=int(rec['graph_status']=='conflict_review')
        current_audit=d['current_audit'];current_assessment=d['current_assessment']
        if cid in old36:
            current_audit=str((w/'prior36/coordinate_audit.json').relative_to(r));current_assessment=str((w/'prior36/assessment/assessment.json').relative_to(r))
        assert assessments(r/current_audit)[cid]['coordinate_status']=='PASS'
        folder=(r/d['current_metadata']).parent;assets={}
        for name in ('apo_protein.cif','holo_protein.cif','ligand_observed.cif','environment.cif','residue_mapping.tsv','ligand_atom_mapping.tsv','ligand_bound.sdf','apo_to_holo_transform.json'):
            f=folder/name;assets[name]=dict(path=str(f.relative_to(r)),bytes=f.stat().st_size if f.is_file() else 0)
        assert all(assets[n]['bytes'] for n in ('apo_protein.cif','holo_protein.cif','ligand_observed.cif','residue_mapping.tsv'))
        updates[cid]=dict(detail=d,record=rec,metadata=m,assets=assets,assessment=current_assessment,audit=current_audit,keys=identity_keys(m))
    assert old36<=set(updates)
    counts=collections.Counter();sourcecounts=collections.Counter();seen=set();overlays={};changed=set();kindcounts=collections.Counter()
    with (out/'relation_overlay.jsonl').open('x') as overlay:
        for name in ('collectable.jsonl','candidates.jsonl','rejected_relations.jsonl'):
            for line in (base/name).open():
                x=json.loads(line);cid=x['candidate_id'];assert cid not in seen;seen.add(cid)
                if cid in updates:
                    u=updates[cid];rec,m=u['record'],u['metadata'];assert x['collection_status']=='候选待确认';previous=dict(metadata_ref=x['metadata_ref'],assessment_ref=x['latest_verified_assessment_ref'],coordinate_evidence=x['coordinate_evidence'])
                    for field in ('collection_status','relation_support','relation_type','site_occupancy_status','graph_status','chemical_review_signals','definite_problems','annotations','independent_experimental_pair','error'):
                        if field in rec:x[field]=rec[field]
                    x.update(metadata_ref=u['detail']['current_metadata'],coordinate_assets=u['assets'],latest_verified_assessment_ref=u['assessment'],correspondence_ref=u['detail']['current_metadata'],site_evidence_ref=u['assessment'],prior_release_record=previous,
                        coordinate_evidence=dict(audit_ref=u['audit'],cached_native_audit_status='PASS',current_triple_files_present=True,existing_audit_and_file_presence_supported=True,scope='New independent native replay and approved relation/site review; complete original target and original apo atoms preserved.'),
                        current_release_ref=str(out.relative_to(r)))
                    for field in ('ancillary_graph_algorithm_review','graph_review_scope'):
                        if field in rec:x[field]=rec[field]
                    overlay.write(json.dumps(x,ensure_ascii=False)+'\n');overlays[cid]=x;changed.add(cid)
                counts[x['collection_status']]+=1;sourcecounts[(x['source'],x['collection_status'])]+=1;kindcounts[(x['source'],x.get('target_kind','UNANNOTATED'),x['collection_status'])]+=1
    assert len(seen)==300000 and set(updates)==changed and sum(counts.values())==300000
    accepted_versions=set();targets={};accepted_pairs=set();supported_pairs=set();supported_refs=0;csv_counts=collections.Counter();csv_seen=set()
    csv.field_size_limit(10*1024**2)
    with (base/'asset_relation_index.csv').open(encoding='utf-8-sig',newline='') as source,(out/'asset_relation_index.csv').open('x',encoding='utf-8-sig',newline='') as dest:
        reader=csv.DictReader(source);writer=csv.DictWriter(dest,fieldnames=reader.fieldnames);writer.writeheader()
        for row in reader:
            cid=row['candidate_id'];assert cid not in csv_seen;csv_seen.add(cid)
            if cid in updates:
                u=updates[cid];rec,m=u['record'],u['metadata'];target,pair=u['keys'];assert target==row['whole_target_reference_key'],'Declared whole target identity changed:'+cid
                row.update(baseline_collection_status=row['collection_status'],collection_status=rec['collection_status'],action='offline_approved_correspondence_recovery' if rec['collection_status']=='可收录' else 'offline_correspondence_partial_or_occupied',
                    relation_support=rec['relation_support'],site_occupancy_status=rec['site_occupancy_status'],graph_status=rec['graph_status'],metadata_ref=u['detail']['current_metadata'],assessment_ref=u['assessment'],audit_ref=u['audit'],declared_relation_reference_key=pair)
                axes=set(filter(None,row['issue_axes'].split(';')))
                if rec['relation_support']=='SUPPORTED':axes.discard('relation_correspondence_unresolved')
                if rec['site_occupancy_status']!='UNKNOWN':axes.discard('site_apo_evidence_unknown')
                axes.discard('derived_coordinate_or_mapping_file_unavailable');axes.discard('no_existing_passing_native_audit');row['issue_axes']=';'.join(sorted(axes))
            writer.writerow(row);csv_counts[row['collection_status']]+=1
            if row['relation_support']=='SUPPORTED' and row['declared_relation_reference_key']:supported_refs+=1;supported_pairs.add(row['declared_relation_reference_key'])
            if row['collection_status']=='可收录':
                accepted_versions.update((row['holo_version_asset'],row['apo_version_asset']));accepted_pairs.add(row['declared_relation_reference_key']);tk=row['whole_target_reference_key']
                if tk not in targets:targets[tk]=dict(source=row['source'],holo_version_asset=row['holo_version_asset'],model=row['holo_model'],assembly=row['holo_assembly'],target_instances=row['declared_target_instances'],metadata_ref=row['metadata_ref'],ligand_observed_cif=str(Path(row['metadata_ref']).parent/'ligand_observed.cif'),refs=0,pairs=set(),apos=set())
                t=targets[tk];t['refs']+=1;t['pairs'].add(row['declared_relation_reference_key']);t['apos'].add(row['apo_version_asset'])
    assert len(csv_seen)==293906 and all(csv_counts[k]==counts[k] for k in ('可收录','候选待确认'))
    assert counts['明确不符合']==6094+csv_counts['明确不符合']
    with (out/'ligand_target_index.csv').open('x',encoding='utf-8-sig',newline='') as f:
        fields=['source_scoped_target_key','source','holo_version_asset','model','assembly','target_instances','ligand_observed_cif','metadata_ref','accepted_source_references','accepted_pair_keys','apo_version_assets'];writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for tk,t in sorted(targets.items()):
            writer.writerow(dict(source_scoped_target_key=tk,**{k:t[k] for k in ('source','holo_version_asset','model','assembly','target_instances','ligand_observed_cif','metadata_ref')},accepted_source_references=t['refs'],accepted_pair_keys=len(t['pairs']),apo_version_assets=len(t['apos'])))
    report=dict(completed_at=stamp(),parent_release=str(base),release=str(out),source_population=300000,collection_counts=dict(counts),source_counts=[dict(source=k[0],status=k[1],count=v) for k,v in sourcecounts.items()],new_collectable=counts['可收录']-177466,verified_prior36_published=36,new_collectable_after_resume=counts['可收录']-177466-36,new_explicitly_occupied=counts['明确不符合']-6094,
        changed_ids=len(updates),committed_unique_replays=len(details),resolved_working_index_rows=len(csv_seen),accepted_version_assets=len(accepted_versions),accepted_source_scoped_whole_target_keys=len(targets),accepted_source_scoped_pair_keys=len(accepted_pairs),supported_correspondence_source_references=supported_refs,supported_source_scoped_pair_keys=len(supported_pairs),
        source_kind_status_counts=[dict(source=k[0],original_source_kind=k[1],status=k[2],count=v) for k,v in kindcounts.items()],replay_source_scope_outcomes=[dict(source=k[0],original_source_scope=k[1],declared_molecule_type=k[2],outcomes=dict(v)) for k,v in outcomes.items()],stage_outcomes={k:dict(v) for k,v in phase.items()},stage_metrics=stage_metrics,
        replay_source_ccd_type_outcomes=[dict(source=k[0],original_source_scope=k[1],deposited_CCD_component_type=k[2],outcomes=dict(v)) for k,v in ccd_outcomes.items()],new_collectable_retaining_conflict_review=new_conflict_review,max_native_coordinate_delta_angstrom=native_max_delta,
        wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        scope='ID overrides on immutable parent300000, original excluded6094 retained. CSV resolves293906 original working rows; unmodified raw/structure assets referenced in place. Whole targets and pairs are source-scoped declarations, not global canonical or independent experimental samples. Correspondence-supported does not imply apo-supported.',
        release_contract='Read parent collectable/candidates/rejected records and replace by candidate_id using relation_overlay.jsonl. No concatenation that double-counts IDs. asset_relation_index.csv is the resolved working view; ligand_target_index.csv groups accepted declared whole targets. No full duplicate JSONL, dataset or environment copy.',production_stop_marker_preserved=True)
    publish_json(out/'inventory.json',report);publish_json(out/'release_complete.json',dict(completed_at=stamp(),population_closed=True,unique_source_ids=300000,overlay_ids=len(updates),counts=dict(counts),parent_immutable=True));publish_json(w/'publication_receipt.json',dict(completed_at=stamp(),release=str(out),counts=dict(counts),prior36_published=True));print(json.dumps({k:v for k,v in report.items() if k not in ('stage_metrics','source_kind_status_counts')},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
