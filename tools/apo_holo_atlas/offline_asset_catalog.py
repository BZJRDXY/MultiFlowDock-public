"""Offline existing-population availability and declared-identity reference catalog."""
import argparse,collections,functools,hashlib,json,os,pathlib,resource,time
import pyarrow.parquet as pq
from acquire_sources import publish_json,source_lock,stamp
from extract_pilot import source_asset

def read(p):return json.loads(p.read_text())
def key(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
@functools.lru_cache(maxsize=128)
def assessment(path):return {x['candidate_id']:x for x in read(path)['records']}
@functools.lru_cache(maxsize=128)
def audit(path):return {x['candidate_id']:x for x in read(path)['records']}

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();r,out=a.root,a.output
 out.mkdir(exist_ok=a.resume);(out/'shards').mkdir(exist_ok=a.resume);rawcache={};start=time.monotonic();revisions={x['entry_pdb_id']:x for x in pq.read_table(r/'sources/PLINDER/2026-09/index/entry_sources.parquet').to_pylist()};published=r/'releases/stopped_existing_assets_20261014_1103';stop=r/'production/first4000_20261013_0230/continuation_control/stop_after_current_batch.requested';assert stop.exists()
 def rawcheck(relative):
  if relative in rawcache:return rawcache[relative],False
  f=r/relative;recpath=f.with_name(f.name+'.source.json');s=f.stat() if f.is_file() else None;proof=read(recpath) if recpath.is_file() else None
  result=dict(path=relative,present=s is not None,bytes=s.st_size if s else 0,source_receipt_ref=str(recpath.relative_to(r)) if proof else None,receipt_url=proof.get('url') if proof else None,recorded_sha256=proof.get('sha256') if proof else None,receipt_bytes_match=bool(s and proof and s.st_size==proof['bytes']),checked_at=stamp())
  if s:result.update(inode=s.st_ino,device=s.st_dev,mtime_ns=s.st_mtime_ns)
  else:
   partial=f.with_name(f.name+'.partial');result['partial_bytes']=partial.stat().st_size if partial.is_file() else 0
  rawcache[relative]=result;return result,True
 with source_lock(out/'catalog.lock'):
  if not(out/'execution_config.json').exists():publish_json(out/'execution_config.json',dict(started_at=stamp(),pid=os.getpid(),source_release=str(published),scope='Existing accepted/candidate population only; metadata/file association and receipt lengths. No CIF parse/hash/download, no scientific labels changed.',resume_semantics='Completed5000-row shards reused; uncommitted attempt files retained, source snapshot frozen. File availability is a checked-at observation, not an atomic filesystem transaction.'))
  chunk=[];ordinal=0;seen=0
  def flush(items,number):
   nonlocal seen
   directory=out/'shards';receipt=directory/f'{number:04d}.receipt.json';path=directory/f'{number:04d}.jsonl';assetpath=directory/f'{number:04d}.raw_assets.json'
   if receipt.exists():
    old=read(receipt)
    if old['candidate_ids']!=[x['candidate_id'] for x in items]:raise ValueError('Frozen shard population changed')
    for asset in read(assetpath):rawcache[asset['path']]=asset
    seen+=len(items);return
   counts=collections.Counter();actions=collections.Counter();issues=collections.Counter();newassets=[];temp=path.with_name(path.name+f'.attempt_{os.getpid()}');cpu=time.process_time();t=time.monotonic()
   with temp.open('x') as stream:
    for x in items:
     m=read(r/x['metadata_ref']);cid=x['candidate_id'];sr=m['source_record'];rec=assessment(r/x['latest_verified_assessment_ref'])[cid];oldaudit=audit(r/x['coordinate_evidence']['audit_ref'])[cid];ann=sr.get('annotation',{});raw={};allraw=True;unresolved=[]
     for role in ('holo','apo'):
      revision=sr.get(role+'_revision') or revisions.get(sr[role+'_entry'])
      try:
       file,url,major,minor=source_asset(r,sr[role+'_entry'],revision);relative=str(file.relative_to(r));state,new=rawcheck(relative)
       if new:newassets.append(state)
       okay=state['present'] and state['receipt_bytes_match'] and state['receipt_url']==url
       raw[role]=dict(path=relative,entry=sr[role+'_entry'],revision=[major,minor],available=okay,source_receipt_ref=state['source_receipt_ref'])
       declared=m.get(role+'_asset')
       if declared and declared!=relative:unresolved.append('DECLARED_VERSION_ASSET_ASSOCIATION_CONFLICT')
       allraw=allraw and okay
      except ValueError as e:raw[role]=dict(entry=sr[role+'_entry'],available=False,reason=str(e));allraw=False;unresolved.append('REVISION_DECLARATION_MISSING')
     native=x['coordinate_evidence']['existing_audit_and_file_presence_supported'];views={};core=True
     for name in ('apo_protein.cif','holo_protein.cif','ligand_observed.cif','residue_mapping.tsv'):
      ref=x['coordinate_assets'][name];f=r/ref['path'];s=f.stat() if f.is_file() else None;okay=bool(s and s.st_size and s.st_size==ref['bytes']);views[name]=dict(path=ref['path'],available=okay,bytes=s.st_size if s else 0)
      if s:views[name].update(inode=s.st_ino,device=s.st_dev)
      core=core and okay
     assoc=bool(m['candidate_id']==cid and m['source']==x['source'] and m['source_record']['holo_entry']==x['holo_entry'] and m['source_record']['apo_entry']==x['apo_entry'])
     if not assoc:unresolved.append('SOURCE_CANDIDATE_ASSOCIATION_CONFLICT')
     namespace='AHOJ_ASU_AUTHOR_CHAIN_GROUP' if x['source']=='AHoJ-DB' else 'PLINDER_ASSEMBLY_INSTANCE_ASYM';hview=aview=target=pair=None
     if native:
      ha,aa=m['holo_assembly'],m['apo_assembly'];ligand=ann['ligand_instance_chains'];protein=ann.get('ligand_protein_chains_asym_id') or ann['system_protein_chains_asym_id'];apo=sr['link'].get('source_chain_instances',[sr['link']['source_chain_instance']])
      if not all(c in ha['operators'] for c in ligand+protein) or not all(c in aa['operators'] for c in apo):unresolved.append('DECLARED_CHAIN_OPERATOR_MISSING')
      else:
       hview=key([namespace,raw['holo'],ha['model'],ha['assembly_id'],[(c,ha['operators'][c]) for c in protein]])
       aview=key([namespace,raw['apo'],aa['model'],aa['assembly_id'],[(c,aa['operators'][c]) for c in apo]])
       target=key([namespace,raw['holo'],ha['model'],ha['assembly_id'],[(c,ha['operators'][c]) for c in ligand],m.get('ligand_altloc'),ann.get('ligand_ccd_code'),'whole declared connected target; no cross-source/symmetry equivalence'])
       pair=key([namespace,sr['source_release'],hview,aview,target,m.get('chain_mapping'),m.get('evidence_scope'),m.get('coordinate_contract'),sr['link'].get('declared_holo_apo_chain_pairs')])
     signals=rec.get('chemical_review_signals') or [];onlygraph=bool(signals) and all(s.startswith('CHEMISTRY:CCD_COORDINATE_STEREO_CONFLICT:') for s in signals)
     eligible=(x['collection_status']=='候选待确认' and onlygraph and native and oldaudit['coordinate_status']=='PASS' and rec['coordinate_status']=='PASS' and rec.get('independent_experimental_pair') is True and rec['relation_support']=='SUPPORTED' and rec['site_occupancy_status'] in ('SITE_APO_SUPPORTED','SITE_APO_WITH_ENVIRONMENT') and not rec.get('definite_problems') and allraw and core and not unresolved)
     axes=[]
     if not allraw:axes.append('exact_version_or_source_receipt_unavailable')
     if not core:axes.append('derived_coordinate_or_mapping_file_unavailable')
     if not native:axes.append('no_existing_passing_native_audit')
     if rec['relation_support']!='SUPPORTED':axes.append('relation_correspondence_unresolved')
     if rec['site_occupancy_status']=='UNKNOWN':axes.append('site_apo_evidence_unknown')
     if signals:axes.append('chemical_algorithm_review' if onlygraph else 'other_chemical_conflict_review')
     axes.extend(unresolved)
     if x['collection_status']=='可收录':action='accepted_usable' if native and allraw and core and not unresolved else 'accepted_availability_or_association_gap'
     elif not allraw:action='new_material_required_suspended'
     elif unresolved:action='evidence_insufficient_keep_unknown'
     elif eligible:action='existing_cache_approved_graph_policy_recovery'
     elif not core and native:action='existing_cache_derived_file_repair_possible'
     else:action='evidence_insufficient_keep_unknown'
     counts[x['collection_status']]+=1;actions[action]+=1;issues.update(axes)
     record=dict(candidate_id=cid,source=x['source'],source_release=x['source_release'],baseline_collection_status=x['collection_status'],action=action,issue_axes=axes,metadata_ref=x['metadata_ref'],assessment_ref=x['latest_verified_assessment_ref'],audit_ref=x['coordinate_evidence']['audit_ref'],existing_native_audit_reused=native,raw_assets=raw,coordinate_assets=views,optional_assets={k:v for k,v in x['coordinate_assets'].items() if k not in views},holo_model=m.get('holo_assembly',{}).get('model'),apo_model=m.get('apo_assembly',{}).get('model'),holo_assembly=m.get('holo_assembly',{}).get('assembly_id'),apo_assembly=m.get('apo_assembly',{}).get('assembly_id'),declared_target_instances=ann.get('ligand_instance_chains'),target_ccd=ann.get('ligand_ccd_code'),holo_receptor_reference_key=hview,apo_receptor_reference_key=aview,whole_target_reference_key=target,declared_relation_reference_key=pair,relation_support=rec['relation_support'],site_occupancy_status=rec['site_occupancy_status'],graph_status=rec['graph_status'],chemical_review_signals=signals,first_blocking_error=rec.get('error'),approved_graph_recovery_eligible=eligible)
     stream.write(json.dumps(record,ensure_ascii=False)+'\n')
   temp.rename(path);publish_json(assetpath,newassets);seen+=len(items);publish_json(receipt,dict(completed_at=stamp(),candidate_ids=[x['candidate_id'] for x in items],rows=len(items),baseline_counts=dict(counts),actions=dict(actions),issue_axes=dict(issues),new_unique_raw_checks=len(newassets),wall_seconds=time.monotonic()-t,cpu_seconds=time.process_time()-cpu));publish_json(out/'progress.json',dict(updated_at=stamp(),completed_rows=seen,completed_shards=number+1,unique_version_asset_checks=len(rawcache),peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
   if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>2*1024**3:raise MemoryError('Offline catalog exceeded2GiB RSS')
  for filename in ('collectable.jsonl','candidates.jsonl'):
   for line in (published/filename).open():
    chunk.append(json.loads(line))
    if len(chunk)==5000:flush(chunk,ordinal);ordinal+=1;chunk=[]
  if chunk:flush(chunk,ordinal)
  counts=collections.Counter();actions=collections.Counter();issues=collections.Counter();targets=set();pairs=set();views=set();inodes=set();assets=set();samples=[];samplegroups=set();eligible=0
  cohort=out/'graph_recovery_eligible.jsonl'
  if cohort.exists():raise FileExistsError('Preserve completed catalog; do not republish')
  with cohort.open('x') as stream:
   for f in sorted((out/'shards').glob('*.jsonl')):
    for line in f.open():
     x=json.loads(line);counts[x['baseline_collection_status']]+=1;actions[x['action']]+=1;issues.update(x['issue_axes']);assets.update(v['path'] for v in x['raw_assets'].values() if v.get('available'))
     if x['whole_target_reference_key']:targets.add(x['whole_target_reference_key']);pairs.add(x['declared_relation_reference_key']);views.update((x['holo_receptor_reference_key'],x['apo_receptor_reference_key']))
     for state in x['coordinate_assets'].values():
      if state['available']:inodes.add((state['device'],state['inode']))
     if x['approved_graph_recovery_eligible']:
      eligible+=1;stream.write(json.dumps(x,ensure_ascii=False)+'\n');group=(x['source'],x['site_occupancy_status'],x['holo_assembly'],len(x['declared_target_instances']))
      if len(samples)<20 and(group not in samplegroups or len(samples)<4):samples.append(x);samplegroups.add(group)
  if len(samples)<20:
   chosen={x['candidate_id'] for x in samples}
   for line in cohort.open():
    x=json.loads(line)
    if x['candidate_id'] not in chosen:samples.append(x);chosen.add(x['candidate_id'])
    if len(samples)==20:break
  publish_json(out/'recovery_selection.json',dict(frozen_at=stamp(),records=[dict(candidate_id=x['candidate_id'],latest_verified_assessment_ref=x['assessment_ref']) for x in samples],rule='Before new outcomes: source/site/assembly/target-instance-count diversity, first frozen rows to20. No outcome-based replacement.'))
  report=dict(completed_at=stamp(),baseline_counts=dict(counts),rows=sum(counts.values()),actions=dict(actions),overlapping_issue_axes=dict(issues),unique_available_version_assets=len(assets),unique_version_checks=len(rawcache),unique_coordinate_or_mapping_inodes=len(inodes),source_namespaced_resolved_whole_target_reference_keys=len(targets),source_namespaced_resolved_relation_reference_keys=len(pairs),source_namespaced_receptor_view_reference_keys=len(views),graph_policy_recovery_eligible=eligible,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,wall_seconds=time.monotonic()-start,scope='Existing170140+123766 only; excluded6094 retained in prior release. Current unique raw receipt/length and per-path derived-file availability, original coordinate audits reused. Identity digests index exact declared inputs; no cross-source/symmetry canonicalization, no new full-structure audit or chemical graph correctness assertion. No label change in catalog, no network/PT/GPU/production.')
  assert counts=={'可收录':170140,'候选待确认':123766};publish_json(out/'catalog_inventory.json',report);print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
