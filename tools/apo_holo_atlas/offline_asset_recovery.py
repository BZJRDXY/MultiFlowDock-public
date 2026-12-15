"""Wait for catalog, verify approved-policy representatives, publish offline delta."""
import argparse,collections,copy,csv,functools,json,os,pathlib,resource,subprocess,sys,time
from acquire_sources import publish_json,source_lock,stamp

def read(p):return json.loads(p.read_text())
@functools.lru_cache(maxsize=128)
def records(p):return {x['candidate_id']:x for x in read(p)['records']}

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=pathlib.Path,required=True);p.add_argument('--catalog',type=pathlib.Path,required=True);p.add_argument('--catalog-pid',type=int,required=True);p.add_argument('--release',type=pathlib.Path,required=True);a=p.parse_args();r,w,release=a.root,a.catalog,a.release;marker=r/'production/first4000_20261013_0230/continuation_control/stop_after_current_batch.requested';code=pathlib.Path(__file__).resolve().parent;start=time.monotonic()
 while not(w/'catalog_inventory.json').exists():
  q=pathlib.Path('/proc')/str(a.catalog_pid)/'cmdline'
  if not q.exists() or b'/offline_asset_catalog.py' not in q.read_bytes():raise RuntimeError('Catalog exited without completed receipt; preserve partial shards')
  assert marker.exists();time.sleep(15)
 with source_lock(w/'offline_recovery.lock'):
  inventory=read(w/'catalog_inventory.json');assert inventory['actions'].get('accepted_availability_or_association_gap',0)==0,'Accepted assets need specific gap repair before publishing a fully usable index'
  representative=w/'approved_graph_representatives20'
  if not(representative/'verified_graph_probe.json').exists():
   cmd=[sys.executable,str(code/'run_graph_algorithm_probe.py'),'--root',str(r),'--selection',str(w/'recovery_selection.json'),'--output',str(representative)]
   with (w/f'representatives_{os.getpid()}.log').open('xb') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
  proof=read(representative/'verified_graph_probe.json');assert proof['passed'] and proof['requests']==20
  # Explicit negative gates: no source status can be promoted if pair/site,
  # audit/availability or the approved ancillary-only signal is unresolved.
  def eligible(rec):return rec['collection_status']=='候选待确认' and rec['coordinate_status']=='PASS' and rec['relation_support']=='SUPPORTED' and rec.get('independent_experimental_pair') is True and rec['site_occupancy_status'] in ('SITE_APO_SUPPORTED','SITE_APO_WITH_ENVIRONMENT') and bool(rec.get('chemical_review_signals')) and all(s.startswith('CHEMISTRY:CCD_COORDINATE_STEREO_CONFLICT:') for s in rec['chemical_review_signals']) and not rec.get('definite_problems')
  first=next(x for x in read(representative/'assessment/assessment.json')['records']);negative=copy.deepcopy(first);negative['collection_status']='候选待确认';assert eligible(negative)
  for field,value in [('site_occupancy_status','UNKNOWN'),('site_occupancy_status','OCCUPIED'),('relation_support','UNKNOWN'),('coordinate_status','FAIL'),('independent_experimental_pair',False),('chemical_review_signals',['CHEMISTRY:CCD_ELEMENT_MISMATCH']),('definite_problems',['identity_conflict'])]:
   bad=copy.deepcopy(negative);bad[field]=value;assert not eligible(bad)
  batches=w/'graph_policy_delta_batches';batches.mkdir(exist_ok=True);overlays={};totals=collections.Counter();chunk=[];ordinal=0
  def flush(items,i):
   target=batches/f'{i:04d}.json'
   if target.exists():
    result=read(target);assert [x['candidate_id'] for x in result['records']]==[x['candidate_id'] for x in items]
   else:
    new=[]
    for x in items:
     old=records(r/x['assessment_ref'])[x['candidate_id']];assert eligible(old) and x['action']=='existing_cache_approved_graph_policy_recovery';assert all(s['available'] for s in x['raw_assets'].values()) and all(s['available'] for s in x['coordinate_assets'].values())
     rec=copy.deepcopy(old);rec['collection_status']='可收录';rec['ancillary_graph_algorithm_review']=True;rec['graph_review_scope']='Keep CCD/coordinate algorithm disagreement flag; native ligand CIF identity/coordinates passed independent audit. Chemical graph correctness is not asserted.';rec['assessment_revision']='native_coordinate_relation_with_graph_algorithm_flags_20261013'
     allowed={'collection_status','ancillary_graph_algorithm_review','graph_review_scope','assessment_revision'};assert {k:v for k,v in old.items() if k not in allowed}=={k:v for k,v in rec.items() if k not in allowed}
     new.append(rec)
    result=dict(completed_at=stamp(),policy='structure_relation_collection_v2_20261012',assessment_revision='native_coordinate_relation_with_graph_algorithm_flags_20261013',records=new,scope='Existing approved ancillary-only rule applied per record. Original cached coordinate/site/identity evidence and availability required. No atom/graph construction, original source fields preserved.');publish_json(target,result)
   for x in result['records']:overlays[x['candidate_id']]=str(target.relative_to(r));totals[x['source']]+=1
  for line in (w/'graph_recovery_eligible.jsonl').open():
   chunk.append(json.loads(line))
   if len(chunk)==200:flush(chunk,ordinal);ordinal+=1;chunk=[];publish_json(w/'recovery_progress.json',dict(updated_at=stamp(),recovered=len(overlays),completed_delta_batches=ordinal))
  if chunk:flush(chunk,ordinal)
  assert len(overlays)==inventory['graph_policy_recovery_eligible'];assert marker.exists();release.mkdir(exist_ok=False)
  original=r/'releases/stopped_existing_assets_20261014_1103';streams={s:(release/(n+'.partial')).open('x') for s,n in [('可收录','collectable.jsonl'),('候选待确认','candidates.jsonl')]};counts=collections.Counter();axes=collections.Counter();actions=collections.Counter();rawgroups={};science_summary={};sourcecounts=collections.Counter();seen=set();catalog_index=release/'asset_relation_index.jsonl.partial';csvfile=release/'asset_relation_index.csv.partial';fields=['candidate_id','source','collection_status','baseline_collection_status','action','holo_version_asset','apo_version_asset','holo_model','apo_model','holo_assembly','apo_assembly','declared_target_instances','whole_target_reference_key','declared_relation_reference_key','relation_support','site_occupancy_status','graph_status','metadata_ref','assessment_ref','audit_ref','issue_axes'];original_sources=(json.loads(line) for name in ('collectable.jsonl','candidates.jsonl') for line in (original/name).open())
  with catalog_index.open('x') as idx,csvfile.open('x',encoding='utf-8-sig',newline='') as cs:
   writer=csv.DictWriter(cs,fieldnames=fields);writer.writeheader()
   for shard in sorted((w/'shards').glob('*.jsonl')):
    for line in shard.open():
     cat=json.loads(line);x=next(original_sources);cid=cat['candidate_id'];assert cid==x['candidate_id'] and cid not in seen;seen.add(cid);status=x['collection_status'];cat['collection_status']=status
     if cid in overlays:
      status='可收录';cat['collection_status']=status;cat['assessment_ref']=overlays[cid];cat['action']='recovered_existing_cache_approved_graph_review';x['baseline_collection_status']=x['collection_status'];x['collection_status']=status;x['latest_verified_assessment_ref']=overlays[cid];x['ancillary_graph_algorithm_review']=True;x['graph_review_scope']='Observed relation accepted with retained CCD/coordinate algorithm review; chemical graph correctness not asserted.'
     x['offline_asset_catalog_ref']=str((release/'asset_relation_index.jsonl').relative_to(r));x['offline_catalog_candidate_id']=cid;streams[status].write(json.dumps(x,ensure_ascii=False)+'\n');idx.write(json.dumps(cat,ensure_ascii=False)+'\n');counts[status]+=1;sourcecounts[(status,x['source'])]+=1;actions[cat['action']]+=1;axes.update(cat['issue_axes'])
     row={k:cat.get(k) for k in fields};row.update(holo_version_asset=cat['raw_assets']['holo'].get('path'),apo_version_asset=cat['raw_assets']['apo'].get('path'),declared_target_instances=json.dumps(cat['declared_target_instances']),issue_axes=';'.join(cat['issue_axes']));writer.writerow(row)
     s=science_summary.setdefault(status,dict(candidates=0,entries=set(),versions=set(),targets=set(),pairs=set()));s['candidates']+=1;s['entries'].update(v['entry'] for v in cat['raw_assets'].values());s['versions'].update(v['path'] for v in cat['raw_assets'].values() if v.get('available'))
     if cat['whole_target_reference_key']:s['targets'].add(cat['whole_target_reference_key']);s['pairs'].add(cat['declared_relation_reference_key'])
     if status=='候选待确认' and cat['action']=='new_material_required_suspended':
      missing={v.get('path') or ('missing_revision:'+v['entry']) for v in cat['raw_assets'].values() if not v.get('available')}
      for dependency in missing:
       g=rawgroups.setdefault(dependency,dict(count=0,examples=[]));g['count']+=1
       if len(g['examples'])<3:g['examples'].append(cid)
  for s,f in streams.items():f.close()
  for name in ('collectable.jsonl','candidates.jsonl'): (release/(name+'.partial')).rename(release/name)
  catalog_index.rename(release/'asset_relation_index.jsonl');csvfile.rename(release/'asset_relation_index.csv');os.link(original/'rejected_relations.jsonl',release/'rejected_relations.jsonl');counts['明确不符合']=6094
  assert len(seen)==293906 and sum(counts.values())==300000 and counts['可收录']==170140+len(overlays) and counts['候选待确认']==123766-len(overlays)
  summary={status:dict(source_references=s['candidates'],distinct_entry_ids=len(s['entries']),available_version_assets=len(s['versions']),resolved_whole_target_reference_keys=len(s['targets']),resolved_relation_reference_keys=len(s['pairs'])) for status,s in science_summary.items()}
  publish_json(release/'missing_asset_groups.json',dict(groups=[dict(exact_dependency=k,affected_relations=v['count'],example_candidate_ids=v['examples']) for k,v in sorted(rawgroups.items(),key=lambda z:-z[1]['count'])],scope='Overlapping exact missing-version prerequisites; a relation can lack both assets. Finding an asset alone does not establish a correct pair or apo. All groups suspended, no downloads.'))
  report=dict(completed_at=stamp(),prior_release=str(original),catalog_ref=str((w/'catalog_inventory.json').relative_to(r)),source_requests=300000,working_population=293906,original_collection_counts={'可收录':170140,'候选待确认':123766,'明确不符合':6094},collection_counts=dict(counts),source_counts=[dict(status=k[0],source=k[1],count=v) for k,v in sourcecounts.items()],recovered_existing_candidates=len(overlays),recovery_by_source=dict(totals),actions=dict(actions),overlapping_issue_axes=dict(axes),identity_unit_counts_by_partition=summary,representative_new_native_replays=20,remaining_cached_coordinate_audits_reused=True,representative_receipt=str((representative/'verified_graph_probe.json').relative_to(r)),recovery_scope='Only existing20261013 approved ancillary CCD-stereo signal policy, per-record native audit, relation and site evidence. conflict_review and all other axes/coordinates retained. No new graph correctness claim.',schema_scope='Existing release collection records retained; asset_relation_index is an additional derived availability/identity-reference view, no PT/base schema migration. Identity digests denote exact source-namespaced declarations, not cross-source or symmetry canonical equivalence. Unique entries and version files are not independent samples.',population_increase=0,network_requests=0,production_stop_marker_preserved=marker.exists(),peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,wall_seconds_including_catalog_wait=time.monotonic()-start,rollback='Use prior immutable release; no original label or file overwritten.')
  publish_json(release/'inventory.json',report);publish_json(w/'offline_completion.json',dict(completed_at=stamp(),release=str(release),recovered=len(overlays),counts=dict(counts),all_shards_closed=True));print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
