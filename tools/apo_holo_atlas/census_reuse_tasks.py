"""Bounded metadata-only census and frozen existing-request engineering selection."""
import argparse,collections,json,pathlib,sqlite3,time,resource
from acquire_sources import publish_json,stamp

def encode(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False)
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=pathlib.Path,required=True);p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();r,w=a.root,a.work
 release=r/'releases/stopped_existing_assets_20261014_1103';w.mkdir(exist_ok=False);db=sqlite3.connect(w/'task_keys.sqlite');db.execute('pragma journal_mode=OFF');db.execute('pragma synchronous=OFF')
 db.execute('create table tasks(kind text,key text,calls integer, primary key(kind,key))');db.execute('create table links(cid text primary key, source text,status text,chem text,metadata text,native integer,size integer,holo text,apo text,error text,assembly_key text,target_key text)')
 counts=collections.Counter();batchroles=collections.defaultdict(list);sourcepaths=collections.Counter();n=0;start=time.monotonic()
 def task(kind,key,calls=1):db.execute('insert into tasks values(?,?,?) on conflict(kind,key) do update set calls=calls+excluded.calls',(kind,encode(key),calls))
 for filename in ('collectable.jsonl','candidates.jsonl','rejected_relations.jsonl'):
  for line in (release/filename).open():
   x=json.loads(line);m=json.loads((r/x['metadata_ref']).read_text());sr=m['source_record'];ann=sr.get('annotation',{});native=x['coordinate_evidence']['existing_audit_and_file_presence_supported'];n+=1;counts['requests']+=1;counts['native_requests']+=native
   ha,aa=m.get('holo_asset'),m.get('apo_asset');hkey=akey=tkey=None
   if ha and aa:
    for path in (ha,aa):task('raw_versioned_asset',path);sourcepaths[path]+=1
    counts['successful_prepare_source_block_calls_inferred']+=2*(x['source']=='AHoJ-DB')
    counts['successful_extract_source_block_calls_inferred']+=2
   for role,asset in [('holo',ha),('apo',aa)]:
    assembly=m.get(role+'_assembly');
    if not assembly:continue
    requested=(ann.get('ligand_protein_chains_asym_id') or ann.get('system_protein_chains_asym_id',[]))+ann.get('ligand_instance_chains',[]) if role=='holo' else sr['link'].get('source_chain_instances',[sr['link']['source_chain_instance']])
    k=[asset,assembly['model'],assembly['assembly_id'],sorted(set(requested)),assembly['operators'],'assembly complete selected/context12A frozen algorithm']
    task('assembly_requested_view',k);counts['assembly_calls_inferred']+=1
    if role=='holo':hkey=encode(k)
    else:akey=encode(k)
   if ha and m.get('holo_assembly'):
    asm=m['holo_assembly'];lig=ann.get('ligand_instance_chains',[]);ops={c:asm['operators'][c] for c in lig};ccd=ann.get('ligand_ccd_code');k=[ha,asm['model'],asm['assembly_id'],lig,ops,m.get('ligand_altloc'),'whole declared target conformer occupancy/residue algorithm']
    task('whole_observed_target',k);tkey=encode(k);task('chemistry_sdf_attempt',[k,ccd,m.get('chemistry',{}).get('ccd_asset') if m.get('chemistry') else None,'frozen CCD graph/stereo']);counts['sdf_attempts_inferred']+=1
   for cm in m.get('chain_mapping',[]):
    h=m['holo_assembly']['operators'][cm['holo_chain']];ap=m['apo_assembly']['operators'][cm['apo_chain']]
    task('chain_sequence_alignment',[ha,m['holo_assembly']['model'],h['source_asym_id'],aa,m['apo_assembly']['model'],ap['source_asym_id'],'deposited entity_poly_seq frozen alignment'])
    counts['completed_sequence_maps_inferred']+=1
   if native:
    task('site_assessment_dependency',[hkey,akey,tkey,m.get('chain_mapping'),sr.get('apo_chain_role_annotations'),m.get('mapped_site_nonwater_contacts'),'collection v2 thresholds/identity metadata/occupancy proof'])
    counts['coordinate_site_calls_inferred']+=1
   # Native audits have an existing maxsize=2 raw(path,model) LRU, reset each microbatch.
   if ha and aa and m.get('holo_assembly'):
    roles=[(ha,m['holo_assembly']['model']),(aa,m['apo_assembly']['model']),(ha,m['holo_assembly']['model'])]
    if x['coordinate_assets']['environment.cif']['bytes']:roles.append(roles[0])
    folder=pathlib.Path(x['metadata_ref']).parent;batchroles[str(folder.parent)].append((folder.name,roles))
   if m.get('error'):task('existing_failure_reason',[m['error'],sr.get('holo_revision'),sr.get('apo_revision'),sr['holo_entry'],sr['apo_entry']])
   size=sum(x['coordinate_assets'][f]['bytes'] for f in ('apo_protein.cif','holo_protein.cif','ligand_observed.cif'))
   db.execute('insert into links values(?,?,?,?,?,?,?,?,?,?,?,?)',(x['candidate_id'],x['source'],x['collection_status'],x['target_kind'],x['metadata_ref'],int(native),size,ha,aa,m.get('error'),hkey,tkey))
   if n%10000==0:db.commit();publish_json(w/'census_progress.json',dict(rows=n,updated_at=stamp(),wall_seconds=time.monotonic()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
 auditmiss=0;auditcalls=0
 for values in batchroles.values():
  cache=[]
  for folder,roles in sorted(values):
   for k in roles:
    auditcalls+=1
    if k in cache:cache.remove(k)
    else:auditmiss+=1
    cache.append(k);cache=cache[-2:]
 counts['audit_raw_lookup_calls_inferred']=auditcalls;counts['audit_raw_parse_misses_LRU2_inferred']=auditmiss;db.commit()
 table=[dict(step=kind,logical_calls=calls,independent_keys=unique,repeat_factor=calls/unique) for kind,unique,calls in db.execute('select kind,count(*),sum(calls) from tasks group by kind')]
 recipes=collections.Counter()
 for f in (r/'production').glob('*/execution_config.json'):recipes[json.loads(f.read_text())['code']]+=1
 publish_json(w/'task_census.json',dict(completed_at=stamp(),requests=n,counts=dict(counts),tasks=table,recipe_run_counts=dict(recipes),raw_reference_sizes_stat_only=sum((r/p).stat().st_size*v for p,v in sourcepaths.items()),scope='Metadata-derived calls on reached successful paths and independent dependency keys. Failed early branches and exact timing require instrumentation; not historical invocation telemetry or cross-source canonical equivalence.',wall_seconds=time.monotonic()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
 # Select inputs by source, reuse and scale; retain all 14 existing boundary examples.
 selected={};groups=collections.defaultdict(list)
 def add(row,group):
  if row is None:return
  cid,source,status,chem,meta,native,size,holo,apo,error,assembly,target=row
  if cid not in selected:selected[cid]=dict(candidate_id=cid,source=source,metadata_ref=meta,original_collection_status=status,native=bool(native),export_bytes=size,groups=[])
  if group not in selected[cid]['groups']:selected[cid]['groups'].append(group)
 base='select * from links '
 for c in json.loads((release/'representative_selection.json').read_text())['selected']:add(db.execute(base+'where cid=?',(c['candidate_id'],)).fetchone(),'existing_boundary_'+c['group'])
 for source in ('AHoJ-DB','PLINDER'):
  for column in ('assembly_key','target_key'):
   high=db.execute(f'select {column},count(*) n from links where source=? and native=1 and {column} is not null and size<2500000 group by {column} order by n desc,{column} limit 2',(source,)).fetchall()
   for key,total in high:
    for row in db.execute(base+f'where source=? and {column}=? order by cid limit 8',(source,key)):add(row,source+'_high_'+column)
   low=db.execute(f'select {column} from links where source=? and native=1 and {column} is not null and size<2500000 group by {column} having count(*)=1 order by {column} limit 8',(source,)).fetchall()
   for key, in low:add(db.execute(base+f'where source=? and {column}=?',(source,key)).fetchone(),source+'_low_'+column)
  for row in db.execute(base+'where source=? and native=1 and size>=2500000 and size<12000000 order by size desc,cid limit 6',(source,)):add(row,source+'_large')
  for row in db.execute(base+'where source=? and native=0 and error is not null order by error,cid limit 4',(source,)):add(row,source+'_existing_failure')
 if len(selected)>256:raise ValueError('Selection budget exceeded')
 publish_json(w/'selection.json',dict(frozen_at=stamp(),requests=len(selected),records=list(selected.values()),rule='Fixed metadata input source/high-low exact view+target reuse/size and existing boundary examples; chosen before new outcomes; max256 distinct existing requests. Original failures validated separately without network.'))
 manifests=[]
 for j in range(0,len(selected),10):
  chunk=list(selected.values())[j:j+10];records=[]
  for x in chunk:
   m=json.loads((r/x['metadata_ref']).read_text());records.append(m['source_record'])
  f=w/f'manifest-{j//10:03d}.json';publish_json(f,dict(candidates=records));manifests.append(str(f))
 publish_json(w/'manifests.json',dict(manifests=manifests));print(encode(dict(requests=n,selected=len(selected),tasks=table)),flush=True)

if __name__=='__main__':main()
