"""Compare all frozen-engineering outputs, preserving scientific differences."""
import argparse,collections,json,pathlib,time
from acquire_sources import publish_json,stamp

def read(p):return json.loads(p.read_text())
def scrub(x):
 if isinstance(x,dict):return {k:scrub(v) for k,v in x.items() if k not in ('completed_at','metadata','original_directory')}
 if isinstance(x,list):return [scrub(v) for v in x]
 return x
def axis(m,a):
 if not a['observed_coordinate_set']:return 'coordinate_pending'
 ambiguous=any('AMBIGUOUS' in s or 'CHAIN_GROUP_CORRESPONDENCE_UNRESOLVED' in s for s in a['annotations'] if s)
 if not m.get('chain_mapping') or a['relation_support']!='SUPPORTED' or ambiguous or not a.get('independent_experimental_pair'):return 'relation_or_mapping_pending'
 if a['site_occupancy_status']=='UNKNOWN':return 'mapped_site_apo_unknown'
 if a['site_occupancy_status']=='OCCUPIED':return 'occupied_cross_state'
 return 'mapped_site_apo_supported'
def collect(trial):
 records={}
 for p in sorted(trial.glob('batch-*/summary.json')):
  b=p.parent;assess={x['candidate_id']:x for x in read(b/'collection_assessment/assessment.json')['records']};audit={x['candidate_id']:x for x in read(b/'coordinate_audit.json')['records']}
  for row in read(p)['records']:
   cid=row['candidate_id'];folder=trial.parents[2]/row['directory'] if False else pathlib.Path(ARGS.root)/row['directory'];m=read(folder/'metadata.json');records[cid]=dict(folder=folder,metadata=m,assessment=assess[cid],audit=audit[cid],delivery_axis=axis(m,assess[cid]))
 return records

def main():
 global ARGS
 p=argparse.ArgumentParser();p.add_argument('--root',type=pathlib.Path,required=True);p.add_argument('--work',type=pathlib.Path,required=True);p.add_argument('--comparison',type=pathlib.Path,required=True);ARGS=a=p.parse_args();out=a.comparison
 names=['01_baseline','02_reuse','03_reuse','04_baseline'];allrecords={n:collect(out/n) for n in names};reference=allrecords[names[0]];differences=[];exact=collections.Counter();stored_differences=[];selection=read(a.work/'selection.json')['records'];sel={s['candidate_id']:s for s in selection}
 def diff(path,x,y):
  if type(x)!=type(y):return [path+':type']
  if isinstance(x,dict):
   if set(x)!=set(y):return [path+':keys:'+str(sorted(set(x)^set(y)))]
   return [z for k in x for z in diff(path+'.'+k,x[k],y[k])]
  if isinstance(x,list):
   if len(x)!=len(y):return [path+':length']
   return [z for i,(u,v) in enumerate(zip(x,y)) for z in diff(path+f'[{i}]',u,v)]
  return [] if x==y else [path+':value']
 for name in names[1:]:
  trial=allrecords[name]
  if set(trial)!=set(reference):raise ValueError('Different candidate population')
  for cid,b in reference.items():
   c=trial[cid]
   for field in ('metadata','assessment','audit','delivery_axis'):
    ds=diff(field,scrub(b[field]),scrub(c[field]))
    if ds:differences.append(dict(trial=name,candidate_id=cid,field=field,differences=ds[:15]))
   files=[p.name for p in b['folder'].iterdir() if p.is_file() and p.name!='metadata.json']
   if set(files)!={p.name for p in c['folder'].iterdir() if p.is_file() and p.name!='metadata.json'}:differences.append(dict(trial=name,candidate_id=cid,field='file_set'))
   for file in files:
    if (b['folder']/file).read_bytes()!=(c['folder']/file).read_bytes():differences.append(dict(trial=name,candidate_id=cid,field=file))
    else:exact[file]+=1
  if scrub(read(out/name/'existing_failures.json'))!=scrub(read(out/names[0]/'existing_failures.json')):differences.append(dict(trial=name,field='existing_failure_receipts'))
 for cid,b in reference.items():
  original=a.root/sel[cid]['metadata_ref'];m=read(original);ds=diff('metadata',scrub(m),scrub(b['metadata']))
  ap=original.parent.parent/'collection_assessment/assessment.json'
  if ap.exists():
   old=next(x for x in read(ap)['records'] if x['candidate_id']==cid);ds+=diff('assessment',scrub(old),scrub(b['assessment']))
  if ds:stored_differences.append(dict(candidate_id=cid,differences=ds[:20]))
 metrics={n:read(out/n/'metrics.json') for n in names};report=dict(checked_at=stamp(),native_requests=len(reference),frozen_requests=len(selection),existing_failure_records=8,all_four_trial_scientific_semantics_equal=not differences,differences=differences,byte_identical_files_across_three_comparisons=dict(exact),scientific_collection_counts=dict(collections.Counter(b['assessment']['collection_status'] for b in reference.values())),delivery_axis_counts=dict(collections.Counter(b['delivery_axis'] for b in reference.values())),comparison_to_original_stored_assessments=stored_differences,excluded_fields=['completed_at','metadata path','original_directory path'],scope='All metadata fields except declared execution fields, all audit/assessment scientific fields and all CIF/TSV/SDF/transform bytes compared across four trials. Original stored differences are reported, never normalized away or relabeled.',metrics_summary=[dict(trial=n,mode=m['mode'],wall_seconds=m['wall_seconds'],cpu_seconds=m['cpu_seconds'],peak_rss_bytes=m['peak_rss_bytes'],counts=m['counts'],io_delta=m['io_delta']) for n,m in metrics.items()])
 publish_json(out/'semantic_comparison.json',report);print(json.dumps({k:v for k,v in report.items() if k not in ('metrics_summary','byte_identical_files_across_three_comparisons')},ensure_ascii=False))

if __name__=='__main__':main()
