"""Cheap existing-index projections and affected relations; never open a CIF."""
import argparse,collections,json,pathlib,re,time
import pyarrow.parquet as pq
from acquire_sources import publish_json,stamp

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=pathlib.Path,required=True);p.add_argument('--work',type=pathlib.Path,required=True);a=p.parse_args();r,w=a.root,a.work;start=time.monotonic();release=r/'releases/stopped_existing_assets_20261014_1103';assets={};failures={}
 for file in ('collectable.jsonl','candidates.jsonl','rejected_relations.jsonl'):
  for line in (release/file).open():
   x=json.loads(line)
   for asset in set(p for p in x['raw_source_asset_refs'].values() if p):
    v=assets.setdefault(asset,dict(counts=collections.Counter(),source=collections.Counter(),examples=[]));v['counts'][x['collection_status']]+=1;v['source'][x['source']]+=1
    if len(v['examples'])<2:v['examples'].append(x['candidate_id'])
   if not x['coordinate_evidence']['existing_audit_and_file_presence_supported']:
    error=x.get('error') or 'No existing supported coordinate set';v=failures.setdefault(error,dict(counts=collections.Counter(),source=collections.Counter(),examples=[]));v['counts'][x['collection_status']]+=1;v['source'][x['source']]+=1
    if len(v['examples'])<2:v['examples'].append(x['candidate_id'])
 def summary(data,key):return [dict(**{key:k},affected_unique_relations=sum(v['counts'].values()),collection_counts=dict(v['counts']),source_counts=dict(v['source']),example_candidate_ids=v['examples']) for k,v in sorted(data.items(),key=lambda kv:(-sum(kv[1]['counts'].values()),kv[0]))]
 publish_json(w/'beneficiary_groups.json',dict(completed_at=stamp(),asset_groups=summary(assets,'version_asset'),failure_groups=summary(failures,'first_blocking_error'),scope='Existing delivery indices only. Asset role duplicates within one relation collapsed, scientific relationships not merged. Fixing a first blocking asset can affect these relations but does not guarantee downstream success or confirmed apo. No asset acquisition or source metadata re-audit.'))
 # Reuse yesterday's compact, source-validated sorted key file. Only project
 # version assets and per-holo declared target references, not atom/model keys.
 revisions={x['entry_pdb_id']:(x['source_mmcif_major_revision'],x['source_mmcif_minor_revision']) for x in pq.read_table(r/'sources/PLINDER/2026-09/index/entry_sources.parquet').to_pylist()}
 plan=json.loads((r/'work/pilot_new_snapshot_plan_merged_20261012.json').read_text());overrides={x['entry']:tuple(x['validation_revision']) for x in plan['assets']}
 path=r/'work/inventory_source_workload_20261014_1015/results/full_source_identity_keys.sorted.tsv';entries=set();source_entries=collections.defaultdict(set);previous=None;current=collections.defaultdict(set);target_counts=collections.Counter();rows=0
 def flush():
  for src,keys in current.items():target_counts[src]+=len(keys)
 with path.open() as f:
  for line in f:
   h,ap,src,namespace,release_id,hchain,achain,lig,chem,receptor=line.rstrip('\n').split('\t');rows+=1
   if h!=previous:
    flush();current.clear();previous=h
   entries.update((h,ap));source_entries[src].update((h,ap));current[src].add((namespace,release_id,hchain,lig))
 flush();available={e:overrides.get(e,revisions.get(e)) for e in entries};known={e:v for e,v in available.items() if v is not None and None not in v};unknown=sorted(set(entries)-set(known))
 publish_json(w/'full_source_dependency_projection.json',dict(completed_at=stamp(),existing_compact_index_rows=rows,distinct_entry_ids=len(entries),resolvable_declared_version_asset_keys=len(known),missing_revision_entries=len(unknown),missing_revision_examples=unknown[:20],source_entry_counts={k:len(v) for k,v in source_entries.items()},source_declared_holo_chain_target_reference_groups=dict(target_counts),input=str(path),wall_seconds=time.monotonic()-start,scope='Projection from existing full-source reference index plus original entry_sources and explicit validation snapshot plan. Version keys are planned dependency references, not availability verification or new downloads. Source namespaces preserved. Model/assembly operations/altloc/full connected target identity require actual resolution: declared reference group counts are not certified fine task counts, independent samples or a speed prediction. No CIF read/parse or relabeling.'))
 print(json.dumps(dict(rows=rows,version_asset_references=len(known),missing_revision_entries=len(unknown),declared_target_groups=dict(target_counts),asset_groups=len(assets),first_failure_groups=len(failures),wall_seconds=time.monotonic()-start)))

if __name__=='__main__':main()
