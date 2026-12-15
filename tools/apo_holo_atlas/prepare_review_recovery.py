"""Derive disjoint review recovery queues, referencing original immutable cases."""
import argparse
import collections
import json
from pathlib import Path
from acquire_sources import publish_json, stamp


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--candidates',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    rows=json.loads(args.candidates.read_text())
    query,soft,not_unique=[],[],collections.Counter()
    original_manifests={}
    for row in rows:
        rec=row['record']
        if row['primary_blocker']=='chemical_review_only_with_supported_relation_and_apo' and all(
                signal.startswith('CHEMISTRY:CCD_COORDINATE_STEREO_CONFLICT:') for signal in rec['chemical_review_signals']):
            soft.append(row)
        if row['primary_blocker']!='chain_group_correspondence_unresolved':continue
        m=json.loads((args.root/row['metadata']).read_text());source=m['source_record'];link=source['link']
        holo_group=link.get('source_declared_holo_chain_instances',[])
        apo_group=link.get('source_chain_instances',[])
        query_instances=[ch for ch in holo_group if m['holo_assembly']['operators'][ch]['source_auth_asym_id']==source['query_auth_chain']]
        if len(query_instances)!=1 or len(apo_group)!=1:
            not_unique['source_query_or_single_apo_not_unique']+=1;continue
        path=args.root/row['assessment'];batch=path.parents[1];run=path.parents[3]
        manifest=run/'queue'/(batch.name+'.json')
        if str(manifest) not in original_manifests:
            original_manifests[str(manifest)]={c['candidate_id']:c for c in json.loads(manifest.read_text())['candidates']}
        candidate=dict(original_manifests[str(manifest)][rec['candidate_id']],recover_source_query_chain_only=True)
        key=(m['holo_asset'],m['apo_asset'],source['annotation']['system_biounit_id'],link['source_biounit_id'],
             m['holo_assembly']['model'],m['apo_assembly']['model'],query_instances[0],apo_group[0])
        query.append(dict(candidate=candidate,baseline=rec,group_key=list(key),source_kind=row['source_kind']))
    query.sort(key=lambda r:tuple(r['group_key'])+(r['candidate']['candidate_id'],))
    (args.output/'queue').mkdir()
    batches=[]
    for i in range(0,len(query),10):
        group=query[i:i+10];name=f'recover-{i//10:05d}';path=args.output/'queue'/(name+'.json')
        publish_json(path,dict(candidates=[r['candidate'] for r in group],recovery_only=True,
            protocol='source_declared_query_chain_local_20261013',baseline=[r['baseline'] for r in group]))
        batches.append(dict(name=name,source='AHoJ-DB',count=len(group),manifest=str(path)))
    publish_json(args.output/'queue_inventory.json',dict(created_at=stamp(),request_count=len(query),batches=batches,
        recovery_only=True,protocol='source_declared_query_chain_local_20261013',
        science_scope='Keep full original holo/apo/ligand assets; recover only uniquely source-declared query-chain correspondence. Unmapped contact chains keep apo UNKNOWN.',
        same_group_cache_identity='Source asset/revision, model, assembly and query/apo instance, with all original relation IDs retained'))
    publish_json(args.output/'baseline_index.json',query)
    publish_json(args.output/'graph_flag_only.json',soft)
    # Representatives span source holo entries and repeated versus distinct asset groups.
    bins=collections.defaultdict(list)
    for item in query:bins[(item['candidate']['holo_entry'],item['source_kind'])].append(item)
    smoke=[]
    while len(smoke)<20:
        remaining=[items for _,items in sorted(bins.items()) if items]
        if not remaining:break
        for items in remaining:
            if len(smoke)==20:break
            smoke.append(items.pop(0))
    smoke_root=args.output/'validation20'
    (smoke_root/'queue').mkdir(parents=True)
    micro=[]
    for i in range(0,len(smoke),10):
        group=smoke[i:i+10];name=f'validate-{i//10:03d}';path=smoke_root/'queue'/(name+'.json')
        publish_json(path,dict(candidates=[r['candidate'] for r in group],baseline=[r['baseline'] for r in group]))
        micro.append(dict(name=name,source='AHoJ-DB',count=len(group),manifest=str(path)))
    publish_json(smoke_root/'queue_inventory.json',dict(request_count=len(smoke),batches=micro,engineering_only=True))
    summary=dict(prepared_at=stamp(),query_local_requests=len(query),distinct_query_mapping_groups=len(set(tuple(x['group_key']) for x in query)),
        graph_algorithm_only_relations=len(soft),excluded_not_unique=dict(not_unique),validation_requests=len(smoke),
        source_kind_counts=dict(collections.Counter(x['source_kind'] for x in query)),
        scope='Recovery output separate from formal production; unique candidate ID merge needed for corrected totals; no original artifact overwrite')
    publish_json(args.output/'preparation.json',summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
