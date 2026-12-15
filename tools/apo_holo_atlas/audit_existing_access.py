"""Bounded metadata/access audit of an immutable Atlas release; no coordinate parse."""
import argparse
import collections
import csv
import functools
import hashlib
import heapq
import json
import os
from pathlib import Path
import resource
import time


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def write(p, v):
    with Path(p).open('x', encoding='utf-8') as f:
        json.dump(v, f, ensure_ascii=False, indent=2)


def resolve(root, row):
    """Resolve existing references only; no scientific status is newly inferred."""
    root = Path(root)
    m = read(root / row['metadata_ref'])
    a = next(x for x in read(root / row['assessment_ref'])['records'] if x['candidate_id'] == row['candidate_id'])
    assert m['candidate_id'] == a['candidate_id'] == row['candidate_id']
    sr = m['source_record']; ann = sr.get('annotation', {})
    folder = Path(row['metadata_ref']).parent
    assets = {n: str(folder / n) for n in ('apo_protein.cif', 'holo_protein.cif', 'ligand_observed.cif', 'residue_mapping.tsv', 'environment.cif', 'ligand_bound.sdf') if (root / folder / n).is_file()}
    return dict(candidate_id=row['candidate_id'], source=row['source'], collection_status=row['collection_status'],
        source_scoped_target_key=row['whole_target_reference_key'], source_scoped_pair_key=row['declared_relation_reference_key'],
        raw={k:dict(path=m.get(k+'_asset'), revision=sr.get(k+'_revision'), assembly=m.get(k+'_assembly')) for k in ('holo','apo')},
        observed_assets=assets, receptor_scope=m.get('receptor_scope'), chain_mapping=m.get('chain_mapping'),
        declared_target_instances=ann.get('ligand_instance_chains'), declared_target_ccd=ann.get('ligand_ccd_code'),
        source_target_annotations=ann,
        chemistry=m.get('chemistry'), source_scope=sr.get('scope'),
        coordinate_contract=m.get('coordinate_contract'), environment_export_scope=m.get('environment_export_scope'),
        flags=dict(covalent_declaration=ann.get('ligand_is_covalent'), ion_declaration=ann.get('ligand_is_ion'),
            graph_status=a.get('graph_status'), chemical_signals=a.get('chemical_review_signals'),
            missing_site=a.get('site_mapping_evidence'), environment=a.get('mapped_site_environment'),
            occupancy_connection_evidence=a.get('occupancy_connection_evidence'),
            occupancy_status=a.get('site_occupancy_status'), identity_annotations=a.get('protein_identity_annotations')),
        evidence={k:row[k] for k in ('metadata_ref','assessment_ref','audit_ref')},
        caution='Source-scoped declarations, not global unique samples. Full connected identity is not inferred from CCD/class; deposited evidence and unresolved flags retain their original scope.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--release',type=Path,required=True)
    p.add_argument('--grouping',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--candidate-id');a=p.parse_args();start=time.monotonic();cpu=time.process_time()
    if a.candidate_id:
        with (a.release/'asset_relation_index.csv').open(encoding='utf-8-sig',newline='') as f:
            row=next(x for x in csv.DictReader(f) if x['candidate_id']==a.candidate_id)
        print(json.dumps(resolve(a.root,row),ensure_ascii=False,indent=2));return
    a.output.mkdir(exist_ok=False)
    counts=collections.Counter();unknown={};sample=[];missing=collections.Counter();examples=[];seen=set();refpaths=set()
    with (a.release/'asset_relation_index.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            cid=row['candidate_id'];assert cid not in seen;seen.add(cid);counts[row['collection_status']]+=1
            if row['collection_status']=='候选待确认':unknown[cid]=row
            if row['collection_status']!='可收录':continue
            rank=int(hashlib.sha256(cid.encode()).hexdigest(),16)
            item=(-rank,cid,row)
            if len(sample)<64:heapq.heappush(sample,item)
            elif item>sample[0]:heapq.heapreplace(sample,item)
            folder=Path(row['metadata_ref']).parent
            paths={k:row[k] for k in ('metadata_ref','assessment_ref','audit_ref')}
            paths.update({n:str(folder/n) for n in ('apo_protein.cif','holo_protein.cif','ligand_observed.cif','residue_mapping.tsv')})
            for k,path in paths.items():
                if path in refpaths:continue
                refpaths.add(path)
                if not (a.root/path).is_file():
                    missing[k]+=1
                    if len(examples)<16:examples.append([cid,k,path])
    sampled=[resolve(a.root,x[2]) for x in sorted(sample,reverse=True)]
    write(a.output/'access_audit.json',dict(counts=dict(counts),unique_working_ids=len(seen),unique_reference_paths_checked=len(refpaths),missing=dict(missing),missing_examples=examples,
        sample_count=len(sampled),sample_method='64 smallest SHA256 candidate IDs; fixed before metadata reading',
        per_relation_resolution='audit_existing_access.py --root ROOT --release RELEASE --candidate-id ID',
        scope='All accepted access-reference file presence; existing published audits reused. Detailed semantic fields inspected on fixed64 only; no CIF/hash/chemical re-audit.'))
    write(a.output/'access_examples64.json',sampled)
    axes=collections.defaultdict(lambda:dict(count=0,tasks=set(),holo=set(),scope=collections.Counter(),ccd=set(),examples=[]))
    shortlist=collections.defaultdict(list);used=set()
    if a.grouping:
        with (a.grouping/'relations.jsonl').open() as f:
            for line in f:
                x=json.loads(line);cid=x['candidate_id']
                if cid not in unknown:continue
                used.add(cid)
                # Overlay already recovered a subset. Old issue flags are historical;
                # current CSV status/refs are recorded, never silently relabelled.
                current=unknown[cid];x['current_refs']={k:current[k] for k in ('metadata_ref','assessment_ref','audit_ref')}
                x['prior_grouping_refs_unchanged']=x['metadata_ref']==current['metadata_ref']
                for axis in x['flags']+(['error:'+x['error']] if x['error'] else []):
                    t=axes[axis];t['count']+=1;t['tasks'].add(x['task_key']);t['holo'].add(x['holo_task_key']);t['scope'][str(x.get('scope'))]+=1;t['ccd'].add(str(x['target_ccd']))
                    if len(t['examples'])<6:t['examples'].append(cid)
                if x['error'] or (x['flags']==['chemical_algorithm_only']):shortlist[x['error'] or 'chemical_algorithm_only'].append(x)
    report=[]
    for k,v in axes.items():report.append(dict(axis=k,relations=v['count'],exact_original_dependency_keys=len(v['tasks']),source_scoped_holo_target_groups=len(v['holo']),source_scopes=dict(v['scope']),ccd_count=len(v['ccd']),example_ids=v['examples']))
    write(a.output/'priority_axes.json',dict(rows=sorted(report,key=lambda x:-x['relations']),current_unknown=len(unknown),with_existing_material_grouping=len(used),not_in_existing_material_grouping=len(set(unknown)-used),
        axes_overlap=True,scope='Current candidate ID membership; inherited grouping flags remain historical on changed refs. Exact dependency keys are source-scoped declared contracts, not proven shared repair.'))
    for key,rows in shortlist.items():
        name=hashlib.sha256(key.encode()).hexdigest()[:12]
        write(a.output/('shortlist_'+name+'.json'),dict(error=key,records=rows))
    write(a.output/'completion.json',dict(cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,affinity=sorted(os.sched_getaffinity(0)),no_native_replay=True,shortlists={k:len(v) for k,v in shortlist.items()}))
    print(json.dumps(read(a.output/'completion.json'),ensure_ascii=False))


if __name__=='__main__':main()
