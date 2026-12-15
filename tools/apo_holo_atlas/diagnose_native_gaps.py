"""Shared native-fact audit for the bounded SEQRES/author-instance gap cohort.

Outputs explain unresolved evidence; they never repair sequences, guess a
target, change a relation label, or export invented coordinates.
"""
import collections
import json
import os
from pathlib import Path
import resource
import sys
import time
import requests
import extract_pilot as ex
from existing_evidence_runtime import OfflineRuntime


def read(p):return json.loads(Path(p).read_text())


def main():
    root, work = map(Path,sys.argv[1:]);start=time.monotonic();cpu=time.process_time()
    cohort=read(work/'native_gap_selection.json')['records']
    assert len(cohort)<=240
    runtime=OfflineRuntime(root);facts={};records=[];groups=collections.Counter()
    def native(raw,session):
        p=root/raw['path'];s=p.stat();key=(raw['path'],tuple(raw['revision']),s.st_ino,s.st_size,s.st_mtime_ns)
        if key in facts:return facts[key]
        if s.st_size>12*1024**2:raise ValueError('Bounded raw-size gate; remains unknown')
        major,minor=raw['revision'];b,_=ex.source_block(root,raw['entry'],dict(source_mmcif_major_revision=major,source_mmcif_minor_revision=minor),session)
        asym=b.get_mmcif_category('_struct_asym.');entity=dict(zip(asym['id'],asym['entity_id']))
        poly=b.get_mmcif_category('_entity_poly.');kind=dict(zip(poly.get('entity_id',[]),poly.get('type',[])))
        sq=b.get_mmcif_category('_entity_poly_seq.');seq=collections.defaultdict(lambda:collections.defaultdict(set))
        for e,n,m in zip(sq.get('entity_id',[]),sq.get('num',[]),sq.get('mon_id',[])):seq[e][n].add(m)
        chains={c:dict(entity=e,polymer_type=kind.get(e),sequence_positions=len(seq[e]),microheterogeneous_positions={n:sorted(v) for n,v in seq[e].items() if len(v)>1})for c,e in entity.items()}
        # Only scalar identity columns, not a second full coordinate parser.
        tags=['_atom_site.label_asym_id','_atom_site.auth_asym_id','_atom_site.auth_seq_id','_atom_site.label_comp_id','_atom_site.pdbx_PDB_model_num','_atom_site.pdbx_PDB_ins_code']
        observed=collections.defaultdict(set);models=set()
        first_model=None
        for row in b.find(tags):
            c,a,n,m,model,ins=map(str,row);models.add(model)
            if first_model is None:first_model=model
            if model!=first_model:continue
            observed[(a,n+(ins if ins not in ('?','.') else ''))].add((c,m,model))
        value=dict(chains=chains,observed=observed,models=sorted(models));facts[key]=value;runtime.guard();return value
    with requests.Session() as session:
        for x in cohort:
            old=read(root/x['metadata_ref']);sr=old['source_record'];d=dict(candidate_id=x['candidate_id'],input_error=x['error'],collection_status_unchanged=True)
            try:
                hf=native(x['raw']['holo'],session);af=native(x['raw']['apo'],session)
                if 'SEQRES' in x['error']:
                    ann=sr['annotation'];link=sr['link'];hcs=ann.get('ligand_protein_chains_asym_id')or ann['system_protein_chains_asym_id'];acs=link.get('source_chain_instances')or[link['source_chain_instance']]
                    evidence={role:{c:ff['chains'].get(c.split('.',1)[1])for c in cc}for role,cc,ff in [('holo',hcs,hf),('apo',acs,af)]}
                    d['native_chain_sequence_evidence']=evidence
                    values=[v for sides in evidence.values() for v in sides.values()]
                    d['reason']='DEPOSITED_SEQUENCE_MICROHETEROGENEITY' if any(v and v['microheterogeneous_positions']for v in values)else'DEPOSITED_SEQUENCE_ABSENT_OR_OTHER_UNRESOLVED_CHAIN'
                else:
                    query=(str(sr['query_auth_chain']),str(sr['query_auth_residue']));obs=hf['observed'].get(query,set())
                    matching={c for c,comp,model in obs if comp==sr['query_ccd']}
                    reason='SOURCE_TARGET_NOT_PRESENT_AT_DECLARED_AUTHOR_SITE' if not obs else ('SOURCE_TARGET_COMPONENT_DISAGREES' if not matching else ('SOURCE_TARGET_INSTANCE_AMBIGUOUS' if len(matching)>1 else 'NEEDS_EXACT_EXTRACTOR_RECONCILIATION'))
                    d.update(query=dict(author=query[0],auth_seq=query[1],source_ccd=sr['query_ccd']),native_residues_at_author_site=sorted(obs),matching_chain_instances=sorted(matching),reason=reason)
            except Exception as e:
                d.update(reason='ENGINEERING_FAILURE_RETAINED',failure=type(e).__name__+':'+str(e))
            groups[d['reason']]+=1;records.append(d)
    out=dict(records=records,reason_counts=dict(groups),native_relation_audits=len(records),shared_version_asset_facts=len(facts),runtime_counts=dict(runtime.counts),cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        scientific_updates=0,scope='Native identity/SEQRES facts only. Per-relation source queries retained. No missing monomer repair, target renaming, occupied/UNKNOWN upgrade or new scientific rule.')
    with (work/'native_gap_diagnosis.json').open('x') as f:json.dump(out,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in out.items() if k!='records'}),flush=True)


if __name__=='__main__':main()
