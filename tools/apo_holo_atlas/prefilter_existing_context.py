"""Shared native sequence/DBREF prefilter; final coordinates/site still require audit."""
import argparse
import collections
import functools
import hashlib
import json
import resource
import time
from pathlib import Path
import requests
import extract_pilot as ex
from acquire_sources import publish_json, source_lock, stamp
from diagnose_ahoj_percent100 import references
from existing_evidence_runtime import OfflineRuntime


def read(p):return json.loads(p.read_text(encoding='utf-8'))


@functools.lru_cache(maxsize=64)
def assessments(p):return {x['candidate_id']:x for x in read(p)['records']}


class SequenceBlock:
    def __init__(self,seq):self.seq=seq
    def get_mmcif_category(self,name):
        assert name=='_entity_poly_seq.'
        return dict(entity_id=['seq']*len(self.seq[0]),num=[str(x) for x in self.seq[0]],mon_id=self.seq[1])


def mapping(apo,holo):
    return ex.map_sequence(SequenceBlock(apo['seq']),[{'label_entity_id':'seq'}],SequenceBlock(holo['seq']),[{'label_entity_id':'seq'}])[0]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--previous',type=Path);p.add_argument('--cpu-seconds',type=float,required=True);p.add_argument('--sequence-cache',type=Path);a=p.parse_args()
    out=a.work/'context_prefilter';out.mkdir(exist_ok=True);(out/'shards').mkdir(exist_ok=True)
    source=a.previous or a.work
    cohort=read(source/'dbref_context_cohort.json')['records'];runtime=OfflineRuntime(a.root,sequence_cache=a.sequence_cache);cache=collections.OrderedDict();stats=collections.Counter();counts=collections.Counter();start=time.monotonic();cpu=time.process_time();decisions={};alignments={};asset_states={};task_references=collections.Counter()
    def taskkey(x,m,original):
        sr=m['source_record'];link=sr['link'];ha,aa=m['holo_assembly'],m['apo_assembly']
        states=[]
        for role in ('holo','apo'):
            path=x['raw'][role]['path']
            if path not in asset_states:
                s=(a.root/path).stat();asset_states[path]=[path,x['raw'][role]['revision'],s.st_ino,s.st_size,s.st_mtime_ns]
            states.append(asset_states[path])
        hc=link['source_declared_holo_chain_instances'];ac=link['source_chain_instances']
        roles=sorted(c for c,r in sr['apo_chain_role_annotations'].items() if r.get('chain_is_ligand_like') is False and r.get('chain_receptor_type')=='protein')
        value=[states,ha['model'],aa['model'],ha['assembly_id'],aa['assembly_id'],[(c,ha['operators'][c]) for c in hc],[(c,aa['operators'][c]) for c in ac],sr['query_auth_chain'],hc,ac,roles,sorted(original['site_mapping_evidence']['missing_contact_residues'])]
        return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    def facts(raw,model,session):
        f=a.root/raw['path'];s=f.stat();key=(str(f),s.st_ino,s.st_size,s.st_mtime_ns,model)
        if key in cache:
            stats['native_metadata_cache_hits']+=1;value=cache.pop(key);cache[key]=value;return value
        if s.st_size>12*1024**2:raise ValueError('BOUNDED_LARGE_ASSET_DEFERRED')
        major,minor=raw['revision'];b,_=ex.source_block(a.root,raw['entry'],dict(source_mmcif_major_revision=major,source_mmcif_minor_revision=minor),session)
        tags=set(b.find_mmcif_category('_atom_site.').tags);columns=['_atom_site.label_asym_id','_atom_site.auth_asym_id'];hasmodel='_atom_site.pdbx_PDB_model_num' in tags
        if hasmodel:columns.append('_atom_site.pdbx_PDB_model_num')
        authors=collections.defaultdict(set)
        for row in b.find(columns):
            if (row[2] if hasmodel else '1')==model:authors[row[0]].add(row[1])
        asym=b.get_mmcif_category('_struct_asym.');entities=dict(zip(asym['id'],asym['entity_id']));poly=b.get_mmcif_category('_entity_poly.');protein={e for e,t in zip(poly.get('entity_id',[]),poly.get('type',[])) if t and t.startswith('polypeptide')};seqs={};result={}
        for chain,auth in authors.items():
            if len(auth)!=1 or chain not in entities:continue
            eid=entities[chain]
            if eid not in seqs:
                try:seqs[eid]=ex.full_sequence(b,[{'label_entity_id':eid}])
                except ValueError:seqs[eid]=None
            if seqs[eid] is None:continue
            author=next(iter(auth))
            try:refs=references(b,author)
            except ValueError:refs=[]
            result['1.'+chain]=dict(author=author,protein=eid in protein,seq=seqs[eid],references=refs)
        stats['native_metadata_builds']+=1;cache[key]=result
        while len(cache)>256:cache.popitem(last=False)
        runtime.guard();return result
    with source_lock(out/'prefilter.lock'),requests.Session() as session:
        selected=[];details=[];accounted=0
        for bi in range(0,len(cohort),500):
            shard=out/'shards'/f'{bi//500:04d}.json';items=cohort[bi:bi+500]
            previous_shard=source/'context_prefilter/shards'/shard.name
            existing=shard if shard.exists() else previous_shard
            if existing.exists():
                old=read(existing);assert old['candidate_ids']==[x['candidate_id'] for x in items]
                selected_by_id={x['candidate_id']:x for x in old['selected']}
                for x,diagnostic in zip(items,old['diagnostics']):
                    assert x['candidate_id']==diagnostic['candidate_id']
                    m=read(a.root/x['metadata_ref']);original=assessments(a.root/x['assessment_ref'])[x['candidate_id']];tk=taskkey(x,m,original);proposal=selected_by_id.get(x['candidate_id'])
                    decisions[tk]=(diagnostic,proposal['preflight_expected_pairs'] if proposal else [])
                    task_references[tk]+=1
                selected.extend(old['selected']);details.extend(old['diagnostics']);counts.update(old['counts']);accounted+=len(items);stats['committed_prefilter_relations_reused']+=len(items);continue
            if time.process_time()-cpu>a.cpu_seconds:break
            proposals=[];diag=[];local_counts=collections.Counter()
            for x in items:
                m=read(a.root/x['metadata_ref']);sr=m['source_record'];link=sr['link'];original=assessments(a.root/x['assessment_ref'])[x['candidate_id']];contacts=original['site_mapping_evidence']['missing_contact_residues']
                tk=taskkey(x,m,original);task_references[tk]+=1
                if tk in decisions:
                    diagnostic,pairs=decisions[tk];diagnostic=dict(diagnostic,candidate_id=x['candidate_id'],shared_task_key=tk)
                    label=diagnostic['outcome'];stats['context_decision_cache_hits']+=1
                    if label=='full_contact_chain_correspondence_possible':proposals.append(dict(x,preflight_ref=str(shard.relative_to(a.root)),preflight_expected_pairs=pairs))
                    local_counts[label]+=1;diag.append(diagnostic);continue
                stats['context_decisions_calculated']+=1;pairs=[]
                try:
                    assert m['holo_assembly']['assembly_id']==m['apo_assembly']['assembly_id']=='ASU'
                    hf=facts(x['raw']['holo'],m['holo_assembly']['model'],session);af=facts(x['raw']['apo'],m['apo_assembly']['model'],session)
                    q=[c for c in link['source_declared_holo_chain_instances'] if m['holo_assembly']['operators'][c]['source_auth_asym_id']==sr['query_auth_chain']][0]
                    used=set(link['source_chain_instances']);pairs=[(q,next(iter(used)))];missing=[hc for hc in link['source_declared_holo_chain_instances'] if hc!=q]
                    roles=sr['apo_chain_role_annotations'];possible_apo={ac:info for ac,info in af.items() if ac not in used and info['protein'] and roles.get(ac.split('.',1)[1],{}).get('chain_is_ligand_like') is False and roles[ac.split('.',1)[1]].get('chain_receptor_type')=='protein'}
                    exact={hc:sorted(ac for ac,av in possible_apo.items() if hc in hf and hf[hc]['seq'][1]==av['seq'][1]) for hc in missing}
                    n=collections.Counter(v[0] for v in exact.values() if len(v)==1);extra=[(hc,v[0]) for hc,v in exact.items() if len(v)==1 and n[v[0]]==1]
                    pairs.extend(extra);used.update(ac for hc,ac in extra);mapped={hc for hc,ac in pairs};options={};proofs=[]
                    for hc in missing:
                        relevant=[k for k in contacts if k[0]==hc]
                        if hc in mapped or not relevant:continue
                        opts=[]
                        if hc in hf:
                            for ac,av in possible_apo.items():
                                if ac in used:continue
                                shared=[(h,a) for h in hf[hc]['references'] for a in av['references'] if h['accession']==a['accession']]
                                if len(shared)!=1:continue
                                h,aref=shared[0];mk=(x['raw']['holo']['path'],m['holo_assembly']['model'],hc,x['raw']['apo']['path'],m['apo_assembly']['model'],ac)
                                if mk not in alignments:
                                    alignments[mk]=mapping(av,hf[hc]);stats['alignment_independent_computations']+=1
                                else:stats['alignment_cache_hits']+=1
                                mp=alignments[mk];expected={}
                                for k in relevant:
                                    label=int(k[1]);ref=h['reference_begin']+label-h['label_begin']
                                    if not h['label_begin']<=label<=h['label_end'] or not aref['reference_begin']<=ref<=aref['reference_end']:break
                                    alabel=str(aref['label_begin']+ref-aref['reference_begin'])
                                    if mp.get(str(label))!=alabel:break
                                    expected[str(label)]=alabel
                                else:
                                    opts.append(ac);proofs.append(dict(holo=hc,apo=ac,holo_reference=h,apo_reference=aref,contact_mapping=expected))
                        options[hc]=sorted(opts)
                    n=collections.Counter(v[0] for v in options.values() if len(v)==1);dbpairs=[(hc,v[0]) for hc,v in options.items() if len(v)==1 and n[v[0]]==1];pairs.extend(dbpairs);mapped={hc for hc,ac in pairs}
                    covered=all(k[0] in mapped for k in contacts)
                    label='full_contact_chain_correspondence_possible' if covered else 'ambiguous_or_unavailable_context_chain_evidence'
                    diagnostic=dict(candidate_id=x['candidate_id'],outcome=label,exact_context_pairs=extra,dbref_context_pairs=dbpairs,unmapped_contact_chains=sorted({k[0] for k in contacts}-mapped),dbref_options=options,dbref_proofs=proofs)
                    if covered:proposals.append(dict(x,preflight_ref=str(shard.relative_to(a.root)),preflight_expected_pairs=pairs))
                except (ValueError,KeyError,IndexError) as e:
                    label='preflight_evidence_insufficient';diagnostic=dict(candidate_id=x['candidate_id'],outcome=label,error=type(e).__name__+':'+str(e))
                diagnostic['shared_task_key']=tk;decisions[tk]=(diagnostic,pairs)
                local_counts[label]+=1;diag.append(diagnostic)
            report=dict(completed_at=stamp(),candidate_ids=[x['candidate_id'] for x in items],selected=proposals,diagnostics=diag,counts=dict(local_counts))
            publish_json(shard,report);selected.extend(proposals);details.extend(diag);counts.update(local_counts);accounted+=len(items)
            publish_json(out/'progress.json',dict(updated_at=stamp(),accounted=accounted,total=len(cohort),eligible=len(selected),outcomes=dict(counts),wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu,counts=dict(runtime.counts),shared_metadata=dict(stats),peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
        if runtime.shared_sequence_cache is not None:
            runtime.shared_sequence_cache.save()
        publish_json(out/'sequence_cache_counts.json',dict(runtime.shared_sequence_cache.counts) if runtime.shared_sequence_cache is not None else {})
        publish_json(out/'selection.json',dict(frozen_at=stamp(),records=selected,scope='Full target-contact chain correspondence possible under exactSEQRES/DBREF policy; final extraction/native/identity/site audit still required per relation.'))
        publish_json(out/'shared_dependency_counts.json',dict(independent_context_tasks=len(task_references),task_reference_counts=dict(task_references),unique_alignment_tasks=len(alignments),scope='Exact version/stat/model/ASU operators/query anchor/roles/full observed contact residue set keys. Alignment cache additionally fixes both source chain instances. Site occupancy remains per relation.'))
        publish_json(out/'completion.json',dict(completed_at=stamp(),accounted=accounted,total=len(cohort),eligible=len(selected),outcomes=dict(counts),wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu,counts=dict(runtime.counts),shared_metadata=dict(stats),independent_context_tasks=len(task_references),peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,budget_reached=accounted<len(cohort),scope='Only approved12002 same-ASU context candidates; shared small sequence/DBREF facts, no coordinate writing or scientific status change.'))


if __name__=='__main__':main()
