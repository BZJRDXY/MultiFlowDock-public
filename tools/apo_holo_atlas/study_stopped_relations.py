"""Study existing native relation exports; publish reference index and case views."""
import argparse
import collections
import csv
import gzip
import html
import json
import os
import resource
from pathlib import Path

import gemmi
import pyarrow.parquet as pq

from acquire_sources import publish_json, stamp
from audit_pilot import check_view, rows, key
from extract_pilot import conformer
from inventory_source_workload import category


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--release',type=Path,required=True)
    parser.add_argument('--work',type=Path,required=True)
    args=parser.parse_args();root,out,work=args.root,args.release,args.work
    if not (work/'natural_stop_verified.json').exists():raise RuntimeError('Natural stop verification is required')
    ccd=collections.defaultdict(set)
    columns=['ligand_ccd_code','ligand_molecule_type','ligand_is_ion','ligand_is_monosaccharide',
        'ligand_is_oligosaccharide','ligand_is_mononucleotide','ligand_is_oligonucleotide',
        'ligand_is_monopeptide','ligand_is_oligopeptide','ligand_is_cofactor']
    for batch in pq.ParquetFile(root/'sources/PLINDER/2026-09/index/annotation_table.parquet').iter_batches(columns=columns,batch_size=10000,use_threads=False):
        for a in batch.to_pylist():
            ccd[a['ligand_ccd_code']].add(category(a['ligand_molecule_type'],a['ligand_is_ion'],
                a['ligand_is_monosaccharide'] or a['ligand_is_oligosaccharide'],
                a['ligand_is_mononucleotide'] or a['ligand_is_oligonucleotide'],
                a['ligand_is_monopeptide'] or a['ligand_is_oligopeptide'],a['ligand_is_cofactor']))
    counts=collections.Counter();axes=collections.Counter();gap=collections.Counter();pairs=set();entries=set();refs=collections.Counter();identities=set();environment=collections.Counter();selected={};n=0
    fields=['candidate_id','source','holo_entry','apo_entry','ligand_ccd','chemical_category','delivery_axis',
        'collection_status','relation_support','site_occupancy_status','graph_status','coordinate_contract',
        'apo_protein_cif','holo_protein_cif','ligand_observed_cif','residue_mapping_tsv',
        'environment_cif','metadata_ref','assessment_ref','connection_scope']
    temporary=out/'relations.csv.partial';derived=out/'relations.jsonl.partial'
    with temporary.open('x',encoding='utf-8-sig',newline='') as csvstream,derived.open('x',encoding='utf-8') as stream:
        writer=csv.DictWriter(csvstream,fieldnames=fields);writer.writeheader()
        for partition in ('collectable.jsonl','candidates.jsonl','rejected_relations.jsonl'):
            with (out/partition).open(encoding='utf-8') as source:
                for line in source:
                    r=json.loads(line);m=read(root/r['metadata_ref']);sr=m['source_record'];ann=sr.get('annotation',{});code=ann.get('ligand_ccd_code',sr.get('query_ccd'))
                    kinds=ccd.get(code,set());chem=next(iter(kinds)) if len(kinds)==1 else 'classification_conflict_or_unknown'
                    if sr.get('upstream',{}).get('POI_type') not in (None,'lig'):chem='non_ligand_query_boundary'
                    mapfile=r['coordinate_assets']['residue_mapping.tsv'];native=r['coordinate_evidence']['existing_audit_and_file_presence_supported']
                    ambiguous=any('AMBIGUOUS' in s or 'CHAIN_GROUP_CORRESPONDENCE_UNRESOLVED' in s for s in r['annotations'])
                    mapped=bool(mapfile['bytes'] and m.get('chain_mapping') and r['relation_support']=='SUPPORTED' and not ambiguous)
                    if not native:delivery='coordinate_asset_or_audit_pending'
                    elif not mapped or r.get('independent_experimental_pair') is not True:delivery='observed_assets_relation_or_mapping_pending'
                    elif r['site_occupancy_status'] in ('SITE_APO_SUPPORTED','SITE_APO_WITH_ENVIRONMENT'):delivery='observed_triple_with_trustworthy_mapping_and_site_apo_support'
                    elif r['site_occupancy_status']=='UNKNOWN':delivery='observed_triple_with_trustworthy_mapping_site_apo_unknown'
                    else:delivery='observed_cross_state_occupied_not_confirmed_apo'
                    covalent=ann.get('ligand_is_covalent');connection='source_covalent_annotation' if covalent else 'source_did_not_annotate_covalent_connection_not_proof_absent'
                    base=read(root/r['latest_verified_assessment_ref']);assessment=next(a for a in base['records'] if a['candidate_id']==r['candidate_id'])
                    contacts=assessment.get('mapped_site_environment',[])
                    for contact in contacts:environment[contact.get('environment_role','unknown')]+=1
                    envkind='no_reported_nonwater_near_mapped_site' if not contacts else 'structural_polymer_only' if all(c.get('environment_role')=='structural_receptor_polymer' for c in contacts) else 'component_role_unconfirmed'
                    counts[delivery]+=1;axes[(delivery,chem,r['source'])]+=1;n+=1;pairs.add((r['holo_entry'],r['apo_entry']));entries.update((r['holo_entry'],r['apo_entry']))
                    for value in r['raw_source_asset_refs'].values():
                        if value:refs[value]+=1
                    if native:
                        identity=dict(source_namespace='AHOJ_ASU_AUTHOR_CHAIN_GROUP' if r['source']=='AHoJ-DB' else 'PLINDER_ASSEMBLY_INSTANCE_ASYM',source_release=r['source_release'],raw_assets=r['raw_source_asset_refs'],
                            declared_target=sr.get('query_key') or sr.get('candidate_id') or r['candidate_id'],
                            original_author_target=[sr.get(k) for k in ('query_auth_chain','query_ccd','query_auth_residue')],
                            declared_ligand_instances=ann.get('ligand_instance_chains'),chain_mapping=m.get('chain_mapping'),
                            apo_model=m.get('apo_assembly',{}).get('model'),holo_model=m.get('holo_assembly',{}).get('model'),
                            apo_assembly=m.get('apo_assembly',{}).get('assembly_id'),holo_assembly=m.get('holo_assembly',{}).get('assembly_id'))
                        identities.add(json.dumps(identity,sort_keys=True,separators=(',',':')))
                    else:
                        err=r.get('error') or 'asset_or_audit_pending';gap['SOURCE_SNAPSHOT_PENDING' if 'SOURCE_SNAPSHOT_PENDING' in err else 'DOWNLOAD_RETRIES_EXHAUSTED' if 'Download failed after bounded retries' in err else err.split(':',1)[-1][:100]]+=1
                    row={k:r.get(k) for k in fields if k in r};row.update(chemical_category=chem,delivery_axis=delivery,
                        apo_protein_cif=r['coordinate_assets']['apo_protein.cif']['path'],holo_protein_cif=r['coordinate_assets']['holo_protein.cif']['path'],
                        ligand_observed_cif=r['coordinate_assets']['ligand_observed.cif']['path'],residue_mapping_tsv=mapfile['path'],
                        environment_cif=r['coordinate_assets']['environment.cif']['path'],assessment_ref=r['latest_verified_assessment_ref'],connection_scope=connection)
                    writer.writerow({k:row.get(k) for k in fields})
                    extended=dict(row,coordinate_evidence=r['coordinate_evidence'],coordinate_assets=r['coordinate_assets'],
                        raw_source_asset_refs=r['raw_source_asset_refs'],original_annotations=r['annotations'],
                        protein_identity_annotations=assessment.get('protein_identity_annotations'),site_mapping_evidence=assessment.get('site_mapping_evidence'),
                        mapped_site_environment=contacts,occupancy_connection_evidence=assessment.get('occupancy_connection_evidence',[]),
                        target_role='source_declared_target; independent mobility and biological role not asserted',
                        covalent_source_annotation=covalent,chemical_source_annotations={k:v for k,v in ann.items() if k.startswith('ligand_is_') or k=='ligand_molecule_type'},chemical_category_scope='Primary inventory category from frozen PLINDER CCD annotations; conflicts/unknown retained. Source flags remain separate; not a complete biological-role classification.',environment_role_category=envkind,multi_residue_identity_and_connections='Preserve whole declared target; representatives checked. Full-population topology not revalidated.',
                        source_record_ref=r['metadata_ref'],model_adaptation_or_PT_required_for_Atlas_acceptance=False)
                    stream.write(json.dumps(extended,ensure_ascii=False)+'\n')
                    # Deterministic input-category representatives. Choose before
                    # new native replay, with small files to bound CPU/local transfer.
                    size=sum(r['coordinate_assets'][f]['bytes'] for f in ('apo_protein.cif','holo_protein.cif','ligand_observed.cif'))
                    if native and size<=3*1024**2:
                        groups=[]
                        if delivery.startswith('observed_triple'):
                            groups.append(chem)
                            if chem=='ordinary_nonion_small_molecule_candidate':groups.append('ordinary_'+r['source'])
                            if r['site_occupancy_status']=='UNKNOWN':groups.append('partial_or_unknown_apo')
                            if r['graph_status']=='conflict_review':groups.append('graph_algorithm_review')
                            if envkind=='structural_polymer_only':groups.append('structural_environment')
                            if covalent:groups.append('source_covalent_target_or_modification')
                            if len(ann.get('ligand_instance_chains') or [])>1:groups.append('source_multicomponent_target')
                            if code in ('PLM','OLA','CLR'):groups.append('source_CCD_named_lipid_candidate')
                        elif delivery=='observed_assets_relation_or_mapping_pending':groups.append('unresolved_relation')
                        elif delivery=='observed_cross_state_occupied_not_confirmed_apo':groups.append('occupied_cross_state')
                        for group in groups:
                            if group not in selected:selected[group]=dict(row=r,derived=extended)
                    if n%10000==0:
                        publish_json(work/'study_progress.json',dict(updated_at=stamp(),rows=n,delivery_counts=dict(counts),selected_groups=list(selected),peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
                    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>3*1024**3:raise MemoryError('Study exceeded3GiB memory budget')
    temporary.rename(out/'relations.csv');derived.rename(out/'relations.jsonl')
    # At most fourteen unique cases, category selection and original refs frozen
    # before fresh outcomes; failure never changes original scientific labels.
    chosen=[];seen=set()
    order=['ordinary_PLINDER','ordinary_AHoJ-DB','partial_or_unknown_apo','peptide_or_protein','saccharide',
        'source_multicomponent_target','source_covalent_target_or_modification','source_CCD_named_lipid_candidate',
        'nucleic_acid_or_nucleotide','small_molecule_cofactor_annotation','graph_algorithm_review',
        'structural_environment','unresolved_relation','occupied_cross_state','ion']
    for group in order:
        if group in selected:
            item=selected[group];cid=item['row']['candidate_id']
            if cid not in seen:chosen.append(dict(selection_group=group,**item));seen.add(cid)
            if len(chosen)>=14:break
    publish_json(out/'representative_selection.json',dict(selected=[dict(group=x['selection_group'],candidate_id=x['row']['candidate_id']) for x in chosen],rule='First existing row per input source/chemical/connection/evidence category, small native views; selected before new replay; no picking by new success.'))
    cases=[];(out/'cases').mkdir()
    for ordinal,item in enumerate(chosen):
        r=item['row'];m=read(root/r['metadata_ref']);folder=(root/r['metadata_ref']).parent;name=f'case-{ordinal+1:02d}';case=out/'cases'/name;case.mkdir();checks={};error=None
        try:
            for file,role,complete in [('apo_protein.cif','apo',True),('holo_protein.cif','holo',True),('ligand_observed.cif','holo',False)]:checks[file]=check_view(root,folder,m,file,role,complete)
            if (folder/'environment.cif').exists():checks['environment.cif']=check_view(root,folder,m,'environment.cif','holo',False)
        except Exception as exc:error=type(exc).__name__+':'+str(exc)
        ligand=rows(gemmi.cif.read(str(folder/'ligand_observed.cif')).sole_block());target_labels=sorted({a['label_asym_id'] for a in ligand});residues=sorted({(a['label_asym_id'],a['label_seq_id'],a['auth_seq_id'],a['label_comp_id']) for a in ligand})
        with gzip.open(root/m['holo_asset'],'rt',encoding='utf-8') as st:block=gemmi.cif.read_string(st.read()).sole_block()
        rawrows=[a for a in rows(block) if a.get('pdbx_PDB_model_num','1')==m['holo_assembly']['model']];declared=m['source_record']['annotation']['ligand_instance_chains'];expected=[]
        for inst in declared:
            op=m['holo_assembly']['operators'][inst];values,_=conformer([a for a in rawrows if a['label_asym_id']==op['source_asym_id']]);expected.extend([(inst,)+key(a,op['source_asym_id'])[1:] for a in values])
        observed=[(a['label_asym_id'],)+key(a)[1:] for a in ligand];whole_declared=(sorted(expected)==sorted(observed))
        source_labels={m['holo_assembly']['operators'][c]['source_asym_id'] for c in target_labels};connections=block.get_mmcif_category('_struct_conn.');linked=[]
        for i in range(len(connections.get('conn_type_id',[]))):
            if any(i < len(connections.get(f'ptnr{k}_label_asym_id',[])) and connections[f'ptnr{k}_label_asym_id'][i] in source_labels for k in (1,2)):
                linked.append({k:v[i] for k,v in connections.items()})
        branches=block.get_mmcif_category('_pdbx_entity_branch_link.');entities={a['label_entity_id'] for a in ligand};branch_links=[{k:v[i] for k,v in branches.items()} for i,e in enumerate(branches.get('entity_id',[])) if e in entities]
        files=[]
        for file in ('apo_protein.cif','holo_protein.cif','ligand_observed.cif','environment.cif','residue_mapping.tsv','ligand_atom_mapping.tsv','ligand_bound.sdf','apo_to_holo_transform.json','metadata.json'):
            source=folder/file
            if source.exists():os.link(source,case/file);files.append(file)
        files.append('view_receipt.json')
        protein_points={};protein_residues={}
        for role,file in [('apo','apo_protein.cif'),('holo','holo_protein.cif')]:
            atoms=rows(gemmi.cif.read(str(folder/file)).sole_block());protein_points[role]=[[float(a[k]) for k in ('Cartn_x','Cartn_y','Cartn_z')] for a in atoms if a['label_atom_id']=='CA']
            protein_residues[role]={(a['label_asym_id'],a['label_seq_id'],a['auth_seq_id'],a.get('pdbx_PDB_ins_code','').strip('.?')) for a in atoms}
        mapping_counts=collections.Counter();mapping_mismatches=[]
        with (folder/'residue_mapping.tsv').open() as mapping_stream:
            for mr in csv.DictReader(mapping_stream,delimiter='\t'):
                mapping_counts[mr['correspondence']]+=1
                if mr['correspondence']=='missing':continue
                for role in ('holo','apo'):
                    residue=(mr[role+'_chain_instance'],mr[role+'_label_seq'],mr[role+'_auth_seq'],mr[role+'_ins_code'].strip('.?'))
                    if residue not in protein_residues[role]:mapping_mismatches.append(dict(role=role,residue=residue))
        record=dict(case_id=name,selection_group=item['selection_group'],candidate_id=r['candidate_id'],
            chemical_category=item['derived']['chemical_category'],delivery_axis=item['derived']['delivery_axis'],
            collection_status=r['collection_status'],site_occupancy_status=r['site_occupancy_status'],graph_status=r['graph_status'],
            native_replay=checks,native_replay_error=error,whole_declared_observed_target_atom_identity_preserved=whole_declared,
            declared_target_instances=declared,observed_target_instances=target_labels,observed_target_residues=residues,
            observed_target_residue_count=len(residues),observed_target_atom_count=len(ligand),
            existing_mapping_correspondence_counts=dict(mapping_counts),observed_mapping_reference_mismatches=mapping_mismatches,
            source_target_connection_records=linked,source_target_branch_link_records=branch_links,
            connection_scope='Reported source connections, model/assembly/symmetry evidence retained. Empty records do not prove absence; no new bonds or mobile-independent ligand assumption.',
            correspondence_ref=str((case/'residue_mapping.tsv').relative_to(root)),original_metadata_ref=r['metadata_ref'],
            source_asset_refs=r['raw_source_asset_refs'],assessment_ref=r['latest_verified_assessment_ref'],files=files,
            visualization=dict(apo=protein_points['apo'],holo=protein_points['holo'],ligand=[[float(a[k]) for k in ('Cartn_x','Cartn_y','Cartn_z')] for a in ligand]))
        publish_json(case/'view_receipt.json',{k:v for k,v in record.items() if k!='visualization'});cases.append(record)
    publish_json(out/'representative_cases.json',dict(checked_at=stamp(),records=cases))
    (out/'representative_cases.js').write_text('const ATLAS_CASES='+json.dumps(cases,ensure_ascii=False)+';',encoding='utf-8')
    html_text='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>已有实验 apo–holo–配体关系</title><style>body{font:15px system-ui;max-width:1200px;margin:30px auto;background:#f6f8fa;color:#17212b}article{background:white;padding:20px;margin:18px 0;border:1px solid #ccd5df;border-radius:10px}canvas{background:#f9fafb;width:45%;height:300px;border:1px solid #ddd;margin:5px}code{overflow-wrap:anywhere}a{margin:6px}label{margin-right:12px}.warn{color:#9a4a00}</style><h1>已生产实验结构与可信对应</h1><p>仅浏览原生观察资产。apo保留自身坐标，holo蛋白与目标配体同一坐标系；下方两图分别居中，不叠合、不补原子。蓝色为蛋白CA点，橙色为目标配体观察原子，鼠标拖动旋转。点图不表示化学键或模型预测。</p><p><a href="relations.csv">全部关系索引CSV</a><a href="relations.jsonl">完整关系/证据JSONL</a><a href="study_inventory.json">交付范围与限制</a></p><input id="search" placeholder="筛选类别、apo状态、候选ID" style="width:65%;padding:10px"><div id="cases"></div><script src="representative_cases.js"></script><script>function plot(c,protein,ligand){let p=[...protein.map(x=>[...x,0]),...ligand.map(x=>[...x,1])];if(!p.length)return;let mean=[0,1,2].map(i=>p.reduce((s,x)=>s+x[i],0)/p.length),max=Math.max(...p.flatMap(x=>x.slice(0,3).map((v,i)=>Math.abs(v-mean[i]))),1);let angle=.3;function draw(){let g=c.getContext('2d');g.clearRect(0,0,500,330);for(let x of p){let a=x[0]-mean[0],b=x[1]-mean[1],z=x[2]-mean[2],u=a*Math.cos(angle)-z*Math.sin(angle);g.fillStyle=x[3]?'#db6917':'#427ca8';g.beginPath();g.arc(250+u/max*140,165-b/max*140,x[3]?2.4:1.6,0,7);g.fill()}}let last=null;c.onpointerdown=e=>{last=e.clientX;c.setPointerCapture(e.pointerId)};c.onpointermove=e=>{if(last!==null){angle+=(e.clientX-last)*.01;last=e.clientX;draw()}};c.onpointerup=()=>last=null;draw()}function render(){let q=document.querySelector('#search').value.toLowerCase(),holder=document.querySelector('#cases');holder.replaceChildren();for(let r of ATLAS_CASES){if(!JSON.stringify([r.candidate_id,r.chemical_category,r.delivery_axis,r.site_occupancy_status]).toLowerCase().includes(q))continue;let a=document.createElement('article'),h=document.createElement('h2');h.textContent=r.case_id+' · '+r.selection_group;a.append(h);let txt=document.createElement('p');txt.textContent=r.candidate_id+' | '+r.chemical_category+' | '+r.site_occupancy_status+' | '+r.graph_status+' | 目标观察残基 '+r.observed_target_residue_count;a.append(txt);let w=document.createElement('p');w.className='warn';w.textContent=r.delivery_axis+'；原生重放 '+(r.native_replay_error||'PASS')+'；完整声明目标原子保留 '+r.whole_declared_observed_target_atom_identity_preserved+'。共价/配位及环境角色见原证据；UNKNOWN不等于confirmed apo。';a.append(w);for(let f of r.files){let l=document.createElement('a');l.href='cases/'+r.case_id+'/'+f;l.textContent=f;l.setAttribute('download','');a.append(l)}let br=document.createElement('div');br.textContent='左：原生apo；右：原生holo蛋白与目标配体';a.append(br);let ca=document.createElement('canvas'),ch=document.createElement('canvas');ca.width=ch.width=500;ca.height=ch.height=330;a.append(ca,ch);holder.append(a);plot(ca,r.visualization.apo,[]);plot(ch,r.visualization.holo,r.visualization.ligand)}}document.querySelector('#search').oninput=render;render();</script></html>'''
    (out/'index.html').write_text(html_text,encoding='utf-8')
    inventory=read(out/'inventory.json');assert n==inventory['source_requests']
    publish_json(out/'study_inventory.json',dict(completed_at=stamp(),requests=n,original_collection_counts=inventory['collection_counts'],
        delivery_counts=dict(counts),delivery_by_chemical_source=[dict(delivery=k[0],chemical_category=k[1],source=k[2],count=v) for k,v in sorted(axes.items())],
        different_entry_count=len(entries),directed_entry_pairs=len(pairs),distinct_native_source_declared_relation_reference_keys=len(identities),
        identity_scope='Source namespaces retained. Metadata declaration keys include versioned assets/model/assembly/mapping/target identifiers; not full coordinate or cross-source canonical equivalence.',
        raw_asset_role_references=sum(refs.values()),different_referenced_raw_assets=len(refs),raw_role_reference_reuse_fraction=1-len(refs)/sum(refs.values()) if refs else 0,
        environment_component_role_counts=dict(environment),coordinate_gap_counts=dict(gap),representatives=len(cases),
        representative_native_replay_passed=sum(c['native_replay_error'] is None for c in cases),
        representative_whole_declared_target_preserved=sum(c['whole_declared_observed_target_atom_identity_preserved'] for c in cases),
        scientific_labels_unchanged=True,production_remains_stopped=True,
        scope='Reference-only stopped population delivery. Existing coordinate audits reused; only representatives freshly replayed. Mapping trustworthy only in declared relation scope; partial/UNKNOWN separate from confirmed site apo. No PT/kinematic/model capability gates, invented coordinates, global canonical deduplication or new production.'))


if __name__=='__main__':main()
