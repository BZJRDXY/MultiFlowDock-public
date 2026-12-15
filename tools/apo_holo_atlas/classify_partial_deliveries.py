"""Read-only delivery-axis review of a frozen, atom-gap-only Atlas cohort."""
import argparse
import collections
import json
from pathlib import Path

import gemmi
import pyarrow.parquet as pq

from acquire_sources import publish_json, stamp
from audit_pilot import check_view, rows
from extract_pilot import full_sequence
from review_pilot_relations import raw_block


def link_key(link):
    return tuple(str(link[k]) for k in ('reference_system_id','source_entry_id','source_chain_instance','source_biounit_id'))


def identity_kind(rec):
    identities = rec['protein_identity_annotations']
    if any(i['holo_uniprot'] and i['apo_uniprot'] and not i['shared_uniprot'] for i in identities):
        return 'different_source_proteins_local_correspondence'
    if all(i['shared_uniprot'] for i in identities):
        return 'shared_source_protein_annotation'
    if all(i['sequence_annotation']['exact_sequence'] for i in identities):
        return 'exact_deposited_sequence_without_complete_external_annotation'
    return 'identity_annotation_review'


def environment_kind(rec):
    contacts = rec.get('mapped_site_environment', [])
    if not contacts:
        return 'no_reported_nonwater_component_near_mapped_site'
    if all(c.get('environment_role')=='structural_receptor_polymer' for c in contacts):
        return 'reported_structural_receptor_polymer_context_only'
    return 'nearby_component_role_unconfirmed'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--backlog',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    cohort = [x for x in json.loads(args.backlog.read_text())
              if x['primary_blocker']=='site_visibility_or_mapping_unknown'
              and not x['record']['site_mapping_evidence']['missing_contact_residues']
              and x['record']['site_mapping_evidence']['missing_contact_atoms']]
    if len(cohort)!=246 or len({x['record']['candidate_id'] for x in cohort})!=246:
        raise ValueError('Expected the frozen 246 unique candidate-ID cohort')
    cohort.sort(key=lambda x:x['record']['candidate_id'])
    source = args.root/'sources/PLINDER/2026-09/index/linked_apo_structures.parquet'
    wanted = {link_key(x['source_record']['link']) for x in cohort if x['source']=='PLINDER'}
    found = collections.Counter()
    columns = ['reference_system_id','source_entry_id','source_chain_instance','source_biounit_id']
    for batch in pq.ParquetFile(source).iter_batches(columns=columns,batch_size=10000):
        for link in batch.to_pylist():
            key = link_key(link)
            if key in wanted:
                found[key] += 1
    if not wanted.issubset(found):
        raise ValueError('Some typed apo links do not match the original source table')
    # Pick representatives before inspecting new raw-coordinate results. Cover
    # source, target scope, identity, environment, graph and gap size.
    def strata(x):
        r=x['record']; count=sum(len(g['atoms']) for g in r['site_mapping_evidence']['missing_contact_atoms'])
        return {('source',x['source']),('target',x['source_kind']),('identity',identity_kind(r)),
                ('environment',environment_kind(r)),('graph',r['graph_status']),
                ('gap','one_contact_atom' if count==1 else 'multiple_contact_atoms')}
    remaining = set().union(*(strata(x) for x in cohort))
    selected = []
    while remaining:
        best = max(cohort,key=lambda x:len(strata(x)&remaining))
        gain = strata(best)&remaining
        if not gain:
            raise ValueError('Uncovered representative stratum')
        selected.append(best)
        remaining -= gain
        if len(selected)>8:
            raise ValueError('Representative coverage exceeds the bounded eight-case budget')
    publish_json(args.output/'sample_selection.json',dict(selected_candidate_ids=[x['record']['candidate_id'] for x in selected],
        rule='Greedy coverage of input source/target/identity/environment/graph/contact-gap categories, ties by frozen candidate ID; selection precedes new raw checks'))
    sample_results = []
    for x in selected:
        r=x['record']; folder=args.root/r['original_directory']; m=json.loads((folder/'metadata.json').read_text())
        audited = {file:check_view(args.root,folder,m,file,role,complete) for file,role,complete in
                   [('holo_protein.cif','holo',True),('apo_protein.cif','apo',True),('ligand_observed.cif','holo',False)]}
        # Two independent native replays share the recorded holo asset/model/
        # assembly with the target instance. No alignment is applied to exports.
        raw_apo = rows(raw_block(str(args.root/m['apo_asset'])))
        gaps = []
        for gap in r['site_mapping_evidence']['missing_contact_atoms']:
            instance,label_seq,_,_ = gap['apo_residue']; asym=m['apo_assembly']['operators'][instance]['source_asym_id']
            residue = [a for a in raw_apo if a['label_asym_id']==asym and a['label_seq_id']==label_seq]
            gaps.append(dict(apo_residue=gap['apo_residue'],holo_residue=gap['holo_residue'],contact_atom_names=gap['atoms'],
                raw_presence_across_all_models_and_altlocs={name:sum(a['label_atom_id']==name for a in residue) for name in gap['atoms']},
                observed_residue_atom_names=sorted({a['label_atom_id'] for a in residue})))
        identity_details=[]
        for pair in m['chain_mapping']:
            details={}
            for role in ('holo','apo'):
                block=raw_block(str(args.root/m[role+'_asset']))
                asym=m[role+'_assembly']['operators'][pair[role+'_chain']]['source_asym_id']
                atoms=[a for a in rows(block) if a['label_asym_id']==asym]
                entity=atoms[0]['label_entity_id']; category=block.get_mmcif_category('_entity.')
                description=[category['pdbx_description'][i] for i,e in enumerate(category['id']) if e==entity]
                gen=block.get_mmcif_category('_entity_src_gen.')
                species=[gen.get('pdbx_gene_src_scientific_name',[None]*len(gen.get('entity_id',[])))[i]
                         for i,e in enumerate(gen.get('entity_id',[])) if e==entity]
                details[role]=dict(entity_description=description,source_species=species,seqres=full_sequence(block,atoms)[1])
            if pair['exact_sequence'] and details['holo']['seqres']!=details['apo']['seqres']:
                raise ValueError('Stored exact-sequence identity disagrees with raw source')
            identity_details.append({role:{k:v for k,v in detail.items() if k!='seqres'} for role,detail in details.items()})
        sample_results.append(dict(candidate_id=r['candidate_id'],native_coordinate_replay=audited,
            raw_apo_gap_check=gaps,raw_identity_details=identity_details,identity_kind=identity_kind(r),
            environment_kind=environment_kind(r),coordinate_status='PASS'))
    publish_json(args.output/'sample_audit.json',dict(checked_at=stamp(),selected=len(selected),passed=len(sample_results),records=sample_results))
    audits = {}
    output = []
    for x in cohort:
        r=x['record']; metadata=args.root/r['metadata']; m=json.loads(metadata.read_text());folder=metadata.parent
        audit_path=(args.root/x['assessment']).parents[1]/'coordinate_audit.json'
        if str(audit_path) not in audits:
            audits[str(audit_path)]={a['candidate_id']:a for a in json.loads(audit_path.read_text())['records']}
        audit=audits[str(audit_path)][r['candidate_id']]
        present=all((folder/name).is_file() and (folder/name).stat().st_size>0 for name in
                    ('apo_protein.cif','holo_protein.cif','ligand_observed.cif'))
        coordinate_supported=(present and audit['coordinate_status']=='PASS' and r['coordinate_status']=='PASS'
                              and all(audit.get(role,{}).get('atoms',0)>0 for role in ('apo','holo','ligand')))
        ambiguous=any('AMBIGUOUS' in flag or 'CHAIN_GROUP_CORRESPONDENCE_UNRESOLVED' in flag
                      for flag in m.get('reasons',[]) if flag)
        identity_supported=(r['relation_support']=='SUPPORTED' and r['independent_experimental_pair']
                            and bool(m['chain_mapping']) and not ambiguous and identity_kind(r)!='identity_annotation_review')
        if x['source']=='AHoJ-DB':
            upstream=m['source_record']['upstream']
            source_evidence=dict(type='explicit_upstream_site_apo_assignment',value=upstream.get('apoholo_assignment'),
                archive_member=m['source_record']['archive_member'],archive_row=m['source_record']['archive_row_number'],
                evidence_scope='AHoJ algorithmic site assignment, not independent assay or current complete-atom confirmation')
            if upstream.get('apoholo_assignment')!='A':
                raise ValueError('Unexpected source assignment in the frozen apo cohort')
        else:
            source_evidence=dict(type='typed_upstream_apo_link',source_table=str(source.relative_to(args.root)),
                source_link_key=link_key(m['source_record']['link']),matched_source_rows=found[link_key(m['source_record']['link'])],
                evidence_scope='Exact association in published linked_apo_structures table; not merely an apo filename, not current site confirmation')
        contacts=r.get('mapped_site_environment',[])
        target=m['source_record']['annotation']['ligand_ccd_code']
        proven_occupied=any(c.get('same_site_occupancy_supported') is True for c in r.get('occupancy_connection_evidence',[]))
        delivery=('observed_triple_deliverable_with_partial_or_unknown_apo_evidence' if coordinate_supported and identity_supported
                  else 'identity_or_correspondence_review' if coordinate_supported else 'coordinate_asset_review')
        original_annotations=sorted({a for a in (m.get('reasons') or [])+(r.get('annotations') or []) if a})
        output.append(dict(candidate_id=r['candidate_id'],source=x['source'],source_kind=x['source_kind'],delivery_axis=delivery,
            metadata_ref=x['metadata'],raw_source_asset_refs=dict(apo=m['apo_asset'],holo=m['holo_asset']),
            original_annotations=original_annotations,coordinate_contract=m['coordinate_contract'],
            coordinate_assets={name:str((folder/name).relative_to(args.root)) for name in ('apo_protein.cif','holo_protein.cif','ligand_observed.cif')},
            coordinate_evidence=dict(independent_audit=str(audit_path.relative_to(args.root)),cached_audit_status=audit['coordinate_status'],
                current_files_present=present,scope='Existing native coordinate replay reused; selected representatives rechecked now; remaining files not all reopened'),
            relation_support=r['relation_support'],identity_kind=identity_kind(r),relation_type=r['relation_type'],
            protein_identity_annotations=r['protein_identity_annotations'],upstream_apo_evidence=source_evidence,
            current_scientific_assessment=dict(path=x['assessment'],collection_status=r['collection_status'],site_occupancy_status=r['site_occupancy_status']),
            missingness=dict(direction='apo_lacks_holo_observed_contact_atom_names',affected_residues=r['site_mapping_evidence']['missing_contact_atoms'],
                missing_contact_atom_count=sum(len(g['atoms']) for g in r['site_mapping_evidence']['missing_contact_atoms']),
                observed_contact_residues=r['site_mapping_evidence']['observed_target_contact_residues'],
                paired_observed_contact_residues=r['site_mapping_evidence']['paired_observed_contact_residues'],
                complete_holo_or_apo_remote_structure_not_asserted=True,chemical_criticality='not_established'),
            environment=dict(category=environment_kind(r),reported_components=contacts,confirmed_target_or_competitive_occupancy=proven_occupied,
                target_ccd_near_mapped_site=any(c['component']==target for c in contacts),
                no_reported_component_is_not_proof_of_an_unobserved_empty_site=True),
            graph_status=r['graph_status'],chemical_review_signals=r['chemical_review_signals'],
            flags=['partial_apo_contact_visibility','apo_site_confirmation_unknown','native_observed_coordinates_only','no_imputed_atoms']
                  + (['cross_protein_local_correspondence_not_same_protein_transition'] if identity_kind(r)=='different_source_proteins_local_correspondence' else [])
                  + (['nearby_component_role_unknown'] if environment_kind(r)=='nearby_component_role_unconfirmed' else [])
                  + (['chemical_graph_ancillary_review'] if r['graph_status']!='complete' else [])))
    def counts(key):return dict(collections.Counter(r[key] for r in output))
    summary=dict(completed_at=stamp(),source_requests=246,unique_candidate_ids=len(output),delivery_counts=counts('delivery_axis'),
        source_counts=counts('source'),target_type_counts=counts('source_kind'),identity_counts=counts('identity_kind'),graph_counts=counts('graph_status'),
        environment_counts=dict(collections.Counter(r['environment']['category'] for r in output)),
        source_apo_evidence_counts=dict(collections.Counter(r['upstream_apo_evidence']['type'] for r in output)),
        confirmed_target_or_competitive_occupancy_records=sum(r['environment']['confirmed_target_or_competitive_occupancy'] for r in output),
        target_ccd_near_site_records=sum(r['environment']['target_ccd_near_mapped_site'] for r in output),
        newly_replayed_representatives=len(sample_results),cached_native_audit_pass_records=sum(r['coordinate_evidence']['cached_audit_status']=='PASS' for r in output),
        new_confirmed_apo=0,original_scientific_labels_unchanged=True,
        scope='Delivery index references existing observed assets and assessments; no copies, new scientific acceptance, coordinate completion or population increase. Cross-source canonical identity deduplication is not asserted.')
    temporary=args.output/'partial_observed_delivery.jsonl.partial'
    with temporary.open('x',encoding='utf-8') as f:
        for r in output:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    temporary.replace(args.output/'partial_observed_delivery.jsonl')
    publish_json(args.output/'summary.json',summary)
    (args.output/'classifier_source.py').write_text(Path(__file__).read_text(),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
