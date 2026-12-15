"""Approved fixed GluA2/ZK1/GLU case review; no general ligand role classifier."""
import argparse
import collections
import copy
import csv
import hashlib
import json
from pathlib import Path
import resource
import time
import gemmi
from scipy.spatial import cKDTree
import numpy as np
import extract_pilot as ex
import review_pilot_relations as rv
from acquire_sources import publish_json,stamp


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--work',type=Path,required=True);a=p.parse_args();out=a.work/'glua2_review29';out.mkdir(exist_ok=False);start=time.monotonic();cpu=time.process_time()
    cohort=read(a.work/'glua2_competition/cohort29.json')['records'];assert len(cohort)==29 and len({x['candidate_id'] for x in cohort})==29
    wanted={x['candidate_id'] for x in cohort};current={}
    with (a.root/'releases/backlog_context_20261020_2245/asset_relation_index.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['candidate_id'] in wanted:current[row['candidate_id']]=row
    assert len(current)==29
    approval=dict(approved_by='plus/019fa174-a08d-7da1-8890-5fe96cff4ca1',received_context='2026-10-21 15:14CST restored continuation; explicit narrow case approval',
        contract='Specific target-site confirmed competitor is not an apo pair. No generic GLU/metal/name/title whitelist and no universal distance classifier.',
        primary_sources=[dict(doi='10.1038/s41467-019-12280-9',url='https://www.nature.com/articles/s41467-019-12280-9',author_pdf='https://discovery.ucl.ac.uk/id/eprint/10082290/1/Cull-Candy_Homomeric%20GluA2%28R%29%20AMPA%20receptors%20can%20conduct%20when%20desensitized_VoR.pdf',locations='PDF p8 Results/Antagonist-bound cross-linked GluA2 LBD structures and Supplementary Fig7; p12 Data availability identifies G724C_ZK=6FQJ',supported_fact='Target ZK200775 is a competitive antagonist of GluA2 glutamate binding; G724C ligand-binding-domain structures were obtained separately with ZK200775 and glutamate.'),dict(doi='10.1038/nature08624',url='https://www.nature.com/articles/nature08624',locations='Crystallization and structure determination; Additional information PDB deposition',supported_fact='3KGC is the GluA2 ligand-binding-core mixed glutamate/LY404187/ZK200775 experimental deposition. A full-entry mixture alone does not identify the linked-chain site.')],
        evidence_chain='Per current ID: known P19491 receptor and ZK1 target mechanism, original chain/atom correspondence, visible designated pocket, independent observed unambiguous free GLU occupying that same pocket, with multiple matched local recognition residues. Every condition rechecked; no classification solely from a short ARG contact.')
    publish_json(out/'approved_case_scope.json',approval);proofs=[];assessments=[];files={};assets=set()
    for frozen in cohort:
        cid=frozen['candidate_id'];row=current[cid];assert row['collection_status']=='候选待确认' and all(row[k]==frozen[k] for k in ('metadata_ref','assessment_ref','audit_ref'))
        m=read(a.root/row['metadata_ref']);old=next(v for v in read(a.root/row['assessment_ref'])['records'] if v['candidate_id']==cid);audit=next(v for v in read(a.root/row['audit_ref'])['records'] if v['candidate_id']==cid);sr=m['source_record'];ann=sr['annotation'];folder=(a.root/row['metadata_ref']).parent;reasons=[];witnesses=[]
        assert audit['coordinate_status']=='PASS' and old['coordinate_status']=='PASS' and old['relation_support']=='SUPPORTED' and old['site_mapping_evidence']['complete_visible_selected_site']
        assert sr['holo_entry']=='6fqj' and m['holo_asset']=='structures/raw_mmcif/6fqj_v1-3.cif.gz' and sr['query_auth_chain']=='F' and ann['ligand_ccd_code']=='ZK1'
        assert old['independent_experimental_pair'] and any('P19491' in x['shared_uniprot'] for x in old['protein_identity_annotations'])
        hb=rv.raw_block(str(a.root/m['holo_asset']));ab=rv.raw_block(str(a.root/m['apo_asset']));assets.update((m['holo_asset'],m['apo_asset']))
        for role in ('holo','apo'):
            f=a.root/m[role+'_asset'];receipt=read(f.with_name(f.name+'.source.json'));assert f.stat().st_size==receipt['bytes'];s=f.stat();files[str(f)]=[s.st_ino,s.st_size,s.st_mtime_ns]
        hp,_=ex.conformer(ex.atom_rows(gemmi.cif.read(str(folder/'holo_protein.cif')).sole_block()));ap,_=ex.conformer(ex.atom_rows(gemmi.cif.read(str(folder/'apo_protein.cif')).sole_block()));target=ex.heavy(ex.atom_rows(gemmi.cif.read(str(folder/'ligand_observed.cif')).sole_block()));assert len(target)==27 and {r['label_comp_id'] for r in target}=={'ZK1'}
        assert {r['label_asym_id'] for r in target}==set(ann['ligand_instance_chains']);assert m['holo_assembly']['model']==m['apo_assembly']['model']=='1' and m['holo_assembly']['assembly_id']==m['apo_assembly']['assembly_id']=='ASU'
        with (folder/'residue_mapping.tsv').open() as f:maps=list(csv.DictReader(f,delimiter='\t'))
        mapping={(r['holo_chain_instance'],r['holo_label_seq']):r for r in maps if r['correspondence']=='exact'};alook={(r['label_asym_id'],r['label_seq_id'],r['label_atom_id']):r for r in ap};tree=cKDTree(ex.xyz(target));araw=ex.atom_rows(ab);polymer=set(ab.get_mmcif_category('_entity_poly.').get('entity_id',[]));unknown=[v for v in old.get('mapped_site_environment',[]) if v.get('environment_role')!='structural_receptor_polymer']
        if not unknown or any(v['component']!='GLU' or v.get('role')!='nonpolymer' for v in unknown):reasons.append('Additional unidentified environment is outside the approved GLU-specific case')
        for env in unknown:
            if env['component']!='GLU':continue
            op=m['apo_assembly']['operators'][env['chain_instance']]
            if not np.allclose(op['rotation'],np.eye(3),atol=1e-10) or not np.allclose(op['translation'],0,atol=1e-10):reasons.append('Nonidentity operator outside fixed ASU case');continue
            raw=[r for r in araw if r['label_asym_id']==op['source_asym_id'] and r['auth_seq_id']==str(env['auth_seq']) and r['label_comp_id']=='GLU' and r.get('pdbx_PDB_model_num','1')=='1'];foreign=ex.heavy(raw);expected={'C':'C','CA':'C','CB':'C','CG':'C','CD':'C','N':'N','O':'O','OE1':'O','OE2':'O','OXT':'O'}
            ambiguous=any(r.get('label_alt_id') not in ('','.',None,'?') for r in foreign) or len(foreign)!=10 or len({r['label_atom_id'] for r in foreign})!=10 or {r['label_atom_id']:r['type_symbol'].upper() for r in foreign}!=expected or any(float(r['occupancy'])<=0 for r in foreign) or any(r['label_entity_id'] in polymer for r in foreign)
            if ambiguous:reasons.append('GLU identity/occupancy/altloc or polymer attachment is not uniquely observed');continue
            conn=ab.get_mmcif_category('_struct_conn.');covalent=[]
            for i,kind in enumerate(conn.get('conn_type_id',[])):
                if kind and kind.startswith('covale') and any(conn.get(f'ptnr{n}_label_asym_id',[None]*len(conn['conn_type_id']))[i]==op['source_asym_id'] and str(conn.get(f'ptnr{n}_auth_seq_id',[None]*len(conn['conn_type_id']))[i])==str(env['auth_seq']) for n in (1,2)):covalent.append(i)
            if covalent:reasons.append('Observed GLU has deposited covalent attachment outside free-ligand case');continue
            ftree=cKDTree(ex.xyz(foreign));shared=[]
            for h in ex.heavy(hp):
                if h['label_asym_id']!='1.F':continue
                mr=mapping.get((h['label_asym_id'],h['label_seq_id']))
                if not mr:continue
                ar=alook.get((mr['apo_chain_instance'],mr['apo_label_seq'],h['label_atom_id']))
                if ar is None or ar['label_comp_id']!=h['label_comp_id']:continue
                hd,hi=tree.query(ex.xyz([h])[0]);ad,ai=ftree.query(ex.xyz([ar])[0])
                if hd<=4.5 and ad<=4.5:shared.append(dict(holo_chain=h['label_asym_id'],holo_label_seq=h['label_seq_id'],apo_chain=ar['label_asym_id'],apo_label_seq=ar['label_seq_id'],residue=h['label_comp_id'],protein_atom=h['label_atom_id'],holo_ZK1_atom=target[int(hi)]['label_atom_id'],holo_distance=float(hd),apo_GLU_atom=foreign[int(ai)]['label_atom_id'],apo_distance=float(ad)))
            arg=[s for s in shared if s['holo_label_seq']=='96' and s['residue']=='ARG' and s['protein_atom'] in ('NH1','NH2') and s['apo_GLU_atom'] in ('O','OXT') and s['holo_ZK1_atom'] in ('OAA','OAB')]
            support=[s for s in shared if (s['holo_label_seq'],s['residue']) in (('61','TYR'),('89','PRO'))]
            proved={s['protein_atom'] for s in arg}=={'NH1','NH2'} and {s['residue'] for s in support}=={'TYR','PRO'}
            if not proved:reasons.append('Designated conserved orthosteric recognition pattern not fully observed');continue
            witnesses.append(dict(component='GLU',source_version=m['apo_asset'],model='1',assembly='ASU',chain_instance=env['chain_instance'],source_asym_id=op['source_asym_id'],source_auth_asym_id=op['source_auth_asym_id'],auth_seq=str(env['auth_seq']),operator=op,observed_heavy_atoms=10,positive_occupancies=sorted({r['occupancy'] for r in foreign}),unambiguous_atom_identities={r['label_atom_id']:r['type_symbol'] for r in foreign},independent_nonpolymer=True,conserved_ARG96_recognition=arg,other_designated_pocket_residues=support,all_shared_native_contact_atoms=shared,mechanism_evidence=approval['primary_sources']))
        accepted=bool(witnesses) and not reasons
        rec=copy.deepcopy(old)
        if accepted:
            rec.update(collection_status='明确不符合',site_occupancy_status='OCCUPIED',occupancy_review_reasons=['CURATED_GLUA2_ZK1_GLU_COMPETITOR_IN_SPECIFIED_ORTHOSTERIC_SITE'],assessment_revision='native_relation_curated_glua2_competition_case_20261021',
                definite_problems=list(old['definite_problems'])+['Current apo comparison has independently observed glutamate occupying the mapped GluA2 ZK200775 orthosteric site; retain as competitor-bound cross-state.'],
                curated_competition_evidence=dict(scope_ref=str((out/'approved_case_scope.json').relative_to(a.root)),witnesses=witnesses,original_site_occupancy_status=old['site_occupancy_status'],original_assessment_ref=row['assessment_ref'],preserve_original_structure_and_bound_cross_state=True))
        assert rec['chemical_review_signals']==old['chemical_review_signals'] and rec['graph_status']==old['graph_status']
        assessments.append(rec);proofs.append(dict(candidate_id=cid,old_assessment_ref=row['assessment_ref'],metadata_ref=row['metadata_ref'],audit_ref=row['audit_ref'],before='候选待确认',after=rec['collection_status'],witnesses=witnesses,unresolved=reasons))
        for name in ('metadata.json','apo_protein.cif','holo_protein.cif','ligand_observed.cif','residue_mapping.tsv'):
            f=folder/name;s=f.stat();files[str(f)]=[s.st_ino,s.st_size,s.st_mtime_ns]
    for path,old in files.items():s=Path(path).stat();assert [s.st_ino,s.st_size,s.st_mtime_ns]==old
    report=dict(completed_at=stamp(),reviewed=29,classification_counts=dict(collections.Counter(x['collection_status'] for x in assessments)),records=assessments,scope='Approved GluA2/ZK1/free-GLU orthosteric case only, no generic role classifier or structure edit.')
    publish_json(out/'assessment.json',report);publish_json(out/'proofs.json',dict(completed_at=stamp(),records=proofs,original_file_states_unchanged=len(files),distinct_existing_versions=len(assets),native_coordinate_replays=0,cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024));print(json.dumps({k:v for k,v in report.items() if k!='records'},ensure_ascii=False))


if __name__=='__main__':main()
