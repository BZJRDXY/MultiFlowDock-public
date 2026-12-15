"""Frozen GluA2/ZK1 versus observed GLU site witnesses, without assigning labels."""
import argparse
import collections
import csv
import json
from pathlib import Path
import resource
import time
import gemmi
from scipy.spatial import cKDTree
import extract_pilot as ex
import review_pilot_relations as rv
from acquire_sources import publish_json,stamp


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--work',type=Path,required=True);a=p.parse_args();cpu=time.process_time();start=time.monotonic();out=a.work/'glua2_competition';out.mkdir(exist_ok=False)
    current=read(a.work/'trace/current88_membership.json')['records'];cohort=[]
    for row in current:
        if row['collection_status']!='候选待确认':continue
        rec=next(x for x in read(a.root/row['assessment_ref'])['records'] if x['candidate_id']==row['candidate_id'])
        if rec.get('site_mapping_evidence',{}).get('complete_visible_selected_site') and rec.get('occupancy_review_reasons')==['FOREIGN_SITE_COMPONENT_ROLE_UNCONFIRMED']:
            m=read(a.root/row['metadata_ref']);assert m['source_record']['annotation']['ligand_ccd_code']=='ZK1'
            cohort.append(dict(row,apo_asset=m['apo_asset'],holo_asset=m['holo_asset'],target_ccd='ZK1',current_shared_accessions=sorted(set().union(*(set(x['shared_uniprot']) for x in rec['protein_identity_annotations'])))))
    assert len(cohort)==29
    publish_json(out/'cohort29.json',dict(frozen_at=stamp(),records=cohort,scope='Fixed current candidates only, before new native role decisions. No UNKNOWN is changed by this witness script.'))
    selected=[];used=set()
    for row in cohort:
        if row['apo_asset'] not in used:selected.append(row);used.add(row['apo_asset'])
        if len(selected)==2:break
    publish_json(out/'selection2.json',dict(frozen_at=stamp(),records=selected,selection='First two distinct exact apo source assets, no replacement by new outcomes'))
    records=[]
    for row in selected:
        m=read(a.root/row['metadata_ref']);rec=next(x for x in read(a.root/row['assessment_ref'])['records'] if x['candidate_id']==row['candidate_id']);folder=(a.root/row['metadata_ref']).parent
        hp,_=ex.conformer(ex.atom_rows(gemmi.cif.read(str(folder/'holo_protein.cif')).sole_block()));ap,_=ex.conformer(ex.atom_rows(gemmi.cif.read(str(folder/'apo_protein.cif')).sole_block()));target=ex.heavy(ex.atom_rows(gemmi.cif.read(str(folder/'ligand_observed.cif')).sole_block()));hb=rv.raw_block(str(a.root/m['holo_asset']));ab=rv.raw_block(str(a.root/m['apo_asset']));araw=ex.atom_rows(ab)
        with (folder/'residue_mapping.tsv').open() as f:maps=list(csv.DictReader(f,delimiter='\t'))
        mapping={(r['holo_chain_instance'],r['holo_label_seq']):r for r in maps if r['correspondence']!='missing'};alook={(r['label_asym_id'],r['label_seq_id'],r['label_atom_id']):r for r in ap};tree=cKDTree(ex.xyz(target));witness=[]
        for env in rec['mapped_site_environment']:
            if env['component']!='GLU' or env.get('environment_role')=='structural_receptor_polymer':continue
            op=m['apo_assembly']['operators'][env['chain_instance']];foreign=[r for r in araw if r['label_asym_id']==op['source_asym_id'] and r['auth_seq_id']==str(env['auth_seq']) and r['label_comp_id']=='GLU' and r.get('pdbx_PDB_model_num','1')==m['apo_assembly']['model']];foreign,alts=ex.conformer(foreign);foreign=ex.heavy(foreign)
            transformed=[]
            for raw in foreign:
                v=dict(raw);xyz=__import__('numpy').array(op['rotation'])@ex.xyz([raw])[0]+__import__('numpy').array(op['translation'])
                for k,value in zip('xyz',xyz):v['Cartn_'+k]=str(value)
                transformed.append(v)
            ftree=cKDTree(ex.xyz(transformed));shared=[]
            for h in ex.heavy(hp):
                mr=mapping.get((h['label_asym_id'],h['label_seq_id']))
                if mr is None or mr['correspondence']!='exact':continue
                other=alook.get((mr['apo_chain_instance'],mr['apo_label_seq'],h['label_atom_id']))
                if other is None:continue
                hd,hi=tree.query(ex.xyz([h])[0]);ad,ai=ftree.query(ex.xyz([other])[0])
                if hd<=4.5 and ad<=4.5:shared.append(dict(holo_chain=h['label_asym_id'],holo_label_seq=h['label_seq_id'],holo_auth_seq=h['auth_seq_id'],apo_chain=other['label_asym_id'],apo_label_seq=other['label_seq_id'],apo_auth_seq=other['auth_seq_id'],protein_comp=h['label_comp_id'],protein_atom=h['label_atom_id'],holo_target_atom=target[int(hi)]['label_atom_id'],holo_target_distance_angstrom=float(hd),apo_GLU_atom=transformed[int(ai)]['label_atom_id'],apo_GLU_distance_angstrom=float(ad)))
            witness.append(dict(component='GLU',foreign_chain_instance=env['chain_instance'],source_asym_id=op['source_asym_id'],auth_seq=env['auth_seq'],source_model=m['apo_assembly']['model'],assembly=m['apo_assembly']['assembly_id'],operator=op,observed_heavy_atoms=len(foreign),native_label_seq_ids=sorted({r['label_seq_id'] for r in foreign}),native_occupancies=sorted({r.get('occupancy') for r in foreign}),altlocs=alts,shared_direct_contact_atoms=shared,shared_ARG_contact_atoms=[s for s in shared if s['protein_comp']=='ARG' and s['protein_atom'] in ('NE','NH1','NH2')]))
        records.append(dict(candidate_id=row['candidate_id'],holo_asset=m['holo_asset'],apo_asset=m['apo_asset'],holo_model=m['holo_assembly']['model'],apo_model=m['apo_assembly']['model'],source_query_author=m['source_record']['query_auth_chain'],chain_mapping=m['chain_mapping'],protein_identity_annotations=rec['protein_identity_annotations'],current_site=rec['site_occupancy_status'],site_mapping_evidence=rec['site_mapping_evidence'],holo_citation=hb.get_mmcif_category('_citation.'),apo_citation=ab.get_mmcif_category('_citation.'),foreign_witnesses=witness))
    report=dict(completed_at=stamp(),cohort_relations=29,distinct_apo_versions=len({x['apo_asset'] for x in cohort}),cohort_shared_accession_counts=dict(collections.Counter(tuple(x['current_shared_accessions']) for x in cohort)) if False else [{'accessions':list(k),'count':v} for k,v in collections.Counter(tuple(x['current_shared_accessions']) for x in cohort).items()],native_witness_records=records,cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,scope='Two frozen native site witnesses only.4.5A is the existing contact-reporting radius, not a new competition classifier. Same-assembly co-occurrence/name/title alone is not role evidence. No labels or structures changed.')
    publish_json(out/'native_witness2.json',report);print(json.dumps({k:v for k,v in report.items() if k!='native_witness_records'},ensure_ascii=False))


if __name__=='__main__':main()
