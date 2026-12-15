"""Read an existing peptide-bound HIV protease witness; no classification changes."""
import csv
import json
from pathlib import Path
import sys
import time

import gemmi
from scipy.spatial import cKDTree
import extract_pilot as ex
from acquire_sources import publish_json, stamp


def main():
    root, work, out = map(Path, sys.argv[1:4])
    start=time.process_time()
    triage=json.loads((work/'continuation_20261023_1345/triage/triage.json').read_text())
    group=next(x for x in triage['subgroups'] if x['category']=='environment' and x['source']=='AHoJ-DB' and x['role_kinds']==['other_polymer_context'])
    cases=[]
    for row in group['examples']:
        m=json.loads((root/row['metadata_ref']).read_text());folder=(root/row['metadata_ref']).parent
        assert m['apo_asset']=='structures/raw_mmcif/4faf_v1-2.cif.gz'
        import gzip
        with gzip.open(root/m['apo_asset'],'rt',encoding='utf-8') as f:b=gemmi.cif.read_string(f.read()).sole_block()
        raw=ex.atom_rows(b);peptide=[v for v in raw if v['label_asym_id']=='C' and v.get('pdbx_PDB_model_num','1')=='1']
        hp,_=ex.conformer(ex.atom_rows(gemmi.cif.read(str(folder/'holo_protein.cif')).sole_block()))
        ap,_=ex.conformer(ex.atom_rows(gemmi.cif.read(str(folder/'apo_protein.cif')).sole_block()))
        ligand=ex.heavy(ex.atom_rows(gemmi.cif.read(str(folder/'ligand_observed.cif')).sole_block()))
        target=cKDTree(ex.xyz(ligand));foreign=cKDTree(ex.xyz(ex.heavy(peptide)))
        maps=list(csv.DictReader((folder/'residue_mapping.tsv').open(),delimiter='\t'))
        mapping={(v['holo_chain_instance'],v['holo_label_seq']):v for v in maps if v['correspondence']!='missing'}
        lookup={(v['label_asym_id'],v['label_seq_id'],v['label_atom_id']):v for v in ap};shared=[]
        for h in ex.heavy(hp):
            mp=mapping.get((h['label_asym_id'],h['label_seq_id']))
            if not mp:continue
            a=lookup.get((mp['apo_chain_instance'],mp['apo_label_seq'],h['label_atom_id']))
            if a is None:continue
            hd,hi=target.query(ex.xyz([h])[0]);ad,ai=foreign.query(ex.xyz([a])[0])
            if hd<=4.5 and ad<=4.5:shared.append(dict(holo_chain=h['label_asym_id'],apo_chain=a['label_asym_id'],holo_label_seq=h['label_seq_id'],apo_label_seq=a['label_seq_id'],holo_residue=h['label_comp_id'],apo_residue=a['label_comp_id'],protein_atom=h['label_atom_id'],holo_distance=float(hd),apo_distance=float(ad),peptide_seq=ex.heavy(peptide)[int(ai)]['label_seq_id'],peptide_atom=ex.heavy(peptide)[int(ai)]['label_atom_id']))
        cases.append(dict(candidate_id=row['candidate_id'],metadata_ref=row['metadata_ref'],source_versions=[m['holo_asset'],m['apo_asset']],apo_assembly=m['apo_assembly'],chain_mapping=m['chain_mapping'],peptide_observed_residues=sorted({(v['label_seq_id'],v['label_comp_id']) for v in peptide},key=lambda x:int(x[0])),peptide_observed_atoms=len(peptide),peptide_heavy_atoms=len(ex.heavy(peptide)),occupancies=sorted({v['occupancy'] for v in peptide}),altlocs=sorted({v['label_alt_id'] for v in peptide}),native_entity_description=b.get_mmcif_category('_entity.'),shared_recognition_atoms=shared))
    out.mkdir(exist_ok=False)
    receipt=dict(completed_at=stamp(),records=cases,scientific_updates=0,cpu_seconds=time.process_time()-start,scope='Exact existing4faf_v1-2 peptide chainC and current3spk target witnesses only. Does not classify other peptides, ions or assemblies.')
    publish_json(out/'native_witness2.json',receipt)
    print(json.dumps([dict(candidate_id=x['candidate_id'],peptide=x['peptide_observed_residues'],heavy_atoms=x['peptide_heavy_atoms'],shared_pairs=sorted({(v['holo_chain'],v['holo_label_seq'],v['protein_atom'],v['apo_residue']) for v in x['shared_recognition_atoms']})) for x in cases],ensure_ascii=False),flush=True)


if __name__=='__main__':main()
