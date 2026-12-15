"""Check label units, stereochemistry and the public-table to PT matching path."""
import csv
import json
from pathlib import Path
import sys
import zipfile

import pytest
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from match_experimental_affinity_sources import chemistry_match, parse_measurements, run, sequence_match
from prepare_experimental_affinity_queries import molecule_keys
from audit_experimental_affinity_candidates import audit


@pytest.mark.parametrize('text,p,relation', [('Kd=10nM', 8., '='), ('Ki=0.5uM', 6.30103, '='),
                                           ('IC50=>10000nM', 5., '>'), ('Kd=<1e+2nM', 7., '<')])
def test_units_and_bounds(text, p, relation):
    row = list(parse_measurements(text))[0]
    assert row['p_value'] == pytest.approx(p, abs=1e-5)
    assert row['relation'] == relation


def test_stereo_and_wrong_target_rejected():
    a = molecule_keys(Chem.MolFromSmiles('C[C@H](O)Cl'))
    b = molecule_keys(Chem.MolFromSmiles('C[C@@H](O)Cl'))
    assert chemistry_match(a, b)[0] == 'stereo_conflict_or_unspecified'
    assert not sequence_match('A' * 50, 'G' * 50)
    assert not list(parse_measurements('EC50=10nM'))


def test_public_tables_keep_old_labels_and_add_correct_pairs(tmp_path):
    from argparse import Namespace
    raw = tmp_path / 'raw'
    raw.mkdir()
    transfer = raw / 'bindingdb_local_transfer'
    transfer.mkdir()
    ccd = tmp_path / 'ccd_identity'
    ccd.mkdir()
    (ccd / 'ABC.json').write_text(json.dumps(dict(rcsb_chem_comp_descriptor=dict(SMILES_stereo='CCO'))))
    molecule = molecule_keys(Chem.MolFromSmiles('CCO'))
    queries = []
    for uid, old in [('old', True), ('new', False)]:
        queries.append(dict(molecule, root='/published/pt', index=len(queries), sample_uid=uid,
                            raw_sample_id=uid, ligand_identity_uid='lig', query_status='ready',
                            system_key='same', holo_pdb='1abc', holo_sequences={'A': 'A' * 50}))
    qpath = tmp_path / 'queries.jsonl'
    qpath.write_text(''.join(json.dumps(q) + '\n' for q in queries))
    oldpath = tmp_path / 'old.json'
    oldpath.write_text(json.dumps(dict(rows=[dict(sample_uid='old', pdb='1abc', raw_sample_id='old',
                                                  ligand_identity_uid='lig', endpoint='Ki', type_class_id=1,
                                                  p_value=6., pt_root='/old', pt_index=99)])))
    columns = ['pdb_ids', 'ligand_ids_or_files', 'uniprot_ids', 'receptor_sequences',
               'receptor_chains', 'binding_site_codes', 'pubmed_ids', 'ligand_chains',
               'affinity_manuals', 'affinity_bindingdbs', 'affinity_binding_moads', 'affinity_pdbbind_cns']
    with (raw / 'BioLiP_PDB_affinity.tsv').open('w', newline='') as f:
        writer = csv.DictWriter(f, columns, delimiter='\t')
        writer.writeheader()
        writer.writerow(dict(pdb_ids='1abc', ligand_ids_or_files='ABC', receptor_sequences='A' * 50,
                              receptor_chains='A', binding_site_codes='BS01', ligand_chains='B',
                              affinity_manuals='IC50=10nM'))
    def zipped(name, fields, rows):
        import io
        f = io.StringIO()
        writer = csv.DictWriter(f, fields, delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)
        with zipfile.ZipFile(transfer / name, 'w') as z:
            z.writestr('table.tsv', f.getvalue())
    zipped('BindingDB_Assays_202610_tsv.zip', ['ENTRYID', 'ASSAYID', 'DESCRIPTION'],
           [dict(ENTRYID='1', ASSAYID='1', DESCRIPTION='cell viability IC50')])
    zipped('BindingDB_rsid_eaids_202610_tsv.zip', ['REACTANT_SET_ID', 'ENTRYID_ASSAYID'],
           [dict(REACTANT_SET_ID='42', ENTRYID_ASSAYID='1_1')])
    zipped('BindingDB_All_202610_tsv.zip', ['BindingDB Reactant_set_id', 'Ligand InChI Key',
           'Ligand SMILES', 'BindingDB Target Chain Sequence 1', 'IC50 (nM)'],
           [{'BindingDB Reactant_set_id': '42', 'Ligand InChI Key': molecule['inchikey'],
             'Ligand SMILES': 'CCO', 'BindingDB Target Chain Sequence 1': 'A' * 50, 'IC50 (nM)': '1'}])
    out = tmp_path / 'matches'
    run(Namespace(queries=qpath, task_dir=tmp_path, old_manifest=oldpath, output_dir=out))
    rows = {r['sample_uid']: r for r in json.loads((out / 'candidate_manifest.json').read_text())['rows']}
    assert rows['old']['p_value'] == 6. and rows['old']['pt_index'] == 0
    assert rows['new']['p_value'] == 8. and rows['new']['type_class_id'] == 2
    summary = json.loads((out / 'summary.json').read_text())
    assert summary['coverage']['new_labeled_pt'] == 1
    assert summary['source_counts']['bindingdb_cellular_ic50_preserved_outside_training'] == 1
    verified = audit(qpath, out / 'candidate_manifest.json', oldpath,
                     out / 'matched_measurements.jsonl', tmp_path / 'audit')
    assert verified['preserved_old_uid_labels'] == 1
    assert verified['new_labeled_pt'] == 1
    assert verified['training_ready'] is False
