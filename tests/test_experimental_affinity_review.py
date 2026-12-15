from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from review_experimental_affinity_measurements import matching_context, group_spread, CELLULAR


def record(value=7., article='12345678', assay='1_2'):
    return dict(system_key='x', endpoint='IC50', relation='=', p_value=value,
                provenance=dict(pubmed=article, assay_id=assay, assay_description='enzyme inhibition'))


def test_context_requires_same_article_endpoint_value_and_target():
    rec = record()
    assert matching_context(rec, [record()])['assay_id']=='1_2'
    assert matching_context(rec, [record(article='98765432')])['status']=='NO_CONFIRMED_ASSAY'
    assert matching_context(rec, [record(value=7.1)])['status']=='NO_CONFIRMED_ASSAY'
    other = record(); other['system_key']='other'
    assert matching_context(rec, [other])['status']=='NO_CONFIRMED_ASSAY'


def test_multiple_assays_do_not_manufacture_unique_context():
    result = matching_context(record(), [record(), record(assay='1_3')])
    assert result['status']=='AMBIGUOUS_ASSAY'
    assert 'assay_description' not in result


def test_spread_not_averaged_and_cellular_not_binding_assay():
    result = group_spread([record(value=5), record(value=8, assay='3_4')])
    assert result['spread']==3 and result['interpretation']=='MULTIPLE_ASSAYS_NOT_AVERAGED'
    assert 'average' not in result
    assert CELLULAR.search('cell viability IC50')
    assert not CELLULAR.search('Purified kinase inhibition assay')


def test_full_review_keeps_old_values_and_flags_imported_cellular_ic50(tmp_path):
    import csv
    import io
    import json
    import zipfile
    from argparse import Namespace
    from rdkit import Chem
    from prepare_experimental_affinity_queries import molecule_keys
    from review_experimental_affinity_measurements import run
    task = tmp_path/'task'
    for path in ('matches', 'queries', 'raw/bindingdb_local_transfer'):
        (task/path).mkdir(parents=True)
    old = dict(sample_uid='old', endpoint='Kd', p_value=6., type_class_id=0, raw_affinity='Kd=1uM')
    oldpath = task/'old.json'; oldpath.write_text(json.dumps(dict(rows=[old])))
    new = dict(sample_uid='new', label_source='BioLiP:affinity_manuals', source_record='bio1',
               endpoint='IC50', p_value=8., relation='=', type_class_id=2, raw_affinity='IC50=10nM',
               label_provenance=dict(pubmed='12345678'), quality_flags=[])
    (task/'matches/candidate_manifest.json').write_text(json.dumps(dict(
        rows=[old, new], old_manifest=str(oldpath), training_ready=False)))
    q = dict(molecule_keys(Chem.MolFromSmiles('CCO')), sample_uid='new', system_key='x',
             holo_sequences=dict(A='A'*50))
    (task/'queries/pt_queries.jsonl').write_text(json.dumps(q)+'\n')
    measurement = dict(system_key='x', source=new['label_source'], source_record='bio1', endpoint='IC50',
                       p_value=8., relation='=', provenance=dict(pubmed='12345678'))
    (task/'matches/matched_measurements.jsonl').write_text(json.dumps(measurement)+'\n')
    def zipped(name, rows):
        f = io.StringIO(); writer = csv.DictWriter(f, list(rows[0]), delimiter='\t')
        writer.writeheader(); writer.writerows(rows)
        with zipfile.ZipFile(task/'raw/bindingdb_local_transfer'/name, 'w') as z:
            z.writestr('table.tsv', f.getvalue())
    zipped('BindingDB_Assays_202610_tsv.zip', [dict(ENTRYID='1', ASSAYID='2', DESCRIPTION='cell viability IC50')])
    zipped('BindingDB_rsid_eaids_202610_tsv.zip', [dict(REACTANT_SET_ID='42', ENTRYID_ASSAYID='1_2')])
    zipped('BindingDB_All_202610_tsv.zip', [{'BindingDB Reactant_set_id':'42',
        'Ligand InChI Key':q['inchikey'], 'Ligand SMILES':'CCO', 'PMID':'12345678', 'IC50 (nM)':'10',
        'BindingDB Target Chain Sequence 1':'A'*50}])
    out = tmp_path/'review'
    result = run(Namespace(task_dir=task, output_dir=out))
    rows = json.loads((out/'reviewed_candidate_manifest.json').read_text())['rows']
    assert rows[0] == old and rows[1]['p_value']==8.
    assert rows[1]['assay_context_status']=='KNOWN_CELLULAR_REQUIRES_REPLACEMENT'
    assert result['supplemental_assay_records']==1 and result['training_ready'] is False
    proposed = json.loads((out/'proposed_admission_manifest.json').read_text())
    assert proposed['rows']==[old] and result['excluded_new_cellular_measurements']==1
