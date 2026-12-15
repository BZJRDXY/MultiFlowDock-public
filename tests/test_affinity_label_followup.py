import json
from pathlib import Path
import sys
from argparse import Namespace

import pytest
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from probe_chembl_affinity import API, assay_disposition, measurement, probe, recheck_selection, select_systems
from prepare_experimental_affinity_queries import molecule_keys
from prepare_affinity_label_followup import publish, incremental_queries
from multiflowdock.data_v2.affinity import labeled_rows


def query(uid='new', family='CryptoBench'):
    return dict(molecule_keys(Chem.MolFromSmiles('CCO')), root='/'+family, family=family,
        sample_uid=uid, query_status='ready', system_key=uid, holo_sequences={'A': 'A'*50})


def test_selection_is_unique_system_stratified_and_excludes_old():
    queries = [query('old'), query('a','APObind'), query('b','Apo2Mol'), query('c','CryptoBench')]
    queries.append(dict(queries[1], sample_uid='a_variant'))
    chosen, n = select_systems(queries, {'old'}, 3)
    assert n == 3 and len(chosen) == 3
    assert len(chosen[0]['sample_uids']) == 2
    assert {x['family'] for x in chosen} == {'APObind','Apo2Mol','CryptoBench'}


@pytest.mark.parametrize('unit,value,p', [('nM','10',8),('uM','1',6),('M','1e-8',8)])
def test_chembl_units(unit,value,p):
    assert measurement(dict(standard_type='Kd',standard_relation='=',standard_units=unit,standard_value=value))['p_value']==pytest.approx(p)


def test_endpoint_bounds_and_assay_semantics():
    assert measurement(dict(standard_type='EC50',standard_value='1',standard_units='nM')) is None
    assert measurement(dict(standard_type='IC50',standard_relation='<',standard_value='1',standard_units='nM'))['relation']=='<'
    assert assay_disposition({},dict(assay_type='F'))=='NON_BINDING_ASSAY'
    assert assay_disposition({},dict(assay_type='B',description='cell proliferation'))=='KNOWN_CELLULAR'
    assert assay_disposition({},dict(assay_type='B'))=='BINDING'
    assert assay_disposition({}, {})=='ASSAY_CONTEXT_UNRESOLVED'


def test_recheck_selects_union_not_all_completed(tmp_path):
    systems = [dict(query=query(k), sample_uids=[k], family='CryptoBench')
               for k in ('good', 'retry', 'molecule', 'activity')]
    (tmp_path/'selection.json').write_text(json.dumps(dict(systems=systems, available_unlabeled_systems=99)))
    (tmp_path/'systems').mkdir()
    for key, status, counts in [('good','COMPLETE',{}), ('retry','SOURCE_RETRY_REQUIRED',{'activity_budget_truncated':1}),
                                ('molecule','COMPLETE',{'molecule_budget_truncated':1}),
                                ('activity','COMPLETE',{'activity_budget_truncated':1})]:
        (tmp_path/'systems'/f'{key}.json').write_text(json.dumps(dict(status=status,counts=counts)))
    selected, available = recheck_selection(tmp_path)
    assert [s['query']['system_key'] for s in selected] == ['retry','molecule','activity']
    assert available == 99


def test_previous_api_cache_is_read_only(tmp_path, monkeypatch):
    import hashlib
    import requests
    previous=tmp_path/'previous';previous.mkdir()
    url=requests.Request('GET','https://www.ebi.ac.uk/chembl/api/data/target/T.json').prepare().url
    cached=previous/(hashlib.sha256(url.encode()).hexdigest()+'.json')
    cached.write_text(json.dumps({'response':{'target_type':'SINGLE PROTEIN'}}))
    before=cached.read_bytes()
    monkeypatch.setattr(requests, 'get', lambda *a, **kw: pytest.fail('cache should avoid network'))
    assert API(tmp_path/'new', previous).get('target/T.json')['target_type']=='SINGLE PROTEIN'
    assert cached.read_bytes()==before and list((tmp_path/'new').iterdir())==[]


def test_probe_optional_caps_preserve_old_defaults():
    class EmptyAPI:
        def __init__(self):self.caps=[]
        def collection(self,resource,key,cap,**params):
            self.caps.append(cap)
            return ([],False) if resource=='activity' else ([dict(molecule_chembl_id='M',molecule_structures={'canonical_smiles':'CCO'})],False)
    system=dict(query=query(),sample_uids=['new'],family='CryptoBench')
    api=EmptyAPI();probe(system,api)
    assert api.caps==[30,300]
    api=EmptyAPI();probe(system,api,molecule_cap=100,activity_cap=2000)
    assert api.caps==[100,2000]


def test_recheck_does_not_count_previous_candidate_twice(tmp_path, monkeypatch):
    import probe_chembl_affinity as module
    from collections import Counter
    pilot=tmp_path/'pilot';pilot.mkdir();(pilot/'systems').mkdir()
    system=dict(query=query('s'),sample_uids=['s'],family='CryptoBench')
    (pilot/'selection.json').write_text(json.dumps(dict(systems=[system],available_unlabeled_systems=1)))
    (pilot/'systems/s.json').write_text(json.dumps(dict(status='SOURCE_RETRY_REQUIRED',counts={})))
    rec=dict(system_key='s',source_record='1',endpoint='Ki',relation='=',p_value=8.,
             quality_flags=[],provenance={},disposition='BINDING')
    (pilot/'matched_measurements.jsonl').write_text(json.dumps(rec)+'\n')
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps(dict(rows=[])))
    ledger=tmp_path/'ledger.jsonl';ledger.write_text('')
    monkeypatch.setattr(module,'probe',lambda *a:dict(system_key='s',status='COMPLETE',
        records=[dict(rec,quality_flags=[]),dict(rec,quality_flags=[])],counts=Counter(raw_activity_records=2)))
    summary=module.run(Namespace(queries=tmp_path/'unused',candidate_manifest=manifest,
        existing_ledger=ledger,output_dir=tmp_path/'new',recheck_pilot=pilot,
        systems=200,workers=1,molecule_cap=100,activity_cap=2000))
    assert summary['eligible_measurement_records']==1
    assert summary['new_activity_ids']==0 and summary['new_covered_systems']==0
    assert summary['potentially_new_labeled_pt']==0
    assert not summary['training_ready'] and not summary['training_started']


def test_probe_validates_chemistry_and_target():
    class FakeAPI:
        def collection(self, resource, key, cap, **params):
            if resource=='molecule':
                return [dict(molecule_chembl_id='M',molecule_structures={'canonical_smiles':'CCO'})],False
            return [dict(activity_id=1,molecule_chembl_id='M',target_chembl_id='T',assay_chembl_id='A',
                         standard_type='Kd',standard_value='10',standard_units='nM',standard_relation='=')],False
        def get(self,path,**params):
            if path.startswith('target/'):return {'target_components':[dict(component_id=1,component_type='PROTEIN')],'target_type':'SINGLE PROTEIN'}
            if path.startswith('target_component/'):return {'sequence':'A'*50}
            return {'assay_type':'B','confidence_score':9}
    q=query();s=dict(query=q,family='CryptoBench',sample_uids=['new'])
    result=probe(s,FakeAPI())
    assert result['status']=='COMPLETE' and len(result['records'])==1
    assert result['records'][0]['p_value']==8
    s['query']=dict(q,holo_sequences={'A':'G'*50})
    assert probe(s,FakeAPI())['counts']['target_not_matched']==1


def test_multisource_publisher_preserves_old_outside_query_population(tmp_path):
    root=tmp_path/'pt';root.mkdir()
    (root/'root_manifest.json').write_text(json.dumps({'samples':[{'sample_uid':'old'},{'sample_uid':'new'}]}))
    old=dict(sample_uid='old',pt_root=str(root),pt_index=0,endpoint='Ki',type_class_id=1,p_value=6.,
             raw_affinity='Ki=1uM',identity_status='pdb_id_only',split='train')
    new=dict(sample_uid='new',pt_root=str(root),pt_index=1,endpoint='IC50',type_class_id=2,p_value=8.,
             identity_status='experimental_ligand_and_holo_receptor_match',split='train',relation='=',
             label_source='ChEMBL',source_record='1',label_provenance={'assay_id':'A'},
             assay_context_status='ASSAY_CONTEXT_UNRESOLVED')
    op=tmp_path/'old.json';op.write_text(json.dumps(dict(schema='terminal_affinity_labeled_pt_v1',identity_policy='pdb_id_only',split_scope='all_labeled_training_only',rows=[old])))
    pp=tmp_path/'proposed.json';pp.write_text(json.dumps(dict(rows=[new])))
    summary=publish(pp,op,tmp_path/'release')
    assert summary['labeled_pt']==2 and summary['old_numeric_labels_changed']==0
    meta,rows=labeled_rows(tmp_path/'release/manifest.json')
    assert rows[0]==old and meta['training_started'] is False
    meta['training_ready']=False
    bad=tmp_path/'bad.json';bad.write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='CONTRACT_NOT_APPROVED'):labeled_rows(bad)
    meta['training_ready']=True;meta['rows'][1]['assay_context_status']='KNOWN_CELLULAR_REQUIRES_REPLACEMENT'
    bad.write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='KNOWN_CELLULAR'):labeled_rows(bad)


def test_source_failures_are_not_zero_hit():
    class Broken:
        def collection(self,*a,**k):raise RuntimeError('SOURCE_RETRY_REQUIRED:timeout')
    q=query()
    result=probe(dict(query=q,family='CryptoBench',sample_uids=['new']),Broken())
    assert result['status']=='SOURCE_RETRY_REQUIRED' and result['errors']


def test_incremental_registry_dedup_and_previous_uid_exclusion(tmp_path,monkeypatch):
    root=tmp_path/'pt';root.mkdir()
    (root/'root_manifest.json').write_text(json.dumps(dict(samples=[dict(sample_uid='old',raw_sample_id='old'),dict(sample_uid='new',raw_sample_id='new')])))
    registry=tmp_path/'registry.json';registry.write_text(json.dumps(dict(roots=[dict(pt_root=str(root),sample_n=2)])))
    queries=tmp_path/'queries.jsonl';queries.write_text(json.dumps(dict(sample_uid='old'))+'\n')
    old=tmp_path/'old.json';old.write_text(json.dumps(dict(rows=[])))
    monkeypatch.setattr('prepare_affinity_label_followup.extract',lambda r:dict(r,query_status='ready'))
    s=incremental_queries(queries,registry,old,tmp_path/'inc')
    assert s['new_pt']==1 and s['counts']['ready']==1
