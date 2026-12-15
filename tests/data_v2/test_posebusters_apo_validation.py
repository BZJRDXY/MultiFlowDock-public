from tools import run_posebusters_apo_validation as pb


def test_known_screen_empty_does_not_search(tmp_path, monkeypatch):
    monkeypatch.setattr(pb.val, 'load_holo_files', lambda *a: {})
    candidate = {'sequence_pocket_eligible': True,
                 'component_screen': {'component_review_required': False}}
    monkeypatch.setattr(pb, 'review_entry', lambda *a: [dict(candidate)])
    monkeypatch.setattr(pb, '_quality_sort_key', lambda r: 0)
    monkeypatch.setattr(pb, 'search_sequence', lambda *a: (_ for _ in ()).throw(AssertionError()))
    row = dict(target_pdb_id='1abc', case_id='1ABC_XYZ', issues=[], protein_path='a', ligand_path='b')
    result = pb.process_target(row, [{'apo_pdb_id': '2abc'}], lambda x: x, tmp_path, 20)
    assert result['state'] == 'PROVISIONAL_SELECTED'
    assert result['selected']['discovery_source'] == 'PLINDER'


def test_missing_links_search_and_failure_retained(tmp_path, monkeypatch):
    monkeypatch.setattr(pb.val, 'load_holo_files', lambda *a: {})
    monkeypatch.setattr(pb, 'contact_sequences', lambda h: ['ACDE'])
    monkeypatch.setattr(pb, 'search_sequence', lambda *a: {'result_set': [{'identifier':'2ABC'}]})
    def fail(*args):
        raise OSError('download failed')
    monkeypatch.setattr(pb, 'review_entry', fail)
    row = dict(target_pdb_id='1abc', case_id='1ABC_XYZ', issues=[], protein_path='a', ligand_path='b')
    result = pb.process_target(row, [], lambda x: x, tmp_path, 20)
    assert result['state'] == 'INCOMPLETE_ERRORS'
    assert result['errors']


def test_replacement_never_substitutes_old_holo(tmp_path, monkeypatch):
    monkeypatch.setattr(pb, 'replacement_review', lambda r: {'coordinates_substituted': False})
    monkeypatch.setattr(pb.val, 'load_holo_files', lambda *a: (_ for _ in ()).throw(AssertionError()))
    row = dict(target_pdb_id='8j79', issues=['MISSING'])
    result = pb.process_target(row, [], lambda x: x, tmp_path, 20)
    assert result['state'] == 'TARGET_REFERENCE_REVIEW_REQUIRED'
    assert result['selected'] is None


def test_pdbbind_loader_still_routes_original_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(pb.val, 'load_holo_files', lambda p, l: (p.name, l.name))
    assert pb.val._load_holo([tmp_path], '1abc') == ('1abc_protein.pdb', '1abc_ligand.sdf')
