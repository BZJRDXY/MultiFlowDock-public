import io
import urllib.error

import pytest

from tools import expand_experimental_apo_candidates as expansion
from tools.expand_experimental_apo_candidates import entry_ids, search_payload


def test_search_experimental_only_and_bounded():
    payload = search_payload('ACDEFGHIKLMNPQRSTVWY', 21)
    assert payload['return_type'] == 'entry'
    assert payload['request_options']['results_content_type'] == ['experimental']
    assert payload['request_options']['paginate']['rows'] == 21
    assert payload['query']['parameters']['identity_cutoff'] == .95


def test_entry_budget_deduplicates_excludes_holo_and_balances_chains():
    searches = [dict(result_set=[dict(identifier=x) for x in ids]) for ids in
                [['1ABC', '2ABC', '3ABC'], ['4ABC', '2ABC', '5ABC']]]
    assert entry_ids(searches, '1abc', 3) == ['4abc', '2abc', '3abc']


def test_search_empty_is_not_an_error():
    assert entry_ids([{'result_set': []}], '1abc', 20) == []


def test_component_connections_bind_exact_residue_and_preserve_symmetry():
    from tools.expand_experimental_apo_candidates import component_deposition_evidence
    connection = dict(conn_type_id='metalc', ptnr1_label_asym_id='Z',
                      ptnr1_auth_seq_id='5', ptnr1_label_comp_id='ZN',
                      ptnr1_symmetry='2_555', pdbx_ptnr1_PDB_ins_code='A')
    entry = dict(chemical_components=[dict(id='ZN', name='ZINC ION')],
                 connections=[connection])
    hits = [dict(residue_key=['Z', 'B', '5', ins, 'ZN']) for ins in ('A', 'B')]
    rows = component_deposition_evidence(entry, hits)
    assert rows[0]['deposited_connections'] == [connection]
    assert rows[1]['deposited_connections'] == []
    assert rows[1]['connection_status'] == 'NO_MATCHING_RECORD_NOT_PROOF_OF_ABSENCE'


def test_optional_deposition_categories_are_not_required():
    import gemmi
    from multiflowdock.experimental_apo_validation import _category_records
    block = gemmi.cif.read_string('data_x\n_entry.id XXXX\n').sole_block()
    assert _category_records(block, '_struct_conn.') == []
    block.set_pair('_chem_comp.id', 'ZN')
    block.set_pair('_chem_comp.name', "'ZINC ION'")
    assert _category_records(block, '_chem_comp.') == [dict(id='ZN', name='ZINC ION')]


def test_rcsb_bad_request_is_reported_without_retries(monkeypatch):
    calls = []
    error = urllib.error.HTTPError(
        "https://search.rcsb.org", 400, "bad request", {}, io.BytesIO(b"invalid sequence")
    )

    def fail(*_args, **_kwargs):
        calls.append(1)
        raise error

    monkeypatch.setattr(expansion.urllib.request, "urlopen", fail)
    monkeypatch.setattr(expansion.time, "sleep", lambda *_: pytest.fail("must not retry HTTP 400"))
    with pytest.raises(RuntimeError, match="HTTP_400.*invalid sequence"):
        expansion.search_sequence("ACDE", 20)
    assert len(calls) == 1


def test_terminal_alignment_ambiguity_does_not_hide_unique_pocket():
    import numpy as np
    from multiflowdock.experimental_apo_validation import compare_holo_chain
    def residue(i, name, xyz):
        return dict(key=('A', str(i)), name=name, atoms={'CA': xyz})
    holo = [residue(0,'ALA',[100.,0,0]), residue(1,'ALA',[103.,0,0]),
            residue(2,'GLY',[0.,0,0]), residue(3,'SER',[3.,0,0]),
            residue(4,'THR',[0.,3,0])]
    apo = [residue(-1,'ALA',[106.,0,0])] + holo
    ligand = np.array([[1.,1,1]])
    conservative = compare_holo_chain(apo, holo, ligand, [])
    assert conservative['alignment_ambiguous']
    assert conservative['occupancy_status'] == 'UNRESOLVED_ALIGNMENT'
    reviewed = compare_holo_chain(apo, holo, ligand, [], resolve_pocket_ambiguity=True)
    assert reviewed['alignment_ambiguous']
    assert not reviewed['pocket_alignment_ambiguous']
    assert reviewed['occupancy_status'] == 'NONE_NEAR_TRANSFERRED_LIGAND'
