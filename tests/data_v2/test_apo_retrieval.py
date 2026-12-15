import numpy as np
import pytest

from multiflowdock.apo_retrieval import component_overlap, entity_queries, paged_search


def _residue(name, x):
    return {"name": name, "atoms": {"CA": np.asarray([x, 0.0, 0.0])}}


def test_entity_queries_use_full_entity_sequence_and_skip_bad_contact_chain(tmp_path):
    cif = tmp_path / "1abc.cif"
    cif.write_text(
        """data_1abc
_entry.id 1ABC
loop_
_entity_poly.entity_id
_entity_poly.pdbx_seq_one_letter_code_can
1 AAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
2 GG
loop_
_atom_site.auth_asym_id
_atom_site.label_entity_id
A 1
B 2
""",
        encoding="utf-8",
    )
    holo = {
        "ligand_xyz": np.asarray([[0.0, 0.0, 0.0]]),
        "chains": {
            "A": [_residue("ALA", 1.0), _residue("ALA", 2.0)],
            "B": [_residue("GLY", 1.0), _residue("GLY", 2.0)],
        },
    }
    issues = []
    queries = entity_queries(cif, "1abc", holo, issues=issues)
    assert [(q["chain"], q["full_length"]) for q in queries] == [("A", 30)]
    assert any(x.startswith("ENTITY_SEQUENCE_UNSUPPORTED:1abc:2") for x in issues)


@pytest.mark.parametrize('namespace', ['both', 'label_only'])
def test_entity_queries_accept_prepared_label_chain_when_auth_chain_differs(tmp_path, namespace):
    cif = tmp_path / "7a9h.cif"
    cif.write_text(
        """data_7a9h
_entry.id 7A9H
loop_
_entity_poly.entity_id
_entity_poly.pdbx_seq_one_letter_code_can
1 AAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
loop_
_atom_site.label_asym_id
_atom_site.auth_asym_id
_atom_site.label_entity_id
A AAA 1
""", encoding="utf-8")
    if namespace == 'label_only':
        cif.write_text(cif.read_text(encoding='utf-8').replace(
            '_atom_site.auth_asym_id\n', '').replace('A AAA 1', 'A 1'), encoding='utf-8')
    holo = {"ligand_xyz": np.asarray([[0., 0., 0.]]),
            "chains": {"A": [_residue("ALA", 1.), _residue("ALA", 2.)]}}
    issues = []
    queries = entity_queries(cif, "7a9h", holo, issues=issues)
    assert queries[0]["entity_id"] == "1"
    assert queries[0]["mapping_source"] == "label_or_auth_chain"
    assert not issues


def test_entity_queries_sequence_fallback_preserves_non_equivalent_ambiguity(tmp_path):
    cif = tmp_path / "1amb.cif"
    cif.write_text(
        """data_1amb
_entry.id 1AMB
loop_
_entity_poly.entity_id
_entity_poly.pdbx_seq_one_letter_code_can
1 AAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
2 AAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
loop_
_atom_site.label_asym_id
_atom_site.auth_asym_id
_atom_site.label_entity_id
X Y 1
Z W 2
""", encoding="utf-8")
    holo = {"ligand_xyz": np.asarray([[0., 0., 0.]]),
            "chains": {"Q": [_residue("ALA", 1.), _residue("ALA", 2.)]}}
    issues = []
    queries = entity_queries(cif, "1amb", holo, issues=issues)
    assert {q["entity_id"] for q in queries} == {"1", "2"}
    assert all(q["chain_instance_ambiguous"] for q in queries)


def test_paged_search_retrieves_beyond_first_twenty_and_obeys_budget():
    calls = []

    def search(_sequence, limit, *, start, identity):
        calls.append((start, limit, identity))
        all_hits = [{"identifier": f"{i:04d}"} for i in range(24)]
        return {"total_count": 24, "result_set": all_hits[start:start + limit]}

    result = paged_search("AAAA", search, budget=21, identity=.85)
    assert len(result["result_set"]) == 21
    assert calls == [(0, 20, .85), (20, 1, .85)]


def test_component_overlap_is_evidence_not_a_role_decision():
    atoms = []
    for i, x in enumerate((0.0, 0.5, 1.0)):
        atoms.append({
            "label_chain": "X", "auth_chain": "X", "auth_seq_id": "9",
            "ins_code": "", "comp_id": "LIG", "element": "C",
            "is_polymer": False, "x": x, "y": 0.0, "z": 0.0,
        })
    ligand = np.asarray([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]])
    evidence = component_overlap(atoms, ligand, "A")
    assert evidence[0]["substantial_overlap"] is True
    assert "accepted" not in evidence[0]
    assert evidence[0]["residue_key"] == ("X", "X", "9", "", "LIG")


def test_pagination_budget_counts_new_unique_entries():
    rows = [{'identifier': 'SELF'}] + [{'identifier': f'{i:04d}'} for i in range(100)]
    rows.insert(25, {'identifier': '0021'})
    def search(sequence, limit, *, start, identity):
        return {'total_count': len(rows), 'result_set': rows[start:start+limit]}
    result = paged_search('A'*30, search, budget=60,
                          exclude={'self'} | {f'{i:04d}' for i in range(20)})
    assert [h['identifier'] for h in result['result_set']] == [f'{i:04d}' for i in range(20,80)]


def test_pagination_stops_when_only_excluded_hits_exist():
    def search(sequence, limit, *, start, identity):
        assert start == 0
        return {'total_count': 1, 'result_set': [{'identifier': 'SELF'}]}
    assert paged_search('A'*30, search, exclude={'self'})['result_set'] == []
