from tools.expand_experimental_apo_candidates import resolve_contact_chain_mapping, REVIEW_METHOD
from tools.summarize_experimental_apo_readiness import classify_candidate


def fixture():
    def residues(chain, points):
        return [dict(key=[chain, chain, str(i), ''], name='ALA', atoms={'CA': p})
                for i, p in enumerate(points)]
    holo = {'H': residues('H', [[0,0,0], [1,0,0], [0,1,0]]),
            'I': residues('I', [[0,0,3], [1,0,3]])}
    apo = {'A': residues('A', [[0,0,0], [1,0,0], [0,1,0]]),
           'B': residues('B', [[0,0,3], [1,0,3]])}
    rows = []
    for h, a in [('H','A'), ('I','B')]:
        rows.append(dict(
            selected_holo_author_chain_id=h, apo_label_chain_id=a,
            sequence_pocket_eligible=True, review_method=REVIEW_METHOD,
            comparison=dict(pocket_alignment_ambiguous=False,
                pocket_residue_mapping=[{'holo_key': x['key'], 'apo_key': y['key']}
                                        for x,y in zip(holo[h], apo[a])],
                occupancy_status='NONE_NEAR_TRANSFERRED_LIGAND',
                **(dict(pocket_ca_alignment_rmsd_a=0, pocket_transform=dict(
                    rotation=[[1,0,0],[0,1,0],[0,0,1]], source_center=[0,0,0],
                    destination_center=[0,0,0])) if h=='H' else {})),
            component_screen=dict(review_reasons=['OTHER_POLYMER_NEAR_SITE'],
                substantial_overlap=False, component_review_required=True),
            other_polymer_neighbors=[['B','B','ALA']]))
    return rows, holo, apo


def test_two_residue_auxiliary_chain_uses_anchor_frame():
    rows, holo, apo = fixture()
    resolve_contact_chain_mapping(rows, holo, apo, [[0,0,1]])
    assert rows[0]['contact_chain_mapping']['chain_mapping'] == {'H':'A','I':'B'}
    assert classify_candidate(rows[0]) == 'READY_STRICT_CLEAN_SCREEN'
    assert rows[0]['other_polymer_neighbors']  # Keep original evidence.
    assert not rows[0]['unmapped_polymer_neighbors']


def test_independent_per_chain_fits_cannot_hide_wrong_assembly():
    rows, holo, apo = fixture()
    for r in apo['B']:
        r['atoms']['CA'][0] += 30
    resolve_contact_chain_mapping(rows, holo, apo, [[0,0,1]])
    assert rows[0]['contact_chain_mapping']['status'] == 'UNRESOLVED'
    assert classify_candidate(rows[0]) == 'REVIEW_OCCUPANCY_OR_ASSEMBLY_UNRESOLVED'


def test_missing_chain_not_ignored_even_without_comparison():
    rows, holo, apo = fixture()
    rows.pop()
    del apo['B']
    resolve_contact_chain_mapping(rows, holo, apo, [[0,0,1]])
    assert rows[0]['contact_chain_mapping']['status'] == 'UNRESOLVED'


def test_mapping_does_not_clear_occupancy_or_unrelated_polymer():
    for kind in ['occupant', 'unrelated']:
        rows, holo, apo = fixture()
        if kind == 'occupant':
            rows[0]['component_screen']['substantial_overlap'] = True
            rows[0]['component_screen']['review_reasons'].append('SUBSTANTIAL_GEOMETRIC_OVERLAP')
        else:
            rows[0]['other_polymer_neighbors'].append(['C','C','ALA'])
        resolve_contact_chain_mapping(rows, holo, apo, [[0,0,1]])
        assert rows[0]['component_screen']['component_review_required']
        assert classify_candidate(rows[0]) != 'READY_STRICT_CLEAN_SCREEN'


def test_one_apo_chain_cannot_cover_two_holo_chains():
    rows, holo, apo = fixture()
    rows[1]['apo_label_chain_id'] = 'A'
    resolve_contact_chain_mapping(rows, holo, apo, [[0,0,1]])
    assert rows[0]['contact_chain_mapping']['status'] == 'UNRESOLVED'


def test_new_site_results_supersede_old_chain_rows(tmp_path):
    import json
    from tools.summarize_experimental_apo_readiness import collect_result_dirs
    old, new = tmp_path/'old', tmp_path/'new'
    for folder in (old, new):
        (folder/'targets'/'1abc').mkdir(parents=True)
    def write(folder, rows):
        (folder/'targets'/'1abc'/'reviewed_candidates.jsonl').write_text(
            ''.join(json.dumps(r)+'\n' for r in rows))
    write(old, [dict(target_pdb_id='1abc', apo_pdb_id='2abc', candidate_id=k)
                for k in ['old-chain', 'new-chain']])
    write(new, [dict(target_pdb_id='1abc', apo_pdb_id='2abc', candidate_id='new-chain',
                    review_method=REVIEW_METHOD)])
    rows, _ = collect_result_dirs([old, new], {'1abc'})
    assert [r['candidate_id'] for r in rows['1abc']] == ['new-chain']
    rows, _ = collect_result_dirs([new, old], {'1abc'})
    assert [r['candidate_id'] for r in rows['1abc']] == ['new-chain']
    assert rows['1abc'][0]['review_method'] == REVIEW_METHOD


def test_export_keeps_both_chains_native_coordinates(tmp_path):
    import gemmi
    import numpy as np
    from tools.refine_experimental_apo_results import export_selected_pair
    source = tmp_path/'source.cif'
    structure = gemmi.Structure()
    model = gemmi.Model('1')
    for chain_id, subchain, x in [('A','X',1), ('B','Y',4), ('C','Z',8)]:
        chain = gemmi.Chain(chain_id)
        residue = gemmi.Residue()
        residue.name = 'ALA'
        residue.seqid = gemmi.SeqId(10, ' ')
        residue.subchain = subchain
        atom = gemmi.Atom()
        atom.name = 'CA'
        atom.element = gemmi.Element('C')
        atom.pos = gemmi.Position(x,2,3)
        residue.add_atom(atom)
        chain.add_residue(residue)
        model.add_chain(chain)
    structure.add_model(model)
    structure.make_mmcif_document().write_file(str(source))
    ligand = tmp_path/'reference.sdf'
    ligand.write_text('reference bytes')
    row = dict(candidate_id='fixture', apo_path=str(source),
               contact_chain_mapping={'chain_mapping': {'A':'X','B':'Y'}})
    output = export_selected_pair(tmp_path, row,
                                  {'protein_path':str(source), 'ligand_path':str(ligand)})
    from pathlib import Path
    for name in ['apo_protein.cif','holo_protein.cif']:
        parsed = gemmi.read_structure(str(Path(output)/name))
        assert [c.name for c in parsed[0]] == ['A','B']
        assert [c[0].seqid.num for c in parsed[0]] == [10,10]
        np.testing.assert_array_equal([[a.pos.x,a.pos.y,a.pos.z] for c in parsed[0]
                                       for r in c for a in r], [[1,2,3],[4,2,3]])
    assert (Path(output)/'holo_ligand.sdf').read_bytes() == ligand.read_bytes()
