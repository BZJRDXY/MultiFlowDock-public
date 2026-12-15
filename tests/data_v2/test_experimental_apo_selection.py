from __future__ import annotations

from multiflowdock.experimental_apo_selection import (
    _comparison_quality,
    _ligand_identity_status,
    _record_with_alternates,
    _rank_and_select,
    apply_site_occupancy_evidence,
    choose_reference_holo_comparison,
    classify_nearby_components,
    evaluate_plinder_candidate,
)


def _comparison(chain="A", occupancy="NONE_NEAR_TRANSFERRED_LIGAND"):
    return {
        "holo_author_chain_id": chain,
        "identity_among_aligned": 1.0,
        "holo_observed_coverage": 0.95,
        "pocket_residue_n": 10,
        "pocket_mapped_residue_n": 10,
        "pocket_backbone_complete_n": 9,
        "pocket_same_named_heavy_atom_fraction": 0.9,
        "ca_alignment_rmsd_a": 1.2,
        "alignment_ambiguous": False,
        "occupancy_status": occupancy,
        "nearby_nonwater_nonpolymer": [],
    }


def _thresholds():
    return dict(
        min_identity=0.95,
        min_holo_coverage=0.8,
        min_pocket_mapped_fraction=0.8,
        min_pocket_backbone_fraction=0.8,
        min_pocket_heavy_atom_fraction=0.8,
    )


def test_reference_chain_intersection_selects_matching_holo_chain():
    row = {
        "reference_system_id": "1abc__1__1.A__1.B",
        "holo_comparison": {
            "chain_comparisons": [_comparison("A"), _comparison("C")]
        },
    }
    selected, basis = choose_reference_holo_comparison(
        row, {"1abc__1__1.A__1.B": ["C"]}
    )
    assert selected["holo_author_chain_id"] == "C"
    assert basis == "PLINDER_AUTHOR_CHAIN_INTERSECTION"


def test_quality_thresholds_are_explicit_and_pocket_aware():
    result = _comparison_quality(_comparison(), **_thresholds())
    assert result["sequence_pocket_eligible"]
    bad = _comparison()
    bad["pocket_backbone_complete_n"] = 7
    result = _comparison_quality(bad, **_thresholds())
    assert not result["sequence_pocket_eligible"]
    assert not result["quality_checks"]["pocket_backbone_complete_fraction"]


def test_component_classification_never_calls_a_metal_ligand_free():
    comparison = _comparison(occupancy="NEARBY_NONWATER_FOUND")
    comparison["nearby_nonwater_nonpolymer"] = [
        {"residue_key": ["A", "A", "1", "", "ZN"], "min_distance_a": 1.8}
    ]
    result = classify_nearby_components(comparison)
    assert result["component_review_required"]
    assert result["nearby_component_categories"] == {
        "METAL_OR_SIMPLE_ION_COFACTOR_REVIEW": ["ZN"]
    }


def test_primary_ranking_prefers_clean_screen_but_keeps_review_candidate():
    clean = {
        "target_pdb_id": "1abc",
        "candidate_id": "clean",
        "sequence_pocket_eligible": True,
        "quality": _comparison_quality(_comparison(), **_thresholds()),
        "component_screen": classify_nearby_components(_comparison()),
    }
    occupied_comparison = _comparison(occupancy="NEARBY_NONWATER_FOUND")
    occupied_comparison["nearby_nonwater_nonpolymer"] = [
        {"residue_key": ["A", "A", "1", "", "GOL"], "min_distance_a": 2.0}
    ]
    review = {
        "target_pdb_id": "1abc",
        "candidate_id": "review",
        "sequence_pocket_eligible": True,
        "quality": _comparison_quality(occupied_comparison, **_thresholds()),
        "component_screen": classify_nearby_components(occupied_comparison),
    }
    rows = _rank_and_select([review, clean])
    assert rows[0]["candidate_id"] == "clean"
    assert rows[0]["primary_apo_selected"]
    assert rows[1]["selection_state"] == "ELIGIBLE_ALTERNATE"


def test_strong_nonmetal_overlap_cannot_be_selected_over_clean_alternate():
    clean = {
        "target_pdb_id": "1abc", "candidate_id": "clean",
        "sequence_pocket_eligible": True,
        "quality": _comparison_quality(_comparison(), **_thresholds()),
        "component_screen": classify_nearby_components(_comparison()),
    }
    occupied = {
        "target_pdb_id": "1abc", "candidate_id": "occupied",
        "sequence_pocket_eligible": True,
        "quality": _comparison_quality(_comparison(), **_thresholds()),
        "component_screen": apply_site_occupancy_evidence(
            classify_nearby_components(_comparison()),
            overlap_evidence=[{
                "is_polymer": False,
                "residue_key": ("X", "X", "1", "", "LIG"),
                "substantial_overlap": True,
            }],
        ),
    }
    rows = _rank_and_select([occupied, clean])
    assert rows[0]["candidate_id"] == "clean"
    assert rows[1]["selection_state"] == "ELIGIBLE_ALTERNATE"
    assert rows[1]["component_screen"]["component_review_required"]
    assert not rows[1]["primary_apo_selected"]
    only_overlap = _rank_and_select([occupied])[0]
    assert only_overlap['selection_state'] == 'PRIMARY_SELECTED_COMPONENT_OR_OCCUPANCY_REVIEW_REQUIRED'


def test_metal_overlap_remains_manual_review():
    result = apply_site_occupancy_evidence(
        classify_nearby_components(_comparison()),
        overlap_evidence=[{
            "is_polymer": False,
            "residue_key": ("X", "X", "1", "", "ZN"),
            "substantial_overlap": True,
        }],
    )
    assert result["occupancy_decision"] == "MANUAL_REVIEW"


def test_unresolved_candidate_does_not_break_ranking_or_become_primary():
    rows = _rank_and_select(
        [
            {
                "target_pdb_id": "1abc",
                "candidate_id": "unresolved",
                "sequence_pocket_eligible": False,
                "quality": None,
                "component_screen": None,
            }
        ]
    )
    assert rows[0]["selection_state"] == "NOT_ELIGIBLE"
    assert not rows[0]["primary_apo_selected"]


def test_plinder_candidate_keeps_occupancy_as_review_not_hard_rejection():
    comparison = _comparison(occupancy="UNRESOLVED_ALIGNMENT")
    row = {
        "target_pdb_id": "1abc",
        "reference_system_id": "1abc__1__1.A__1.B",
        "candidate_id": "candidate",
        "apo_pdb_id": "2abc",
        "apo_author_chain_id": "A",
        "requested_apo_chain_id": "A",
        "entry_mmcif_path": "/data/2abc.cif.gz",
        "resolution_a": 2.0,
        "raw_chain_precheck_pass": True,
        "holo_comparison": {"chain_comparisons": [comparison]},
    }
    result = evaluate_plinder_candidate(
        row, {"1abc__1__1.A__1.B": ["A"]}, **_thresholds()
    )
    assert result["sequence_pocket_eligible"]
    assert result["component_screen"]["component_review_required"]


def test_ligand_identity_accepts_only_matching_inchi_identity_layers():
    base = {
        "read_status": "OK",
        "canonical_isomeric_smiles": "C[NH3+]",
        "canonical_nonisomeric_smiles": "C[NH3+]",
        "inchikey": "BAVYZALUXZFZLV-UHFFFAOYSA-O",
    }
    neutral = {
        "read_status": "OK",
        "canonical_isomeric_smiles": "CN",
        "canonical_nonisomeric_smiles": "CN",
        "inchikey": "BAVYZALUXZFZLV-UHFFFAOYSA-N",
    }
    assert _ligand_identity_status(base, neutral) == (
        "STANDARD_INCHI_IDENTITY_MATCH_PROTONATION_VARIANT"
    )
    stereo_conflict = {
        **neutral,
        "inchikey": "BAVYZALUXZFZLV-ABCDEFGHSA-N",
    }
    assert _ligand_identity_status(base, stereo_conflict) == (
        "STANDARD_INCHI_CONNECTIVITY_MATCH_REMAINDER_LAYER_REVIEW_REQUIRED"
    )
    other = {**neutral, "inchikey": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"}
    assert _ligand_identity_status(base, other) == "GRAPH_MISMATCH"


def test_ligand_reader_uses_existing_mol2_after_bad_sdf(tmp_path, monkeypatch):
    sdf = tmp_path / "ligand.sdf"
    mol2 = tmp_path / "ligand.mol2"
    sdf.write_text("bad sdf")
    mol2.write_text("usable mol2")

    def fake_reader(path):
        return {
            "read_status": "OK" if path.suffix == ".mol2" else "RDKIT_READ_FAILED",
            "inchikey": "BAVYZALUXZFZLV-UHFFFAOYSA-N" if path.suffix == ".mol2" else None,
        }

    monkeypatch.setattr(
        "multiflowdock.experimental_apo_selection._rdkit_ligand_record",
        fake_reader,
    )
    record, used = _record_with_alternates([sdf, mol2])
    assert used == mol2
    assert record["read_status"] == "OK"
    assert record["read_attempts"] == [
        {"path": str(sdf), "read_status": "RDKIT_READ_FAILED"},
        {"path": str(mol2), "read_status": "OK"},
    ]


def test_instance_check_uses_paired_holo_not_ligand_alignment(tmp_path, monkeypatch):
    import numpy as np
    from multiflowdock.experimental_apo_selection import _existing_holo_instance
    residues = [dict(key=('A',str(i)), name=name, atoms={'CA': xyz}) for i, (name,xyz) in
                enumerate(zip(['ALA','GLY','SER','THR'], [[0.,0,0],[3.,0,0],[3.,3,0],[3.,3,3]]))]
    seen = []
    def protein(path):
        seen.append(str(path))
        return {'A': residues}, []
    positions = {'paired.sdf': np.array([[1.,1,1]]), 'reference.sdf': np.array([[1.,1,1]])}
    monkeypatch.setattr('multiflowdock.experimental_apo_selection._load_pdb_chains', protein)
    monkeypatch.setattr('multiflowdock.experimental_apo_selection._ligand_coordinates',
                        lambda path: (positions[path.name], np.array([6])))
    row = dict(holo_path='original_holo.pdb', ligand_path='paired.sdf')
    from pathlib import Path
    result = _existing_holo_instance(row, {'chains': {'A': residues}}, Path('reference.sdf'))
    assert result['paired_holo_unique_chain_geometry_match']
    assert not result['exact_target_instance_confirmed']
    assert seen == ['original_holo.pdb']
    positions['paired.sdf'] = np.array([[30.,30,30]])
    result = _existing_holo_instance(row, {'chains': {'A': residues}}, Path('reference.sdf'))
    assert not result['geometry_match_found']


def test_processed_protein_occupancy_is_unresolved():
    result = classify_nearby_components({'occupancy_status': 'UNRESOLVED_PROTEIN_ONLY_SOURCE'})
    assert result['component_review_required']


def test_existing_candidate_runs_identity_instance_and_protein_only_paths(tmp_path, monkeypatch):
    import numpy as np
    from multiflowdock.experimental_apo_selection import evaluate_existing_candidate
    residues = [dict(key=('A',str(i)), name=name,
                     atoms={atom: xyz for atom in ['N','CA','C','O']})
                for i,(name,xyz) in enumerate(zip(['ALA','GLY','SER','THR'],
                                                [[0.,0,0],[3.,0,0],[3.,3,0],[3.,3,3]]))]
    monkeypatch.setattr('multiflowdock.experimental_apo_selection._load_pdb_chains',
                        lambda path: ({'A': residues}, []))
    monkeypatch.setattr('multiflowdock.experimental_apo_selection._ligand_coordinates',
                        lambda path: (np.array([[1.,1,1]]), np.array([6])))
    monkeypatch.setattr('multiflowdock.experimental_apo_selection._load_holo',
                        lambda *args: {'chains': {'A': residues}, 'ligand_xyz': np.array([[1.,1,1]])})
    monkeypatch.setattr('multiflowdock.experimental_apo_selection._ligand_identity',
                        lambda existing, reference: {'status': 'EXACT_ISOMERIC_GRAPH',
                                                      'pdbbind_path_used': str(reference)})
    result = evaluate_existing_candidate(
        dict(target_pdb_id='1abc', raw_pair_complete=True, holo_path='paired.pdb',
             apo_path='apo.pdb', ligand_path='paired.sdf'),
        pdbbind_sample_dirs={'1abc': [tmp_path]}, holo_cache={}, **_thresholds())
    assert result['sequence_pocket_eligible'], result
    assert not result['exact_target_instance_confirmed']
    assert result['component_screen']['component_review_required']
    assert result['component_screen']['occupancy_screen_status'] == 'UNRESOLVED_PROTEIN_ONLY_SOURCE'

    # Different historical ligand/site is not a receptor incompatibility.
    monkeypatch.setattr('multiflowdock.experimental_apo_selection._ligand_identity',
                        lambda *args: {'status': 'GRAPH_MISMATCH'})
    monkeypatch.setattr('multiflowdock.experimental_apo_selection._existing_holo_instance',
                        lambda *args: {'geometry_match_found': False, 'reference_chains': []})
    result = evaluate_existing_candidate(
        dict(target_pdb_id='1abc', raw_pair_complete=True, holo_path='paired.pdb',
             apo_path='apo.pdb', ligand_path='paired.sdf'),
        pdbbind_sample_dirs={'1abc': [tmp_path]}, holo_cache={}, **_thresholds())
    assert result['sequence_pocket_eligible']
    assert result['ligand_identity']['status'] == 'GRAPH_MISMATCH'
    assert result['component_screen']['component_review_required']
    def broken_history(*args):
        raise ValueError('historical ligand unavailable')
    monkeypatch.setattr('multiflowdock.experimental_apo_selection._existing_holo_instance', broken_history)
    result = evaluate_existing_candidate(
        dict(target_pdb_id='1abc', raw_pair_complete=True, holo_path='paired.pdb',
             apo_path='apo.pdb', ligand_path='paired.sdf'),
        pdbbind_sample_dirs={'1abc': [tmp_path]}, holo_cache={}, **_thresholds())
    assert result['sequence_pocket_eligible']
    assert 'historical ligand unavailable' in result['holo_instance_check']['error']
    monkeypatch.setattr('multiflowdock.experimental_apo_selection.compare_holo_chain',
                        lambda *args: {**_comparison(), 'identity_among_aligned': 0.1})
    result = evaluate_existing_candidate(
        dict(target_pdb_id='1abc', raw_pair_complete=True, holo_path='paired.pdb',
             apo_path='apo.pdb', ligand_path='paired.sdf'),
        pdbbind_sample_dirs={'1abc': [tmp_path]}, holo_cache={}, **_thresholds())
    assert not result['sequence_pocket_eligible']
    assert 'identity' in result['problems']


def test_joint_ranking_uses_evidence_not_source_or_rmsd():
    import copy
    comparison = _comparison()
    raw = dict(target_pdb_id='1abc', candidate_id='a', source='PLINDER_APO_LINK',
               sequence_pocket_eligible=True,
               quality=_comparison_quality(comparison, **_thresholds()),
               component_screen=classify_nearby_components(comparison))
    processed = copy.deepcopy(raw)
    processed.update(candidate_id='b', source='APO2MOL_RAW')
    processed['component_screen'] = classify_nearby_components(
        {'occupancy_status': 'UNRESOLVED_PROTEIN_ONLY_SOURCE'})
    assert _rank_and_select([processed, raw])[0]['candidate_id'] == 'a'
    # Equal evidence: deterministic ID, not proximity to the target or source.
    processed['component_screen'] = copy.deepcopy(raw['component_screen'])
    raw['quality']['ca_alignment_rmsd_a'] = 20.0
    processed['quality']['ca_alignment_rmsd_a'] = 0.01
    assert _rank_and_select([processed, raw])[0]['candidate_id'] == 'a'
    raw['source'], processed['source'] = processed['source'], raw['source']
    assert _rank_and_select([processed, raw])[0]['candidate_id'] == 'a'


def test_geometry_alone_never_rejects_unknown_additive_or_cofactor():
    from multiflowdock.experimental_apo_selection import (
        apply_site_occupancy_evidence, is_site_candidate_selectable)
    for component_id in ('UNL', 'GOL', 'NAD', 'LIG', 'ZN'):
        screen = apply_site_occupancy_evidence(
            {'component_review_required': False, '_occupancy_rank': 0},
            overlap_evidence=[{'residue_key': ['X', component_id],
                               'substantial_overlap': True, 'is_polymer': False}])
        assert screen['occupancy_decision'] == 'MANUAL_REVIEW', component_id
        assert screen['component_review_required']
        assert is_site_candidate_selectable(dict(sequence_pocket_eligible=True,
                                                 component_screen=screen))


def test_mapped_pocket_empty_is_review_not_acceptance():
    screen = classify_nearby_components(dict(
        occupancy_status='UNRESOLVED_POOR_POCKET_FIT',
        mapped_pocket_occupancy=dict(status='MAPPED_POCKET_NONPOLYMER_EMPTY', hits=[])))
    assert screen['component_review_state'] == 'MAPPED_POCKET_REVIEW_REQUIRED'
    assert screen['component_review_required']


def test_real_rdkit_protonation_and_stereo_identity():
    from rdkit import Chem
    def record(smiles):
        mol = Chem.MolFromSmiles(smiles)
        return dict(read_status='OK', canonical_isomeric_smiles=Chem.MolToSmiles(mol),
                    canonical_nonisomeric_smiles=Chem.MolToSmiles(mol, isomericSmiles=False),
                    inchikey=Chem.MolToInchiKey(mol))
    assert _ligand_identity_status(record('CN'), record('C[NH3+]')) == (
        'STANDARD_INCHI_IDENTITY_MATCH_PROTONATION_VARIANT')
    assert _ligand_identity_status(record('C[C@H](O)F'), record('C[C@@H](O)F')) == (
        'CONNECTIVITY_MATCH_STEREO_REVIEW_REQUIRED')
