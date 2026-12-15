from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from multiflowdock.experimental_apo_validation import evaluate_chain_precheck
from multiflowdock.experimental_apo_validation import _load_entry
from multiflowdock.experimental_apo_validation import (
    compare_holo_chain, prevalidate_experimental_apo_candidates, resolve_chain_rows,
)


def _residue(seq: int, atoms=("N", "CA", "C", "O")):
    return [
        {
            "group_pdb": "ATOM",
            "auth_seq_id": str(seq),
            "ins_code": "",
            "comp_id": "ALA",
            "atom_name": atom,
            "element": atom[0],
            "occupancy": "1.0",
            "is_protein": True,
        }
        for atom in atoms
    ]


def test_chain_precheck_accepts_experimental_protein_chain():
    rows = [atom for seq in range(1, 21) for atom in _residue(seq)]
    result = evaluate_chain_precheck(
        method_names=["X-RAY DIFFRACTION"], atom_rows=rows
    )
    assert result["raw_chain_precheck_pass"] is True
    assert result["protein_residue_n"] == 20
    assert result["backbone_complete_fraction"] == 1.0
    assert result["atom_occupancy_mean"] == 1.0


def test_chain_precheck_rejects_empty_chain():
    result = evaluate_chain_precheck(
        method_names=["X-RAY DIFFRACTION"], atom_rows=[]
    )
    assert result["raw_chain_precheck_pass"] is False
    assert "REQUESTED_AUTHOR_CHAIN_HAS_NO_PROTEIN_ATOMS" in result["problems"]


def test_chain_precheck_rejects_predicted_method():
    rows = [atom for seq in range(1, 21) for atom in _residue(seq)]
    result = evaluate_chain_precheck(
        method_names=["THEORETICAL MODEL"], atom_rows=rows
    )
    assert result["raw_chain_precheck_pass"] is False
    assert "NON_EXPERIMENTAL_STRUCTURE_METHOD" in result["problems"]


def test_chain_precheck_reports_incomplete_backbone_without_false_rejection():
    rows = [atom for seq in range(1, 21) for atom in _residue(seq, ("CA",))]
    result = evaluate_chain_precheck(
        method_names=["SOLUTION NMR"], atom_rows=rows
    )
    assert result["raw_chain_precheck_pass"] is True
    assert result["backbone_complete_fraction"] == 0.0


def test_real_gemmi_mmcif_columns_and_gzip_are_supported(tmp_path: Path):
    pytest.importorskip("gemmi")
    path = tmp_path / "1abc.cif.gz"
    text = """data_1abc
_entry.id 1abc
loop_
_exptl.method
'X-RAY DIFFRACTION'
_refine.ls_d_res_high 1.80
loop_
_entity_poly.entity_id
_entity_poly.type
1 'polypeptide(L)'
loop_
_atom_site.auth_asym_id
_atom_site.group_PDB
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.label_comp_id
_atom_site.label_atom_id
_atom_site.type_symbol
_atom_site.occupancy
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
A ATOM 1 ? ALA N N 1.0 A 1 0 0 0
A ATOM 1 ? ALA CA C 1.0 A 1 1 0 0
A ATOM 1 ? ALA C C 1.0 A 1 1 1 0
"""
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(text)
    entry = _load_entry(path, "1abc")
    assert entry["methods"] == ["X-RAY DIFFRACTION"]
    assert entry["resolution_a"] == 1.8
    assert len(entry["atom_rows"]) == 3
    assert entry["atom_rows"][0]["auth_chain"] == "A"


def test_short_modified_protein_allowed_but_rna_is_not_protein():
    modified = [{**r, 'group_pdb': 'HETATM', 'comp_id': 'MSE'} for r in _residue(1)]
    assert evaluate_chain_precheck(method_names=['X-RAY DIFFRACTION'], atom_rows=modified)['raw_chain_precheck_pass']
    rna = [{**r, 'comp_id': 'A', 'is_protein': False} for r in _residue(1)]
    assert not evaluate_chain_precheck(method_names=['X-RAY DIFFRACTION'], atom_rows=rna)['raw_chain_precheck_pass']


def test_models_and_alternate_conformers_cannot_fill_each_others_missing_atoms():
    rows = [{**r, 'model': '1'} for r in _residue(1, ('N',))]
    rows += [{**r, 'model': '2'} for r in _residue(1, ('CA', 'C'))]
    result = evaluate_chain_precheck(method_names=['SOLUTION NMR'], atom_rows=rows)
    assert result['backbone_complete_fraction'] == 0
    assert result['protein_heavy_atom_n'] == 1
    rows = [{**r, 'alt_id': 'A'} for r in _residue(1, ('N',))]
    rows += [{**r, 'alt_id': 'B'} for r in _residue(1, ('CA', 'C'))]
    assert evaluate_chain_precheck(method_names=['X-RAY DIFFRACTION'], atom_rows=rows)['backbone_complete_fraction'] == 0


def test_zero_occupancy_and_nonfinite_coordinates_are_unusable():
    rows = [{**r, 'occupancy': '0'} for r in _residue(1)]
    assert not evaluate_chain_precheck(method_names=['X-RAY DIFFRACTION'], atom_rows=rows)['raw_chain_precheck_pass']
    rows = [{**r, 'x': 'nan', 'y': '0', 'z': '0'} for r in _residue(1)]
    assert not evaluate_chain_precheck(method_names=['X-RAY DIFFRACTION'], atom_rows=rows)['raw_chain_precheck_pass']


def test_chain_namespace_ambiguity_is_reported():
    rows = [dict(is_protein=True, model='1', auth_chain='B', label_chain='A'),
            dict(is_protein=True, model='1', auth_chain='A', label_chain='C')]
    assert resolve_chain_rows({'atom_rows': rows}, 'A') == ([], 'AUTHOR_LABEL_AMBIGUOUS')
    found, namespace = resolve_chain_rows({'atom_rows': rows}, 'B')
    assert namespace == 'AUTHOR' and found == rows[:1]
    found, namespace = resolve_chain_rows({'atom_rows': rows}, 'A', namespace='author')
    assert namespace == 'AUTHOR' and found == rows[1:]
    found, namespace = resolve_chain_rows({'atom_rows': rows}, 'A', namespace='label')
    assert namespace == 'LABEL' and found == rows[:1]


def _geometry():
    import numpy as np
    coords = np.array([[0.,0,0], [3,0,0], [3,3,0], [3,3,3]])
    residues = [dict(key=('A',str(i)), name=name, atoms={'CA': xyz.tolist(),
                'N': (xyz+[0,.2,0]).tolist(), 'C': (xyz+[.2,0,0]).tolist()})
                for i,(name,xyz) in enumerate(zip(['ALA','GLY','SER','THR'], coords))]
    return residues


def test_holo_to_apo_fit_moves_ligand_for_occupancy_and_detects_missing_pocket_atom():
    import numpy as np
    holo = _geometry()
    rot = np.array([[0.,1,0],[-1,0,0],[0,0,1]])
    shift = np.array([30.,20.,10.])
    apo = [{**r, 'atoms': {a:(np.array(x)@rot+shift).tolist() for a,x in r['atoms'].items()}} for r in holo]
    del apo[1]['atoms']['N']
    xyz = np.array([[1.,1.,1.]])
    moved = xyz[0]@rot+shift
    neighbor = dict(auth_chain='Z', label_chain='Z', auth_seq_id='1', ins_code='',
        comp_id='LIG', atom_name='C1', element='C', occupancy='1',
        x=moved[0], y=moved[1], z=moved[2])
    result = compare_holo_chain(apo,holo,xyz,[neighbor])
    assert result['identity_among_aligned'] == 1
    assert result['ca_alignment_rmsd_a'] < 1e-8
    assert result['pocket_backbone_complete_n'] == 3
    assert result['pocket_same_named_heavy_atom_fraction'] == pytest.approx(11/12)
    assert result['occupancy_status'] == 'NEARBY_NONWATER_FOUND'
    assert result['nearby_nonwater_nonpolymer'][0]['min_distance_a'] < 1e-8


def test_degenerate_alignment_does_not_claim_empty_pocket():
    import numpy as np
    holo = _geometry()
    for i,r in enumerate(holo):
        r['atoms'] = {'CA': [float(i),0.,0.]}
    result = compare_holo_chain(holo,holo,np.array([[0.,0.,1.]]),[])
    assert result['occupancy_status'] == 'UNRESOLVED_DEGENERATE_FIT'


def test_remote_domain_motion_does_not_move_the_pocket_screen():
    import copy
    import numpy as np
    holo = _geometry()
    holo += [dict(key=('A', '9'), name='LYS', atoms={'CA': [80., 0., 0.]})]
    apo = copy.deepcopy(holo)
    apo[-1]['atoms']['CA'] = [80., 80., 0.]
    hit = dict(auth_chain='Z', label_chain='Z', auth_seq_id='1', ins_code='',
               comp_id='LIG', atom_name='C1', element='C', occupancy='1', x=1., y=1., z=1.)
    result = compare_holo_chain(apo, holo, np.array([[1.,1.,1.]]), [hit])
    assert result['ca_alignment_rmsd_a'] > 5
    assert result['pocket_ca_alignment_rmsd_a'] < 1e-8
    assert result['occupancy_status'] == 'NEARBY_NONWATER_FOUND'


def test_poor_pocket_fit_records_mapped_pocket_occupancy_without_rigid_transfer():
    import copy
    import numpy as np
    holo = _geometry()
    apo = copy.deepcopy(holo)
    for atom, xyz in apo[1]['atoms'].items():
        apo[1]['atoms'][atom] = (np.asarray(xyz) + np.array([0., 10., 0.])).tolist()
    result = compare_holo_chain(apo, holo, np.array([[1., 1., 1.]]), [])
    assert result['occupancy_status'] == 'UNRESOLVED_POOR_POCKET_FIT'
    assert result['mapped_pocket_occupancy']['status'] == 'MAPPED_POCKET_NONPOLYMER_EMPTY'
    assert result['mapped_pocket_occupancy']['scope'] == 'mapped_apo_pocket_nonpolymer_screen_only'


def test_batch_records_broken_entry_and_continues(tmp_path, monkeypatch):
    root = tmp_path/'candidates'
    (root/'source_ledger').mkdir(parents=True)
    (root/'candidate_mmcif').mkdir()
    (root/'plinder_only_candidate_manifest.jsonl').write_text(json.dumps({'links':[{'target_pdb_id':'1abc'}]})+'\n')
    rows = [dict(target_pdb_id='1abc', apo_pdb_id_hint=pdb, apo_chain_id_hint='A',
                 candidate_id=pdb) for pdb in ['2abc','3abc']]
    (root/'source_ledger'/'plinder_apo_candidates.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    def load(path, pdb):
        if pdb == '2abc':
            raise ValueError('synthetic malformed file')
        return dict(methods=['X-RAY DIFFRACTION'], resolution_a=2., atom_rows=[
            dict(**r, auth_chain='A', label_chain='A', model='1') for r in _residue(1)])
    monkeypatch.setattr('multiflowdock.experimental_apo_validation._load_entry', load)
    out = tmp_path/'report'
    result = prevalidate_experimental_apo_candidates(candidate_root=root, output_dir=out)
    assert result['candidate_link_n'] == 2
    assert result['entry_read_failure_n'] == 1
    assert result['raw_chain_precheck_pass_link_n'] == 1
    recorded = [json.loads(r) for r in (out/'candidate_prevalidation.jsonl').read_text().splitlines()]
    assert recorded[0]['scientific_validation_state'] == 'ENTRY_READ_FAILED'
    assert recorded[1]['raw_chain_precheck_pass']


def test_full_entry_with_real_cif_pdb_and_sdf(tmp_path):
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    target = '1abc'
    root = tmp_path/'candidate'
    (root/'candidate_mmcif').mkdir(parents=True)
    (root/'source_ledger').mkdir()
    (root/'plinder_only_candidate_manifest.jsonl').write_text(json.dumps({'links':[{'target_pdb_id':target}]})+'\n')
    row = dict(target_pdb_id=target, apo_pdb_id_hint='2abc', apo_chain_id_hint='A', candidate_id='pair')
    (root/'source_ledger'/'plinder_apo_candidates.jsonl').write_text(json.dumps(row)+'\n')
    header = """data_2abc
_entry.id 2abc
_exptl.method 'X-RAY DIFFRACTION'
loop_
_entity_poly.entity_id
_entity_poly.type
1 'polypeptide(L)'
2 polyribonucleotide
loop_
_atom_site.auth_asym_id
_atom_site.group_PDB
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.label_comp_id
_atom_site.label_atom_id
_atom_site.type_symbol
_atom_site.occupancy
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
"""
    atom_lines = []
    pdb_lines = []
    serial = 0
    for i,r in enumerate(_geometry(),1):
        for name,(x,y,z) in r['atoms'].items():
            serial += 1
            atom_lines.append(f'A ATOM {i} ? {r["name"]} {name} {name[0]} 1 A 1 {x} {y} {z}')
            pdb_lines.append(f'ATOM  {serial:5d} {name:^4} {r["name"]} A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{1:6.2f}{20:6.2f}          {name[0]:>2}\n')
    # HETATM in a peptide entity counts; RNA ATOM does not.
    atom_lines += ['B HETATM 1 ? MSE CA C 1 B 1 0 0 0', 'R ATOM 1 ? A P P 1 R 2 0 0 0']
    with gzip.open(root/'candidate_mmcif'/'2abc.cif.gz','wt') as handle:
        handle.write(header+'\n'.join(atom_lines)+'\n')
    entry = _load_entry(root/'candidate_mmcif'/'2abc.cif.gz','2abc')
    assert entry['atom_rows'][-2]['is_protein']
    assert not entry['atom_rows'][-1]['is_protein']
    pdbbind = tmp_path/'pdbbind'
    sample = pdbbind/target
    sample.mkdir(parents=True)
    (sample/f'{target}_protein.pdb').write_text(''.join(pdb_lines)+'END\n')
    mol = Chem.MolFromSmiles('C')
    conformer = Chem.Conformer(1)
    conformer.SetAtomPosition(0, Point3D(1,1,1))
    mol.AddConformer(conformer)
    writer = Chem.SDWriter(str(sample/f'{target}_ligand.sdf'))
    writer.write(mol)
    writer.close()
    output = tmp_path/'result'
    summary = prevalidate_experimental_apo_candidates(candidate_root=root, output_dir=output, pdbbind_root=pdbbind)
    assert summary['holo_comparison_counts'] == {'MEASURED':1}
    record = json.loads((output/'candidate_prevalidation.jsonl').read_text())
    comparisons = record['holo_comparison']['chain_comparisons']
    assert len(comparisons) == 1
    assert comparisons[0]['identity_among_aligned'] == 1
    assert comparisons[0]['pocket_backbone_complete_n'] == 4
    assert not record['primary_apo_selected']
