import importlib.util
from pathlib import Path
import pytest
import torch
from rdkit import Chem

spec = importlib.util.spec_from_file_location('raw_dynamic_pocket_test',
    Path(__file__).resolve().parents[2]/'scripts/evaluate_raw_dynamic_pocket.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_reordered_graph_scored_in_fixed_frame():
    ref = Chem.MolFromSmiles('CCO')
    query = Chem.RenumberAtoms(ref, [2, 0, 1])
    maps = m.atom_maps(query, ref)
    xyz = torch.tensor([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.]])
    valid = torch.ones(3, dtype=torch.bool)
    assert m.symmetry_rmsd(xyz[[2, 0, 1]], xyz, valid, maps) == 0
    assert m.symmetry_rmsd(xyz[[2, 0, 1]]+10, xyz, valid, maps) > 10


def test_stereo_not_interchangeable():
    with pytest.raises(ValueError, match='IDENTITY_MISMATCH'):
        m.atom_maps(Chem.MolFromSmiles('C[C@H](O)F'), Chem.MolFromSmiles('C[C@@H](O)F'))


def test_symmetry_and_cap():
    mol = Chem.MolFromSmiles('CCC')
    assert len(m.atom_maps(mol, mol)) == 2
    with pytest.raises(ValueError, match='CAP'):
        m.atom_maps(mol, mol, cap=1)


def test_incomplete_summary_does_not_shrink_denominator(tmp_path):
    result = m.summarize(tmp_path, 5, 30)
    assert result['expected_candidates'] == 300
    assert not result['complete']
