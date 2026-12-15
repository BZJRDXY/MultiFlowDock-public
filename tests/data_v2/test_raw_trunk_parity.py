import importlib.util
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('raw_parity_tested', ROOT/'scripts/evaluate_raw_trunk_parity.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_difference_shape_type_finite():
    assert module.difference(torch.ones(2), torch.ones(3))['reason'] == 'shape'
    assert module.difference(torch.ones(2), None)['reason'] == 'type'
    assert module.difference(torch.tensor([float('nan')]), torch.ones(1))['reason'] == 'nonfinite'
    assert module.difference(torch.tensor([1., 2.]), torch.tensor([1., 3.]))['max_abs'] == 1
    assert module.difference(None, None)['equal']
    assert not module.difference(torch.ones(1), torch.ones(1, dtype=torch.float64))['equal']


def test_uid_mismatch_does_not_block_spatial_scoring():
    a = dict(ligand_identity_uid='chem', ligand_atom_order_uid='a')
    b = dict(ligand_identity_uid='chem', ligand_atom_order_uid='b')
    gate = module.scoring_eligibility(a, b, True)
    assert gate['spatial'] and not gate['atom_indexed']
    assert not module.scoring_eligibility(a, b, False)['spatial']
    assert not module.scoring_eligibility(a, dict(b, ligand_identity_uid='other'), True)['spatial']


def test_semantics_preserves_paired_edges_and_rigid_invariants():
    a = dict(ligand_identity_uid='chem', lig_atom_feat=torch.eye(3),
             lig_bond_edge_index=torch.tensor([[0,1,1,2],[1,0,2,1]]),
             lig_bond_edge_attr=torch.tensor([[1.],[1.],[2.],[2.]]),
             lig_atom_pos_seed=torch.tensor([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.]]))
    order = torch.tensor([3,2,1,0])
    b = dict(a, lig_bond_edge_index=a['lig_bond_edge_index'][:,order],
             lig_bond_edge_attr=a['lig_bond_edge_attr'][order],
             lig_atom_pos_seed=a['lig_atom_pos_seed']+10)
    result = module.ligand_semantics(a,b)
    assert result['paired_bond_multiset_equal']
    assert result['seed_internal_distances']['equal']
    b['lig_bond_edge_attr'] = a['lig_bond_edge_attr']
    assert not module.ligand_semantics(a,b)['paired_bond_multiset_equal']


def test_spatial_score_never_builds_atom_endpoint(monkeypatch):
    from types import SimpleNamespace
    inputs = dict(prot_res_pos=torch.tensor([[0.,0.,0.],[20.,0.,0.]]),
                  prot_atom_res_index=torch.tensor([0,1]), res_batch=torch.zeros(2,dtype=torch.long))
    targets = dict(target_prot_atom_valid=torch.tensor([True,False]),
                   target_lig_atom_pos_holo_apo=torch.tensor([[1.,0.,0.],[3.,0.,0.]]),
                   target_lig_atom_valid=torch.ones(2,dtype=torch.bool))
    monkeypatch.setattr(module,'collate_strict_pt_v2',lambda _:SimpleNamespace(inputs=inputs,targets=targets))
    monkeypatch.setattr(module,'build_true_pocket_training_mask',lambda *_:torch.tensor([True,False]))
    def forbidden(*args,**kwargs):
        raise AssertionError('Atom-indexed endpoint must not be consumed')
    monkeypatch.setattr(module,'build_static_endpoint_labels',forbidden)
    out = SimpleNamespace(broad_res_mask=torch.tensor([True,True]),
        edge_res_index=torch.tensor([0]), center_logits_res=torch.zeros(2))
    first=module.score_prediction(out,object(),torch.device('cpu'),atom_indexed=False)
    targets['target_lig_atom_pos_holo_apo']=targets['target_lig_atom_pos_holo_apo'].flip(0)
    second=module.score_prediction(out,object(),torch.device('cpu'),atom_indexed=False)
    assert first==second
    assert first['learned_center']['centroid_a']==8.
    assert first['broad']['unknown_selected']==1
    assert 'distance' not in first and 'distance_unavailable' in first


def test_sdf_smiles_conversion_preserves_stereo_charge_and_canonical_seed(tmp_path):
    from rdkit import Chem
    from types import SimpleNamespace
    from multiflowdock.raw_inference import prepare_raw_input
    class ESM:
        dim = 1280
        device = 'cpu'
        def embed(self, seq):
            return SimpleNamespace(emb=torch.zeros(len(seq), self.dim), dim=self.dim)
    path = tmp_path/'identity.sdf'
    with Chem.SDWriter(str(path)) as writer:
        writer.write(Chem.MolFromSmiles('C[C@H](O)C[NH3+]'))
    smiles = module.sdf_isomeric_smiles(path)
    assert '@' in smiles and '+' in smiles
    protein = ROOT/'tests/data_v2/fixtures/minimal_ser_ala.pdb'
    a = prepare_raw_input(protein,tmp_path/'a',ligand_sdf=path,esm_embedder=ESM(),esm_model_sha256='test')
    b = prepare_raw_input(protein,tmp_path/'b',smiles=smiles,esm_embedder=ESM(),esm_model_sha256='test')
    for key in ('ligand_identity_uid','ligand_atom_order_uid','lig_atom_pos_seed','torsion_v2_topology_uid'):
        assert module.difference(a.sample.inputs[key],b.sample.inputs[key])['equal'], key


def test_smiles_merge_missing_results_keeps_selected_denominator(tmp_path):
    rows = [dict(source='test', sample_id='a'),dict(source='test', sample_id='b')]
    assert not module.merge(tmp_path, rows, smiles_comparison=True)
    summary = json.loads((tmp_path/'summary.json').read_text())
    assert summary['expected_n'] == 2
    assert summary['smiles_vs_sdf']['compared_n'] == 0


def test_missing_results_keep_denominator(tmp_path):
    rows = [dict(source='test', sample_id='x'), dict(source='test', sample_id='y')]
    assert not module.merge(tmp_path, rows)
    result = json.loads((tmp_path/'summary.json').read_text())
    assert result['expected_n'] == 2 and result['failed_n'] == 2


def test_source_rows_physical_inputs_not_target(tmp_path):
    root = tmp_path/'pt'; root.mkdir()
    (root/'root_manifest.json').write_text(json.dumps(dict(aidocking_root=str(tmp_path/'aidocking'),
        root_protocol_bundle={}, samples=[dict(raw_sample_id='a', sample_directory='a', sample_uid='u')])) )
    rows = module.source_rows(dict(total=1, sources=[dict(root=str(root), count=1, source='s')]))
    assert Path(rows[0]['protein']).parts[-4:] == ('samples','a','input','apo.pdb')
    assert Path(rows[0]['ligand']).parts[-4:] == ('samples','a','input','ligand_identity.sdf')


def test_residue_identity_not_only_coordinate():
    from types import SimpleNamespace
    raw = SimpleNamespace(inputs=dict(prot_res_ids=['A:1:_:ALA'], prot_res_pos=torch.zeros(1,3)))
    pt = SimpleNamespace(inputs=dict(prot_res_ids=['Z:1:_:ALA'], prot_res_pos=torch.zeros(1,3)))
    assert module.residue_order_matches(raw, pt, {'A':'Z'})
    pt.inputs['prot_res_ids'] = ['Z:2:_:ALA']
    assert not module.residue_order_matches(raw, pt, {'A':'Z'})


def test_rebuilt_graph_matches_production_input_builder(tmp_path):
    # Independent builder call on physical files, no cached tensor injection.
    from types import SimpleNamespace
    from rdkit import Chem
    from multiflowdock.data_v2.pt_builder import _input_graph, AnchorConfig, CanonicalConformerProtocol
    from multiflowdock.raw_inference import prepare_raw_input
    class ESM:
        dim = 1280
        device = 'cpu'
        def embed(self, sequence):
            return SimpleNamespace(emb=torch.zeros(len(sequence), self.dim), dim=self.dim)
    protein = ROOT/'tests/data_v2/fixtures/minimal_ser_ala.pdb'
    ligand = tmp_path/'ligand.sdf'
    with Chem.SDWriter(str(ligand)) as writer:
        writer.write(Chem.MolFromSmiles('CCCO'))
    expected, _, _, _ = _input_graph(apo_pdb=protein, identity_sdf=ligand,
        conformer_protocol=CanonicalConformerProtocol(), anchor_config=AnchorConfig())
    raw = prepare_raw_input(protein, tmp_path/'work', ligand_sdf=ligand,
        esm_embedder=ESM(), esm_model_sha256='test-only')
    for key in ('prot_res_pos','prot_res_feat','prot_res_edge_index',
                'lig_atom_pos_seed','lig_atom_feat','lig_bond_edge_index'):
        assert torch.equal(torch.as_tensor(expected[key]), raw.sample.inputs[key]), key
