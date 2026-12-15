import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

from multiflowdock.models.terminal_affinity_scorer import TerminalAffinityScorerConfig, TerminalAffinityValueScorer
from multiflowdock.models.terminal_affinity_endpoints import TerminalAffinityEndpointScorer, endpoint_loss, parameter_groups
from multiflowdock.data_v2.affinity import measured_holo_kwargs, labeled_rows


class EndpointTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.cfg = TerminalAffinityScorerConfig(single_dim=8, pair_dim=8, ffn_dim=16, n_layers=1, dropout=0)
        self.old = TerminalAffinityValueScorer(self.cfg)
        self.new = TerminalAffinityEndpointScorer(self.cfg)

    def test_migration_and_outputs(self):
        ck = {'schema': 'coflowdock_terminal_affinity_scorer_v1', 'scorer': self.old.state_dict()}
        self.new.load_legacy(ck)
        body = torch.randn(3, 16)
        old, new = self.old._readout(body), self.new._readout(body)
        for i in range(2):
            torch.testing.assert_close(new['p_endpoint'][:, i], old['p_affinity'])
            torch.testing.assert_close(new['endpoint_log_sigma'][:, i], old['affinity_log_sigma'])
        torch.testing.assert_close(new['endpoint_sigma'], new['endpoint_log_sigma'].exp())
        self.assertNotIn('p_affinity', new)
        for key, value in self.old.state_dict().items():
            if not key.startswith(('value_head.', 'sigma_head.', 'type_head.')):
                torch.testing.assert_close(value, self.new.state_dict()[key])

    def test_missing_weight_not_silent(self):
        state = self.old.state_dict(); state.pop('lig_adapter.0.weight')
        with self.assertRaises(RuntimeError):
            self.new.load_legacy({'schema':'coflowdock_terminal_affinity_scorer_v1', 'scorer':state})

    def test_no_unlabeled_gradient(self):
        out = self.new._readout(torch.randn(1,16))
        loss, stats = endpoint_loss(out, torch.tensor([[7., float('nan')]]), torch.tensor([[True,False]]))
        loss.backward()
        self.assertEqual(stats['label_n'], 1)
        self.assertGreater(float(self.new.endpoint_value['Kd'].weight.grad.abs().sum()), 0)
        self.assertEqual(float(self.new.endpoint_value['Ki'].weight.grad.abs().sum()), 0)
        self.assertEqual(float(self.new.endpoint_log_sigma['Ki'].weight.grad.abs().sum()), 0)

    def test_empty_or_bad_labels_fail(self):
        out = self.new._readout(torch.randn(1,16))
        for target, mask in [(torch.zeros(1,2),torch.zeros(1,2,dtype=torch.bool)),
                             (torch.full((1,2),float('nan')),torch.ones(1,2,dtype=torch.bool))]:
            with self.assertRaises(ValueError): endpoint_loss(out,target,mask)

    def test_filter_unlabeled_before_training(self):
        row=dict(p_value=7.,endpoint='Kd',identity_status='official_ligand_isomeric_graph_match',
                 split='train',pdb='1abc',ligand_identity_uid='lig',protein_group='prot')
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'manifest.json'
            path.write_text(json.dumps({'schema':'terminal_affinity_labeled_pt_v1','rows':[{},row]}))
            _,rows=labeled_rows(path)
            self.assertEqual(len(rows),1)

    def test_group_split_leakage_rejected(self):
        row=dict(p_value=7.,endpoint='Kd',identity_status='official_ligand_isomeric_graph_match',
                 split='train',pdb='1abc',ligand_identity_uid='lig',protein_group='prot')
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'manifest.json'
            path.write_text(json.dumps({'schema':'terminal_affinity_labeled_pt_v1','rows':[row,dict(row,split='test')]}))
            with self.assertRaises(ValueError): labeled_rows(path)

    def test_parameter_groups_complete_disjoint(self):
        groups = parameter_groups(self.new)
        ids = [id(p) for g in groups for p in g['params']]
        self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual(set(ids),{id(p) for p in self.new.parameters()})

    def test_invalid_residue_excluded_from_all_edge_sources(self):
        prior = SimpleNamespace(route_logits_res=torch.zeros(2), edge_lig_index=torch.tensor([0,0]),
            edge_res_index=torch.tensor([0,1]), contact_logits=torch.ones(2), nci_logits=torch.zeros(2,1), nci_available=False)
        _, ri, _, _ = self.new._select_edges(prior,torch.zeros(1,3),torch.tensor([[1.,0,0],[2.,0,0]]),
            torch.zeros(1,dtype=torch.long),torch.zeros(2,dtype=torch.long),
            candidate_res_valid=torch.tensor([False,True]))
        self.assertTrue((ri==1).all()); self.assertGreater(ri.numel(),0)

    def test_geometry_uses_measured_ca_and_masks(self):
        x = {'prot_res_pos':torch.zeros(2,3), 'prot_atom_res_index':torch.tensor([0,1]),
             'prot_atom_name':['CA','CA'], 'torsion_v2_dihedral_quads':torch.zeros(0,4,dtype=torch.long)}
        for key in ('prot_atom_feat','prot_atom_is_sidechain','prot_atom_is_backbone','lig_atom_pos_seed',
                    'lig_bond_edge_index','lig_bond_edge_attr','lig_partial_charge','lig_is_hbond_donor',
                    'lig_is_hbond_acceptor','lig_is_aromatic','lig_is_hydrophobe'):
            x[key]=torch.zeros(1)
        y={'target_lig_atom_pos_holo_apo':torch.tensor([[1.,2.,3.]]), 'target_lig_atom_valid':torch.tensor([True]),
           'target_prot_atom_pos_holo_aligned':torch.tensor([[4.,5.,6.],[float('nan'),0.,0.]]),
           'target_prot_atom_valid':torch.tensor([True,False]),
           'target_lig_atom_pos_reachable_projection':torch.full((1,3),999.)}
        out=measured_holo_kwargs(SimpleNamespace(inputs=x,targets=y),'cpu')
        torch.testing.assert_close(out['candidate_lig_pos'],y['target_lig_atom_pos_holo_apo'])
        self.assertEqual(out['candidate_res_valid'].tolist(),[True,False])
        torch.testing.assert_close(out['candidate_res_pos'][0],torch.tensor([4.,5.,6.]))
        self.assertTrue(torch.isfinite(out['candidate_prot_atom_pos']).all())


if __name__ == '__main__': unittest.main()
