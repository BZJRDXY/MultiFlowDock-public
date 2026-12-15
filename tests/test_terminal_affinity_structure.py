import copy
from types import SimpleNamespace
import unittest

import torch

from multiflowdock.models.terminal_affinity_scorer import TerminalAffinityScorerConfig
from multiflowdock.models.terminal_affinity_typed import TerminalAffinityTypedScorer
from multiflowdock.models.terminal_affinity_structure import TerminalAffinityStructureScorer, structure_affinity_loss


def fixture():
    torch.manual_seed(11)
    li = torch.arange(4).repeat_interleave(2)
    ri = torch.arange(2).repeat(4)
    prior = SimpleNamespace(s_lig=torch.randn(4,256),s_res=torch.randn(2,256),
        edge_lig_index=li,edge_res_index=ri,z_lr=torch.randn(8,160),
        contact_logits=torch.zeros(8),distance_logits=torch.zeros(8,8),
        uncertainty_logits=torch.zeros(8),nci_logits=torch.zeros(8,14),
        nci_available=False,route_logits_res=torch.zeros(2),
        chi_relevance_logits=torch.zeros(2),resframe_relevance_logits=torch.zeros(2))
    lig = torch.tensor([[0.,0,0],[1.4,0,0],[2.1,1.2,0],[2.5,1.4,1.1]])
    prot = torch.tensor([[0.,3,0],[1.,3,.5],[2.,3,1.],[3.,4,0],[4.,4,1],[3.,4,2]])
    kwargs=dict(static_prior=prior,candidate_lig_pos=lig,candidate_res_pos=prot[[0,3]],
        candidate_res_valid=torch.ones(2,dtype=torch.bool),
        atom_batch=torch.zeros(4,dtype=torch.long),res_batch=torch.zeros(2,dtype=torch.long),
        candidate_prot_atom_pos=prot,prot_atom_res_index=torch.tensor([0,0,0,1,1,1]),
        prot_atom_batch=torch.zeros(6,dtype=torch.long),prot_atom_valid=torch.ones(6,dtype=torch.bool),
        prot_atom_feat=torch.randn(6,32),prot_atom_is_sidechain=torch.tensor([0,1,1,0,1,1]).bool(),
        prot_atom_is_backbone=torch.tensor([1,0,0,1,0,0]).bool(),lig_atom_pos_seed=lig+12,
        lig_bond_edge_index=torch.tensor([[0,1,1,2,2,3],[1,0,2,1,3,2]]),
        lig_bond_edge_attr=torch.zeros(6,8),torsion_dihedral_quads=torch.tensor([[0,1,2,3]]),
        lig_partial_charge=torch.tensor([-.1,.1,.2,-.2]),lig_is_hbond_donor=torch.zeros(4),
        lig_is_hbond_acceptor=torch.ones(4),lig_is_aromatic=torch.zeros(4),lig_is_hydrophobe=torch.ones(4),
        return_aux=True)
    return kwargs


class StructureTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.cfg=TerminalAffinityScorerConfig(single_dim=8,pair_dim=8,ffn_dim=16,n_layers=1,dropout=0)
        self.model=TerminalAffinityStructureScorer(self.cfg,structure_hidden=32).eval()

    def test_sigma_removed_and_both_heads_train(self):
        out=self.model(**fixture())
        self.assertEqual(set(out),{'p_affinity','affinity_type_logits','aux'})
        self.assertFalse(any('sigma' in n for n in self.model.state_dict()))
        loss,_=structure_affinity_loss(out,torch.tensor([7.]),torch.tensor([2]))
        loss.backward()
        for module in (self.model.value_head,self.model.type_head,self.model.structure_encoder,
                       self.model.bond_strain_encoder,self.model.torsion_strain_encoder):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None),0)

    def test_common_rigid_transform(self):
        a=fixture(); b=copy.deepcopy(a)
        q=torch.tensor([[0.,-1,0],[1.,0,0],[0.,0,1.]])
        for key in ('candidate_lig_pos','candidate_res_pos','candidate_prot_atom_pos'):
            b[key]=b[key]@q+torch.tensor([5.,-8,2.])
        x,y=self.model(**a),self.model(**b)
        for key in ('p_affinity','affinity_type_logits'):
            torch.testing.assert_close(x[key],y[key],atol=2e-6,rtol=2e-5)

    def test_seed_reference_not_consumed(self):
        a=fixture(); b=copy.deepcopy(a);b['lig_atom_pos_seed']=torch.randn(4,3)*100
        for key in ('p_affinity','affinity_type_logits'):
            torch.testing.assert_close(self.model(**a)[key],self.model(**b)[key],atol=0,rtol=0)

    def test_structure_encoder_independent_of_static_prior_summary(self):
        a=fixture();sel=self.model._select_edges(a['static_prior'],a['candidate_lig_pos'],a['candidate_res_pos'],a['atom_batch'],a['res_batch'])
        args={k:a[k] for k in ('candidate_prot_atom_pos','prot_atom_res_index','prot_atom_valid','prot_atom_feat','prot_atom_is_sidechain','prot_atom_is_backbone')}
        x=self.model._atom_site_features(sel[0],sel[1],a['candidate_lig_pos'],edge_prior_summary=torch.zeros(len(sel[0]),4),**args)
        y=self.model._atom_site_features(sel[0],sel[1],a['candidate_lig_pos'],edge_prior_summary=torch.randn(len(sel[0]),4)*10,**args)
        for v,w in zip(x,y):torch.testing.assert_close(v,w,atol=0,rtol=0)

    def test_protein_atom_order_invariance(self):
        a=fixture();b=copy.deepcopy(a);p=torch.tensor([5,0,3,1,4,2])
        for key in ('candidate_prot_atom_pos','prot_atom_res_index','prot_atom_batch','prot_atom_valid','prot_atom_feat','prot_atom_is_sidechain','prot_atom_is_backbone'):
            b[key]=b[key][p]
        for key in ('p_affinity','affinity_type_logits'):
            torch.testing.assert_close(self.model(**a)[key],self.model(**b)[key],atol=2e-6,rtol=2e-5)

    def test_structure_coordinates_have_gradient(self):
        a=fixture();a['candidate_lig_pos'].requires_grad_();a['candidate_prot_atom_pos'].requires_grad_()
        self.model(**a)['p_affinity'].sum().backward()
        for key in ('candidate_lig_pos','candidate_prot_atom_pos'):
            self.assertTrue(torch.isfinite(a[key].grad).all())
            self.assertGreater(float(a[key].grad.abs().sum()),0)

    def test_required_structure_fails_clearly(self):
        a=fixture();a.pop('prot_atom_feat')
        with self.assertRaises(ValueError):self.model(**a)

    def test_vectorized_atom_sites_preserve_outputs_and_gradients(self):
        a=fixture()
        # Unequal observed atom counts exercise padding and absent sidechains.
        a['prot_atom_valid'][2]=False
        a['prot_atom_is_sidechain'][3:]=False
        a['candidate_lig_pos'].requires_grad_()
        a['candidate_prot_atom_pos'].requires_grad_()
        outputs=[]; gradients=[]
        for vectorized in (False,True):
            self.model.atom_site_vectorized=vectorized
            self.model.zero_grad(set_to_none=True)
            for key in ('candidate_lig_pos','candidate_prot_atom_pos'):a[key].grad=None
            out=self.model(**a)
            outputs.append({k:out[k].detach().clone() for k in ('p_affinity','affinity_type_logits')})
            (out['p_affinity'].sum()+out['affinity_type_logits'].sum()).backward()
            gradients.append({n:p.grad.clone() for n,p in self.model.named_parameters() if p.grad is not None})
            for key in ('candidate_lig_pos','candidate_prot_atom_pos'):
                gradients[-1][key]=a[key].grad.clone()
        for key in outputs[0]:
            torch.testing.assert_close(outputs[0][key],outputs[1][key],atol=1e-5,rtol=1e-5)
        self.assertEqual(set(gradients[0]),set(gradients[1]))
        for key in gradients[0]:
            torch.testing.assert_close(gradients[0][key],gradients[1][key],atol=1e-5,rtol=1e-4)

    def test_migration_copies_backbone_but_resets_changed_semantics(self):
        old=TerminalAffinityTypedScorer(self.cfg)
        result=self.model.load_compatible({'scorer':old.state_dict(),'global_step':5017})
        self.assertIn('blocks.0.row_msg.net.0.weight',result['copied_keys'])
        self.assertIn('strain_atom_proj.1.weight',result['initialized_keys'])
        self.assertIn('sigma_head.weight',result['removed_keys'])
        self.assertFalse(result['optimizer_restored'])
        torch.testing.assert_close(self.model.blocks[0].row_msg.net[0].weight,old.blocks[0].row_msg.net[0].weight)


class VectorizedStructureTests(StructureTests):
    def setUp(self):
        super().setUp()
        self.model.atom_site_vectorized=True


if __name__=='__main__': unittest.main()
