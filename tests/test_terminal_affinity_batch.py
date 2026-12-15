import copy
from types import SimpleNamespace
import unittest
import torch

from multiflowdock.data_v2.affinity import measured_holo_kwargs, measured_holo_batch_kwargs, terminal_complex_kwargs
from scripts.train_terminal_affinity_endpoints import validate_batch_continuation
from multiflowdock.models.terminal_affinity_scorer import TerminalAffinityScorerConfig, terminal_affinity_loss
from multiflowdock.models.terminal_affinity_typed import TerminalAffinityTypedScorer


def sample(nlig=4, nres=2):
    x = dict(prot_res_pos=torch.zeros(nres, 3), prot_atom_res_index=torch.arange(nres),
        prot_atom_name=['CA']*nres, prot_atom_feat=torch.zeros(nres, 5),
        prot_atom_is_sidechain=torch.zeros(nres, dtype=torch.bool),
        prot_atom_is_backbone=torch.ones(nres, dtype=torch.bool),
        lig_atom_pos_seed=torch.arange(nlig*3).float().reshape(nlig, 3),
        lig_bond_edge_index=torch.tensor([[0, 1], [1, 0]]), lig_bond_edge_attr=torch.zeros(2, 3),
        torsion_v2_dihedral_quads=torch.tensor([[0, 1, 2, 3], [-1, 0, 1, 2]]))
    for key in ('lig_partial_charge', 'lig_is_hbond_donor', 'lig_is_hbond_acceptor',
                'lig_is_aromatic', 'lig_is_hydrophobe'):
        x[key] = torch.zeros(nlig)
    y = dict(target_lig_atom_pos_holo_apo=x['lig_atom_pos_seed']+1,
        target_lig_atom_valid=torch.ones(nlig, dtype=torch.bool),
        target_prot_atom_pos_holo_aligned=torch.arange(nres*3).float().reshape(nres, 3),
        target_prot_atom_valid=torch.ones(nres, dtype=torch.bool))
    return SimpleNamespace(inputs=x, targets=y)


class BatchTests(unittest.TestCase):
    def test_measured_and_generated_complex_share_interface(self):
        a=sample()
        generated=terminal_complex_kwargs(a.inputs,a.targets['target_lig_atom_pos_holo_apo'],
            a.targets['target_prot_atom_pos_holo_aligned'],a.targets['target_prot_atom_valid'],'cpu')
        measured=measured_holo_kwargs(a,'cpu')
        for key in measured:torch.testing.assert_close(measured[key],generated[key])

    def test_partial_microbatch_preserves_sample_mean_and_gradients(self):
        torch.manual_seed(7)
        model=TerminalAffinityTypedScorer(TerminalAffinityScorerConfig(
            single_dim=8,pair_dim=8,ffn_dim=16,n_layers=1,dropout=0))
        body=torch.randn(7,16); labels=torch.arange(7).float(); types=torch.tensor([0,1,2,0,1,2,0])
        def backward(size):
            model.zero_grad(set_to_none=True)
            for start in range(0,7,size):
                end=min(start+size,7)
                loss,_=terminal_affinity_loss(model._readout(body[start:end]),labels[start:end],
                    torch.ones(end-start,dtype=torch.bool),types[start:end],w_nll=.01,w_type=.03)
                (loss*(end-start)/7).backward()
            return {n:p.grad.clone() for n,p in model.named_parameters() if p.grad is not None}
        singles=backward(1); packed=backward(4)
        for key in singles: torch.testing.assert_close(singles[key],packed[key],atol=1e-6,rtol=1e-5)

    def test_single_is_unchanged(self):
        a = sample()
        single = measured_holo_kwargs(a, 'cpu')
        packed = measured_holo_batch_kwargs([a], 'cpu')
        for key in single:
            torch.testing.assert_close(single[key], packed[key])

    def test_indices_masks_and_coordinates_are_disjoint(self):
        a,b = sample(),sample(5,3)
        b.targets['target_prot_atom_valid'][-1] = False
        out = measured_holo_batch_kwargs([a,b], 'cpu')
        self.assertEqual(out['atom_batch'].tolist(), [0]*4+[1]*5)
        self.assertEqual(out['res_batch'].tolist(), [0]*2+[1]*3)
        self.assertEqual(out['prot_atom_res_index'].tolist(), list(range(5)))
        self.assertEqual(out['candidate_res_valid'].tolist(), [True]*4+[False])
        self.assertEqual(out['lig_bond_edge_index'].tolist(), [[0,1,4,5],[1,0,5,4]])
        self.assertEqual(out['torsion_dihedral_quads'][2].tolist(), [4,5,6,7])
        self.assertEqual(out['torsion_dihedral_quads'][3].tolist(), [-1,4,5,6])
        torch.testing.assert_close(out['candidate_lig_pos'][4:],b.targets['target_lig_atom_pos_holo_apo'])
        self.assertEqual(b.inputs['lig_bond_edge_index'][0,0],0)

    def test_empty_batch_rejected(self):
        with self.assertRaises(ValueError): measured_holo_batch_kwargs([], 'cpu')

    def test_continuation_only_changes_runtime_batch(self):
        old = dict(effective_batch=16, accumulation=16,batch_per_gpu=1,
            output_dir='old',checkpoint_dir='old',manifest_sha256='fixed',epochs=20,
            source_sha256={'scripts/train_terminal_affinity_endpoints.py':'old',
                'multiflowdock/data_v2/affinity.py':'old','model.py':'same'})
        new = copy.deepcopy(old)
        new.update(accumulation=4,batch_per_gpu=4,batch_size=4,output_dir='new',checkpoint_dir='new')
        new['source_sha256']['scripts/train_terminal_affinity_endpoints.py']='new'
        validate_batch_continuation(old,new)
        for key,value in [('effective_batch',32),('epochs',30),('manifest_sha256','different')]:
            bad=copy.deepcopy(new);bad[key]=value
            with self.assertRaises(ValueError):validate_batch_continuation(old,bad)
        bad=copy.deepcopy(new);bad['source_sha256']['model.py']='new'
        with self.assertRaises(ValueError):validate_batch_continuation(old,bad)

    def test_authorized_effective_batch_transition_remains_config_locked(self):
        old=dict(effective_batch=16,batch_size=16,manifest_sha256='fixed',epochs=20,
            source_sha256={'scripts/train_terminal_affinity_endpoints.py':'old','model.py':'same'})
        new=copy.deepcopy(old)
        new.update(effective_batch=64,batch_size=64,allow_effective_batch_change=True)
        with self.assertRaises(ValueError):validate_batch_continuation(old,new)
        validate_batch_continuation(old,new,allow_effective_batch_change=True)
        bad=copy.deepcopy(new);bad['manifest_sha256']='different'
        with self.assertRaises(ValueError):
            validate_batch_continuation(old,bad,allow_effective_batch_change=True)

    def test_explicit_epoch_extension_preserves_scientific_config(self):
        old=dict(effective_batch=16,batch_size=16,manifest_sha256='fixed',epochs=20,
            source_sha256={'scripts/train_terminal_affinity_endpoints.py':'old','model.py':'same'})
        new=copy.deepcopy(old)
        new.update(epochs=40,allow_epoch_extension=True)
        with self.assertRaises(ValueError):validate_batch_continuation(old,new)
        validate_batch_continuation(old,new,allow_epoch_extension=True)
        for key,value in [('epochs',20),('epochs',10),('manifest_sha256','changed'),
                          ('effective_batch',32)]:
            bad=copy.deepcopy(new);bad[key]=value
            with self.assertRaises(ValueError):
                validate_batch_continuation(old,bad,allow_epoch_extension=True)
        bad=copy.deepcopy(new);bad['source_sha256']['model.py']='changed'
        with self.assertRaises(ValueError):
            validate_batch_continuation(old,bad,allow_epoch_extension=True)


if __name__ == '__main__': unittest.main()
