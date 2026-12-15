import unittest
from tools.prepare_runs_n_poses_multichain import reliable_pairs, unique_assignment, contact_connected


def residues(names):
    return [dict(name=n, key=('A','A',str(i+1),''), atoms={'CA': [i*3.8,0.,0.]}) for i,n in enumerate(names)]


class NativeAssemblyPartialTest(unittest.TestCase):
    def test_mutation_not_a_motion_target(self):
        pairs, meta = reliable_pairs(residues(['ALA','GLY','LYS','VAL']), residues(['ALA','GLY','ARG','VAL']))
        self.assertEqual(pairs, [(0,0),(1,1),(3,3)])
        self.assertEqual(meta['reliable_n'], 3)

    def test_unknown_not_supervised(self):
        pairs, _ = reliable_pairs(residues(['ALA','UNK','VAL']), residues(['ALA','UNK','VAL']))
        self.assertEqual(pairs, [(0,0),(2,2)])

    def test_ambiguous_alignment_intersection(self):
        pairs, meta = reliable_pairs(residues(['ALA','ALA']), residues(['ALA']))
        self.assertGreater(meta['alignment_optima'], 1)
        self.assertEqual(pairs, [])

    def test_anchor_resolves_homodimer_not_homotrimer(self):
        self.assertEqual(unique_assignment({'H1':['A1','A2'],'H2':['A1','A2']}, 'H1','A1'), {'H1':'A1','H2':'A2'})
        with self.assertRaisesRegex(ValueError, 'NOT_UNIQUE'):
            unique_assignment({h:['A1','A2','A3'] for h in ['H1','H2','H3']}, 'H1','A1')

    def test_connected_not_independently_fitted(self):
        left = residues(['ALA','GLY'])
        right = residues(['ALA','GLY'])
        self.assertTrue(contact_connected({'a':left, 'b':right}))
        for r in right:
            r['atoms']['CA'][1] = 100.
        self.assertFalse(contact_connected({'a':left, 'b':right}))

    def test_invalid_target_does_not_contribute_loss_or_gradient(self):
        import torch
        from multiflowdock.dynamic_v2.loss import _masked_mse
        pred=torch.tensor([[2.,2.,2.],[100.,100.,100.]],requires_grad=True)
        target=torch.zeros_like(pred)
        loss=_masked_mse(pred,target,torch.tensor([True,False]))
        self.assertEqual(float(loss),4.)
        loss.backward()
        self.assertTrue(bool(pred.grad[0].ne(0).all()))
        self.assertTrue(bool(pred.grad[1].eq(0).all()))


if __name__ == '__main__':
    unittest.main()
