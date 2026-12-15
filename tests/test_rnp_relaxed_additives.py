import unittest
import gemmi

from tools.prepare_runs_n_poses_pilot_pairs import can_omit_train_additive, connected_residue


class RelaxedAdditiveTest(unittest.TestCase):
    def test_explicit_opt_in_and_connection_guard(self):
        self.assertFalse(can_omit_train_additive('GOL'))
        self.assertTrue(can_omit_train_additive('GOL', relaxed=True))
        self.assertFalse(can_omit_train_additive('GOL', relaxed=True, connected=True))

    def test_metals_cofactors_and_unknown_not_ignored(self):
        for name in ('ZN', 'MG', 'FE', 'NA', 'K', 'HEM', 'FAD', 'ATP', 'UNL'):
            self.assertFalse(can_omit_train_additive(name, relaxed=True))

    def test_deposited_connection_is_residue_specific(self):
        structure = gemmi.Structure()
        chain = gemmi.Chain('A')
        residue = gemmi.Residue()
        residue.seqid = gemmi.SeqId(201, ' ')
        connection = gemmi.Connection()
        connection.partner1.chain_name = 'A'
        connection.partner1.res_id.seqid = gemmi.SeqId(201, ' ')
        structure.connections.append(connection)
        self.assertTrue(connected_residue(structure, chain, residue))
        residue.seqid = gemmi.SeqId(202, ' ')
        self.assertFalse(connected_residue(structure, chain, residue))


if __name__ == '__main__':
    unittest.main()
