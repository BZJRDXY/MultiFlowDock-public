import unittest
from dataclasses import asdict
import torch
from multiflowdock.models.terminal_affinity_scorer import TerminalAffinityScorerConfig
from multiflowdock.models.terminal_affinity_structure import TerminalAffinityStructureScorer, SCHEMA
from scripts.train_terminal_affinity_endpoints import initialize_structure_scorer
from scripts.train_terminal_complex_quality import validate_trunk_migration


class WarmStartTests(unittest.TestCase):
    def setUp(self):
        cfg = TerminalAffinityScorerConfig(single_dim=8, pair_dim=8, ffn_dim=16, n_layers=1)
        self.model = TerminalAffinityStructureScorer(cfg, structure_hidden=32)
        self.checkpoint = dict(schema=SCHEMA, config=asdict(self.model.cfg),
            scorer=self.model.state_dict(), structure_hidden=32, global_step=17, epoch=2)

    def test_all_structure_parameters_preserved(self):
        model, migration = initialize_structure_scorer(self.checkpoint, 32)
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
        self.assertFalse(migration['optimizer_restored'])
        self.assertEqual(migration['initialized_keys'], [])

    def test_hidden_change_rejected(self):
        with self.assertRaisesRegex(ValueError, 'HIDDEN_CHANGED'):
            initialize_structure_scorer(self.checkpoint, 33)

    def test_missing_structure_tensor_rejected(self):
        self.checkpoint['scorer'].pop('structure_scale')
        with self.assertRaises(RuntimeError):
            initialize_structure_scorer(self.checkpoint, 32)

    def test_trunk_change_is_explicit_weights_only(self):
        self.assertFalse(validate_trunk_migration('a', 'a'))
        with self.assertRaises(ValueError): validate_trunk_migration('a', 'b')
        self.assertTrue(validate_trunk_migration('a', 'b', allow_change=True))
        with self.assertRaises(ValueError):
            validate_trunk_migration('a', 'b', allow_change=True, resume=True)


if __name__ == '__main__': unittest.main()
