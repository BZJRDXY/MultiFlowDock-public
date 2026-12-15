import json
import os
from pathlib import Path
import tempfile
import unittest

import gemmi
from tools.prepare_runs_n_poses_pilot_pairs import require_apo_input_frames
from tools.recover_runs_n_poses_followup import manifest_cases


class FollowupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ['MFD_RNP_TEST_DIR'])
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def protein(self, atoms):
        st = gemmi.Structure(); model = gemmi.Model('1'); chain = gemmi.Chain('A')
        residue = gemmi.Residue(); residue.name = 'ALA'; residue.seqid = gemmi.SeqId(1, ' ')
        for name, xyz in atoms.items():
            atom = gemmi.Atom(); atom.name = name; atom.element = gemmi.Element(name[0])
            atom.pos = gemmi.Position(*xyz); residue.add_atom(atom)
        chain.add_residue(residue); model.add_chain(chain); st.add_model(model)
        st.write_pdb(str(self.root / 'apo.pdb'))

    def test_ca_only_is_not_model_input(self):
        self.protein({'CA': [0, 0, 0]})
        with self.assertRaisesRegex(ValueError, 'APO_INPUT_NO_VALID_RESIDUE_FRAME'):
            require_apo_input_frames(self.root)

    def test_complete_frame_uses_existing_contract(self):
        self.protein({'N': [0, 1, 0], 'CA': [0, 0, 0], 'C': [1, 0, 0]})
        self.assertEqual(require_apo_input_frames(self.root)['valid_input_frames'], 1)

    def test_degenerate_frame_not_accepted(self):
        self.protein({'N': [-1, 0, 0], 'CA': [0, 0, 0], 'C': [1, 0, 0]})
        with self.assertRaisesRegex(ValueError, 'APO_INPUT_NO_VALID_RESIDUE_FRAME'):
            require_apo_input_frames(self.root)

    def test_case_identity_and_duplicates(self):
        sample = dict(raw_sample_id='case__apo_assembly_1', sample_uid='uid1')
        (self.root / 'root_manifest.json').write_text(json.dumps(dict(n_published=1, samples=[sample])))
        self.assertEqual(manifest_cases(self.root, {'case'}), ({'case'}, {'uid1'}))
        (self.root / 'root_manifest.json').write_text(json.dumps(dict(n_published=2, samples=[sample, sample])))
        with self.assertRaisesRegex(ValueError, 'NOT_UNIQUE'):
            manifest_cases(self.root, {'case'})


if __name__ == '__main__':
    unittest.main()
