import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from audit_allpt_near_chain_patterns import align_indices


class NearChainTests(unittest.TestCase):
    def test_missing_termini_matches(self):
        seq='ARNDCQEGHILKMFPSTWYV'*5
        mapping=align_indices(seq,seq[3:])
        self.assertIsNotNone(mapping);self.assertEqual(len(mapping),97)
        self.assertEqual(mapping[3],0)

    def test_unrelated_not_exchangeable(self):
        self.assertIsNone(align_indices('A'*100,'W'*100))

    def test_low_coverage_not_exchangeable(self):
        self.assertIsNone(align_indices('ARNDCQEGHILKMFPSTWYV'*5,'ARNDCQEGHILKMFPSTWYV'))


if __name__=='__main__':unittest.main()
