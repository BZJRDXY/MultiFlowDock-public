import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from analyze_trunk_multichain4246 import describe,binned,simple_patterns


class AnalysisTests(unittest.TestCase):
    def test_unknown_not_zero(self):
        self.assertEqual(describe([None,2.])['mean'],2.)
        self.assertEqual(describe([None])['n'],0)

    def test_bins_keep_denominator(self):
        x=binned([None,.5,1.,6.,7.],[1,6])
        self.assertEqual(x['missing'],1);self.assertEqual(sum(x['counts'].values()),4)

    def test_budget_not_called_model_miss(self):
        x=simple_patterns(dict(heavy_center_error_A=8.,Broad_recall=.5,Broad_budget_normalized_recall=1.))
        self.assertIn('LOW_RAW_RECALL_NEAR_BUDGET_UPPER_BOUND',x)
        self.assertNotIn('FAR_CENTER_WITH_BROAD_MISS',x)

    def test_target_definition_not_docking_failure(self):
        x=simple_patterns(dict(heavy_center_error_A=.1,GT8_center_to_ligand_centroid_A=12.))
        self.assertEqual(x,['GT8_CENTER_FIT_NOT_LIGAND_CENTROID_FIT'])

    def test_patterns_can_overlap(self):
        x=simple_patterns(dict(heavy_center_error_A=.1,Broad_recall=.5,Broad_budget_normalized_recall=.6,Global_inrange_MAE_A=7.))
        self.assertIn('GOOD_CENTER_BROAD_MISS',x);self.assertIn('GOOD_CENTER_LARGE_GLOBAL_DISTANCE_ERROR',x)


if __name__=='__main__':unittest.main()
