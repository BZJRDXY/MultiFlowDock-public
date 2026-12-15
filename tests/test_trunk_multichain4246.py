import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from run_trunk_multichain4246 import classify_failure,qualify_order,trim_fit


class EvaluationTests(unittest.TestCase):
    def test_qualified_are_inside_main_population(self):
        rows=[dict(UID=str(i),id=name,n_res=10+i,ligand_heavy_atoms=5) for i,name in enumerate(['ordinary','6h9v','2xys','3uex','another'])]
        ordered=qualify_order(rows,{'0','1','2','3'})
        self.assertEqual([x['id'] for x in ordered[:3]],['6h9v','2xys','3uex'])
        self.assertEqual(len(ordered),5);self.assertEqual(len({x['UID'] for x in ordered}),5)

    def test_no_reference_gap_relabelled_as_model_failure(self):
        self.assertEqual(classify_failure(ValueError('LIGAND_REFERENCE_PARTIAL'),True),'INFERRED_REFERENCE_OR_SCORING_GAP')

    def test_numerics_not_hidden_as_reference(self):
        self.assertEqual(classify_failure(ValueError('NONFINITE_DISTOGRAM'),True),'NUMERICAL_FAILURE')

    def test_oom_stage_is_preserved(self):
        self.assertEqual(classify_failure(RuntimeError('CUDA out of memory'),False),'TRUNK_FORWARD_OOM')
        self.assertEqual(classify_failure(RuntimeError('CUDA out of memory'),True),'INFERRED_SCORING_OOM')

    def test_trim_does_not_change_scalar_metric(self):
        x={'geometry':{'global':{'KL':.2},'sparse':{'KL':.3,'pair_ids':[[1,2]]}}}
        y=trim_fit(x);self.assertEqual(y['geometry']['sparse'],{'KL':.3});self.assertEqual(y['geometry']['global']['KL'],.2)


if __name__=='__main__':unittest.main()
