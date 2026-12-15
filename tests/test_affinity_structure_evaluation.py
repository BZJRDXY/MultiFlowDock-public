import unittest

from tools.evaluate_affinity_structure import summarize


class AffinityEvaluationMetricsTest(unittest.TestCase):
    def test_regression_and_type_confusion(self):
        rows = [dict(target=1., pred=1.5, type_target=0, type_pred=0,
                     type_probabilities=[.8, .2]),
                dict(target=3., pred=2.5, type_target=1, type_pred=0,
                     type_probabilities=[.6, .4])]
        result = summarize(rows)
        self.assertEqual(result['n'], 2)
        self.assertEqual(result['mae'], .5)
        self.assertEqual(result['rmse'], .5)
        self.assertEqual(result['bias'], 0.)
        self.assertEqual(result['type_confusion_actual_by_pred'], [[1, 0], [1, 0]])
        self.assertEqual(result['type_balanced_accuracy'], .5)
        self.assertEqual(result['r2'], .75)

    def test_constant_target_is_not_fake_correlation(self):
        row = dict(target=2., pred=2., type_target=1, type_pred=1,
                   type_probabilities=[.1, .9])
        result = summarize([row])
        self.assertIsNone(result['pearson'])
        self.assertIsNone(result['spearman'])
        self.assertIsNone(result['r2'])
        self.assertEqual(result['type_majority_baseline'], 1.)
        self.assertEqual(summarize([]), {'n': 0})


if __name__ == '__main__':
    unittest.main()
