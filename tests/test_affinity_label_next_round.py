import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from review_affinity_label_next_round import mass_measurement, hiq_measurement, component_matrix
from review_hiq_affinity_candidates import source_measurements, review


class NextRoundTests(unittest.TestCase):
    def test_mass_units(self):
        a = dict(standard_units='ug.mL-1', standard_value=1, standard_type='Ki', standard_relation='=')
        self.assertAlmostEqual(mass_measurement(a, 1000)['p_value'], 6)
        a['standard_relation'] = '>'
        self.assertEqual(mass_measurement(a, 1000)['relation'], '>')

    def test_invalid_mass(self):
        a = dict(standard_units='ug.mL-1', standard_value=1, standard_type='Ki')
        for mw in (None, 0, -1, float('nan'), float('inf')):
            self.assertIsNone(mass_measurement(a, mw))
        a['standard_value'] = -1
        self.assertIsNone(mass_measurement(a, 1000))

    def test_metadata_log_sign_is_not_used(self):
        row = {'Binding Affinity Measurement': 'ki', 'Binding Affinity Value': '0.4',
               'Binding Affinity Unit': 'uM', 'Binding Affinity Sign': '=', 'Log Binding Affinity': '-6.39794'}
        self.assertAlmostEqual(hiq_measurement(row)['p_value'], 6.39794000867)
        row['Binding Affinity Sign'] = '<'
        self.assertEqual(hiq_measurement(row)['relation'], '<')
        row['Binding Affinity Unit'] = 'fM'
        self.assertAlmostEqual(hiq_measurement(row)['p_value'], 15.39794000867)

    def test_metadata_invalid(self):
        self.assertIsNone(hiq_measurement({}))
        self.assertIsNone(hiq_measurement({'Binding Affinity Measurement': 'EC50'}))

    def test_component_coverage_not_any_component(self):
        seq = 'ACDEFGHIKLMNPQRSTVWY' * 5
        q = {'holo_sequences': {'A': seq}}
        self.assertEqual(component_matrix(q, [seq, 'W' * 100]), {'A': [0]})

    def test_association_constant_conversion(self):
        self.assertAlmostEqual(list(source_measurements('Ka=200000M^-1'))[0]['p_value'], 5.30102999566)
        self.assertEqual(list(source_measurements('Ka=0M^-1')), [])
        self.assertEqual(list(source_measurements('Ka=20uM^-1')), [])

    def test_extreme_candidate_not_published(self):
        r = dict(disposition='CANDIDATE_REQUIRES_SOURCE_REVIEW', p_value=-2.9)
        result = review(r, {}, [])
        self.assertEqual(result['source_review'], 'EXTREME_VALUE_OR_UNIT_REQUIRES_ORIGINAL_SOURCE')

    def test_source_target_match_required(self):
        seq = 'ACDEFGHIKLMNPQRSTVWY' * 5
        r = dict(disposition='CANDIDATE_REQUIRES_SOURCE_REVIEW', p_value=6., system_key='x', endpoint='Kd',
                 source_metadata={'Binding Affinity Source': 'MOAD', 'Ligand Name': 'ABC'})
        q = {'x': {'holo_sequences': {'A': seq}}}
        row = dict(ligand_ids_or_files='ABC', receptor_sequences=seq, affinity_binding_moads='Ka=1000000M^-1')
        self.assertEqual(review(r, q, [row])['source_review'], 'SOURCE_VALUE_AND_RECEPTOR_CONFIRMED')
        row['receptor_sequences'] = 'W' * 100
        self.assertEqual(review(r, q, [row])['source_review'], 'SOURCE_VALUE_CONFIRMED_RECEPTOR_REVIEW')


if __name__ == '__main__':
    unittest.main()
