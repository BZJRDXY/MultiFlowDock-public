"""Focused decision tests for the collection contract, independent of extraction."""
import unittest

from collection_policy import chemical_conflicts, relation_decision, site_occupancy


class CollectionPolicyTests(unittest.TestCase):
    def test_empty_visible_site_is_supported(self):
        self.assertEqual(site_occupancy([], 'ATP', mapped_site_observed=True,
                                       complete_site_mapping=True)[0], 'SITE_APO_SUPPORTED')

    def test_normal_receptor_contact_is_environment(self):
        contact = dict(component='LEU', environment_role='structural_receptor_polymer')
        self.assertEqual(site_occupancy([contact], 'ATP', mapped_site_observed=True,
                                       complete_site_mapping=True)[0], 'SITE_APO_WITH_ENVIRONMENT')

    def test_foreign_buffer_is_unknown_not_occupied_or_empty(self):
        contact = dict(component='EDO', environment_role='source_artifact_candidate')
        self.assertEqual(site_occupancy([contact], 'ATP', mapped_site_observed=True,
                                       complete_site_mapping=True)[0], 'UNKNOWN')

    def test_target_occupancy_survives_missing_part_of_site(self):
        contact = dict(component='ATP', environment_role='nonpolymer_role_unknown', same_site_occupancy_supported=True)
        self.assertEqual(site_occupancy([contact], 'ATP', mapped_site_observed=True,
                                       complete_site_mapping=False)[0], 'OCCUPIED')

    def test_same_name_and_proximity_alone_are_not_occupancy_proof(self):
        contact = dict(component='ATP', environment_role='nonpolymer_role_unknown')
        self.assertEqual(site_occupancy([contact], 'ATP', mapped_site_observed=True,
                                       complete_site_mapping=True)[0], 'UNKNOWN')

    def test_unobserved_or_partial_site_is_unknown(self):
        for observed, complete in [(False, True), (True, False)]:
            self.assertEqual(site_occupancy([], 'ATP', mapped_site_observed=observed,
                                           complete_site_mapping=complete)[0], 'UNKNOWN')

    def test_ancillary_graph_and_assembly_warnings_are_not_conflicts(self):
        warnings = ['CCD_OBSERVED_ATOM_COVERAGE_MISMATCH', 'CCD_FORMAL_CHARGE_UNKNOWN',
                    'MULTI_COMPONENT_CHEMISTRY_REQUIRES_DEPOSITED_CONNECTIONS',
                    'COVALENT_CONTEXT_SPECIAL_EXPORT_REQUIRES_REVIEW',
                    'BIOLOGICAL_ASSEMBLY_UNCONFIRMED_FOR_ASU_CHAIN_GROUP']
        self.assertEqual(chemical_conflicts(warnings), [])

    def test_element_and_stereo_conflict_remain_explicit(self):
        reasons = ['CHEMISTRY:CCD_ELEMENT_MISMATCH', 'CHEMISTRY:CCD_COORDINATE_STEREO_CONFLICT:C1']
        self.assertEqual(chemical_conflicts(reasons), reasons)

    def test_partial_local_correspondence_can_support_relation(self):
        self.assertEqual(relation_decision(coordinate_pass=True, independent_experimental_pair=True,
                         mapped_contact_residues=4, correspondence_ambiguous=False, serious_conflicts=[]), 'SUPPORTED')

    def test_no_invented_correspondence_or_nonexperimental_apo(self):
        for independent, mapped, ambiguous in [(False, 5, False), (True, 0, False), (True, 5, True)]:
            self.assertEqual(relation_decision(coordinate_pass=True, independent_experimental_pair=independent,
                             mapped_contact_residues=mapped, correspondence_ambiguous=ambiguous,
                             serious_conflicts=[]), 'UNKNOWN')

    def test_coordinate_pass_never_overrides_explicit_conflict(self):
        self.assertEqual(relation_decision(coordinate_pass=True, independent_experimental_pair=True,
                         mapped_contact_residues=5, correspondence_ambiguous=False,
                         serious_conflicts=['CCD_ELEMENT_MISMATCH']), 'CONFLICT_REVIEW')


if __name__ == '__main__':
    unittest.main()
