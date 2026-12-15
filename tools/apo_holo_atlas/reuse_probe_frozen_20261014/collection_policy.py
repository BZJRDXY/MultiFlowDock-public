"""Independent structure-collection axes; ancillary warnings do not imply occupancy.

Distances annotate observed site contacts. A foreign component with uncertain
role keeps occupancy unknown; a normal receptor-chain contact is environment.
"""

POLICY_ID = 'structure_relation_collection_v2_20261012'


def site_occupancy(contacts, target_ccd, *, mapped_site_observed, complete_site_mapping):
    if any(c['component'] == target_ccd and c.get('same_site_occupancy_supported') is True
           for c in contacts):
        return 'OCCUPIED', ['TARGET_COMPONENT_WITH_MATCHED_DEPOSITED_BINDING_PARTNERS']
    if not mapped_site_observed or not complete_site_mapping:
        return 'UNKNOWN', ['SITE_MAPPING_OR_VISIBILITY_INCOMPLETE']
    unresolved = [c for c in contacts if c.get('environment_role') != 'structural_receptor_polymer']
    if unresolved:
        return 'UNKNOWN', ['FOREIGN_SITE_COMPONENT_ROLE_UNCONFIRMED']
    return ('SITE_APO_WITH_ENVIRONMENT' if contacts else 'SITE_APO_SUPPORTED'), []


def chemical_conflicts(reasons):
    markers = ('CCD_ELEMENT_MISMATCH', 'CCD_COORDINATE_STEREO_CONFLICT',
               'CCD_OBSERVED_ATOM_NAME_IDENTITY_CONFLICT', 'CIF_ATOM_IDENTITY',
               'CIF_COORDINATE', 'SOURCE_COORDINATE_MISMATCH', 'SDF_ELEMENT_CHANGED',
               'SDF_AND_HOLO_FRAME_MISMATCH', 'EMPTY_OR_NONFINITE')
    return [reason for reason in reasons if any(marker in reason for marker in markers)]


def relation_decision(*, coordinate_pass, independent_experimental_pair, mapped_contact_residues,
                      correspondence_ambiguous, serious_conflicts):
    if serious_conflicts:
        return 'CONFLICT_REVIEW'
    if not coordinate_pass or not independent_experimental_pair:
        return 'UNKNOWN'
    if correspondence_ambiguous or mapped_contact_residues == 0:
        return 'UNKNOWN'
    return 'SUPPORTED'
