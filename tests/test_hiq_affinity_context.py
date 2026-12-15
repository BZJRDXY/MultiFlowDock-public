import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from audit_hiq_affinity_context import assay_context, entity_matches, moad_measurement


def test_moad_ka_is_reciprocal_not_direct_kd():
    assert moad_measurement(dict(measurement='Ka', magnitude='1000000', units='M^-1')) == ('Kd', 6)


def test_moad_ic50_units():
    endpoint, p = moad_measurement(dict(measurement='ic50', magnitude='100', units='nM'))
    assert endpoint == 'IC50' and p == pytest.approx(7)


def test_moad_invalid_unit_not_guessed():
    with pytest.raises(ValueError):
        moad_measurement(dict(measurement='Ka', magnitude='1000', units='uM'))


def test_observed_chain_maps_to_correct_entity():
    q = dict(holo_sequences={'A': 'ACDEFGHIKLMNPQRSTVWY' * 4})
    entities = [dict(entity_id='1', sequence='W' * 80),
                dict(entity_id='2', sequence=q['holo_sequences']['A'])]
    assert entity_matches(q, entities) == {'A': ['2']}


def test_assay_unknown_not_assumed_binding():
    assert assay_context([]) == 'UNKNOWN_ASSAY_CONTEXT'


def test_cellular_assay_and_mixed_context_are_held():
    assert assay_context(['cell proliferation IC50']) == 'CELLULAR_DESCRIPTION_REVIEW'
    assert assay_context(['cell proliferation IC50', 'enzyme activity assay']) == 'MIXED_ASSAY_CONTEXT_REVIEW'


def test_biochemical_description_not_cellular_abstract_rule():
    assert assay_context(['inhibition of purified kinase']) == 'NO_EXPLICIT_CELLULAR_EVIDENCE_IN_MATCHED_DESCRIPTIONS'
