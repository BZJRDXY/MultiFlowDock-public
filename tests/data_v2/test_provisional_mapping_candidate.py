import copy
import pytest
from test_assembly_mapping_geometry import tables
from multiflowdock.coflowdock.assembly_mapping import (
    validate_provisional_mapping,PROVISIONAL_PROTOCOL,ACCEPTED_REPAIR_STATES)
from tools.build_provisional_mapping_candidates import select_candidate


def fixture():
    apo,holo=tables()
    cm={'A':'B','B':'C','C':'A'}
    mapping={k:(cm[k[0]],k[1],k[2]) for k in apo}
    meta=dict(chain_map=cm,assembly_mapping=dict(protocol=PROVISIONAL_PROTOCOL,
        status='HEURISTIC_PROVISIONAL_CANDIDATE'))
    return apo,holo,mapping,meta


def test_provisional_requires_explicit_metadata_and_is_not_installable():
    a,h,m,meta=fixture()
    assert validate_provisional_mapping(a,h,list(a),m,meta)[0]==m
    assert meta['assembly_mapping']['status'] not in ACCEPTED_REPAIR_STATES
    with pytest.raises(ValueError,match='EXPLICIT_PROVISIONAL'):
        validate_provisional_mapping(a,h,list(a),m,dict(chain_map=meta['chain_map']))


def test_provisional_rejects_duplicate_target_and_missing_observation():
    a,h,m,meta=fixture();keys=list(m);m[keys[1]]=m[keys[0]]
    with pytest.raises(ValueError,match='NOT_INJECTIVE'):
        validate_provisional_mapping(a,h,list(a),m,meta)
    a,h,m,meta=fixture();del h[next(iter(m.values()))]
    with pytest.raises(ValueError,match='NOT_OBSERVED'):
        validate_provisional_mapping(a,h,list(a),m,meta)


def test_provisional_rejects_chemical_mismatch():
    a,h,m,meta=fixture();h[next(iter(m.values()))]['resname']='CYS'
    with pytest.raises(ValueError,match='COMPONENT_MISMATCH'):
        validate_provisional_mapping(a,h,list(a),m,meta)


def test_provisional_representative_is_reproducible_not_claimed_unique():
    first=dict(chain_map={'A':'B','B':'A'},direct_sequence_compatible=True,direct_fixed_rmsd_a=.5,
               old_baseline_residue_loss_n=0,recovered_extra_n=0,
               chain_sequence_statistics={'A':dict(identity=.99,coverage=.98),'B':dict(identity=.99,coverage=.98)})
    second=dict(first,chain_map={'A':'A','B':'B'},direct_fixed_rmsd_a=.52)
    d=dict(candidates=[first,second],original_status='AMBIGUOUS_ASSEMBLY_ASSIGNMENT_REVIEW_REQUIRED',
           baseline_common_rmsd_a=25,original_search_complete=True)
    c,e=select_candidate(d);assert c['chain_map']==second['chain_map']
    d['candidates'].reverse();assert select_candidate(d)[0]==c
    assert e['biological_correspondence_unique'] is False and e['near_candidate_n']==2


def test_one_relaxed_pass_records_low_sequence_confidence_and_exact_values():
    c=dict(chain_map={'A':'A'},direct_sequence_compatible=False,direct_fixed_rmsd_a=.7,
        old_baseline_residue_loss_n=4,recovered_extra_n=2,
        chain_sequence_statistics={'A':dict(identity=.87,coverage=.91)})
    d=dict(candidates=[c],original_status='AMBIGUOUS_ASSEMBLY_ASSIGNMENT_REVIEW_REQUIRED',
           baseline_common_rmsd_a=20,original_search_complete=True)
    with pytest.raises(ValueError,match='NO_SEQUENCE_COMPATIBLE'):select_candidate(d)
    _,e=select_candidate(d,.8)
    assert e['minimum_chain_identity']==.87 and e['minimum_chain_coverage']==.91
    assert e['low_sequence_confidence'] is True and e['sequence_confidence_tier']=='GE80_LT90'
