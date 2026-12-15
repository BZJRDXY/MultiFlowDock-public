import importlib.util
from pathlib import Path

import pytest

spec=importlib.util.spec_from_file_location('broad_once',Path(__file__).resolve().parents[1]/'tools/evaluate_trunk_broad_once.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_coverage_not_threshold_precision():
    score=module.coverage(range(150),range(18,38),range(200))
    assert score['recall']==1 and score['complete']
    assert score['known_background_retained']==130


def test_unknown_is_not_background_and_empty_reference_is_na():
    score=module.coverage([1,2,3],[1],[1,2])
    assert score['unknown_retained']==1 and score['known_background_retained']==1
    assert module.coverage([1],[],[1])['recall'] is None
    with pytest.raises(ValueError):module.coverage([1],[1],[])


def test_missing_target_indices_and_complete_count():
    score=module.coverage([1,3],[1,2,3],[1,2,3])
    assert score['recall']==pytest.approx(2/3)
    assert not score['complete'] and score['missed_indices']==[2]


def test_snapshot_survives_source_atomic_replacement(tmp_path):
    source=tmp_path/'latest.pt';source.write_bytes(b'old_complete')
    link=tmp_path/'snapshot.pt';module.stable_link(source,link)
    pending=tmp_path/'pending.pt';pending.write_bytes(b'new_complete');pending.replace(source)
    assert link.read_bytes()==b'old_complete' and source.read_bytes()==b'new_complete'


def test_missing_cases_not_filled_with_zero():
    result=module.summarize([dict(status='UNMEASURED_OOM')],1)
    assert not result['all_samples_measured']
    assert result['selected_reference']['mean'] is None
    assert result['unavailable']==1


def test_risk_cohort_classes_are_disjoint_and_preserve_original_index():
    rows=[dict(UID=str(i),build_uid='same') for i in range(4)]
    pairs=[(.92,[10,1]),(.79,[30,0]),(.8,[40,0]),(1.,[4])]
    records=[dict(x,status='MEASURED',selected_reference=dict(recall=value,
        target_chain_coverage={str(j):dict(retained_n=n) for j,n in enumerate(retained)}))
        for x,(value,retained) in zip(rows,pairs)]
    assert [(i,g) for i,g,_ in module.risk_cohort(rows,records)]==[(1,'LOW_TOTAL_RECALL'),(2,'HIDDEN_CHAIN_MISS')]
    with pytest.raises(ValueError,match='UID_BUILD_OR_ORDER'):
        module.risk_cohort(rows,list(reversed(records)))
