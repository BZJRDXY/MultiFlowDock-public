import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.resume_rnp_sequence_cohort import resume_plan, reusable_pairs


def test_resume_keeps_original_batches_and_excludes_verified():
    config = dict(selected_cases=['a', 'b', 'c', 'd', 'e'], args=dict(batch_targets=2))
    status = dict(batches=[dict(batch='/old/batches/0001', status='BATCH_COMPLETE'),
                           dict(batch='/old/batches/0002', status='FAILED_UNACCEPTED')])
    groups, done, pending = resume_plan(config, status, {'a', 'c'})
    assert len(groups) == 3 and done == {1}
    assert pending == [(2, ['d']), (3, ['e'])]


def test_preparation_reuse_requires_complete_unresolved_cases(tmp_path):
    (tmp_path/'status.json').write_text(json.dumps(dict(status='PILOT_PAIR_PREPARATION_COMPLETE')))
    (tmp_path/'selected.jsonl').write_text(json.dumps(dict(case_id='a'))+'\n')
    assert reusable_pairs(tmp_path, {'a', 'b'})
    assert not reusable_pairs(tmp_path, {'b'})
    (tmp_path/'status.json').write_text(json.dumps(dict(status='PREPARING')))
    assert not reusable_pairs(tmp_path, {'a'})
