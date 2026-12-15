import json
import pytest
from scripts.train_static_dp53 import reconcile_metrics


def journal(path,n):path.write_text(''.join(json.dumps({'update':i})+'\n' for i in range(1,n+1)))


def test_uncommitted_tail_archived_not_counted(tmp_path):
    p=tmp_path/'metrics.jsonl';journal(p,25)
    reconcile_metrics(p,20)
    assert len(p.read_text().splitlines())==20
    assert len(next(tmp_path.glob('*.before_reconcile_*')).read_text().splitlines())==25
    reconcile_metrics(p,20)
    assert len(list(tmp_path.glob('*.before_reconcile_*')))==1


def test_missing_last_row_from_saved_receipt(tmp_path):
    p=tmp_path/'metrics.jsonl';journal(p,19)
    reconcile_metrics(p,20,{'update':20,'UID':'committed'})
    assert json.loads(p.read_text().splitlines()[-1])['UID']=='committed'
    with pytest.raises(ValueError):reconcile_metrics(p,23)


def test_partial_uncommitted_line_repaired(tmp_path):
    p=tmp_path/'metrics.jsonl';journal(p,20)
    with p.open('a') as f:f.write('{"update":21')
    reconcile_metrics(p,20)
    assert len(p.read_text().splitlines())==20
