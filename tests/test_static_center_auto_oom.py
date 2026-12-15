import json
from pathlib import Path
import sys


def test_static_center_auto_oom_quarantines_and_resumes(tmp_path):
    from scripts import run_static_center_auto_oom as runner

    output = tmp_path/'run'
    checkpoint = tmp_path/'checkpoint'
    child = tmp_path/'fake_child.py'
    child.write_text(
        """import argparse
from pathlib import Path
import sys
p=argparse.ArgumentParser()
p.add_argument('--output-dir',type=Path,required=True)
p.add_argument('--checkpoint-dir',type=Path,required=True)
p.add_argument('--sample-exclude-ids-file',type=Path,required=True)
p.add_argument('--resume',action='store_true')
a=p.parse_args()
a.output_dir.mkdir(parents=True,exist_ok=True)
a.checkpoint_dir.mkdir(parents=True,exist_ok=True)
if not a.sample_exclude_ids_file.is_file():
    (a.checkpoint_dir/'training_state_latest.pt').write_bytes(b'recovery')
    print('[CENTER_OOM] sample_uids=[\"sample:one\"]',flush=True)
    raise SystemExit(1)
assert a.resume
assert 'sample:one' in a.sample_exclude_ids_file.read_text()
(a.output_dir/'resumed.ok').write_text('ok')
""",
        encoding='utf-8',
    )
    code = runner.main([
        '--output-dir', str(output), '--checkpoint-dir', str(checkpoint),
        '--sleep-after-oom-sec', '0', '--', sys.executable, str(child),
        '--output-dir', str(output), '--checkpoint-dir', str(checkpoint),
    ])
    assert code == 0
    assert (output/'resumed.ok').read_text() == 'ok'
    assert runner.read_uids(tmp_path/'run.auto_oom_blacklist.txt') == {'sample:one'}
    state = json.loads((tmp_path/'run.auto_resume_state.json').read_text())
    assert state['status'] == 'finished' and state['attempt'] == 2


def test_static_center_oom_marker_parser():
    from scripts.run_static_center_auto_oom import extract_oom_uids

    assert extract_oom_uids('[CENTER_OOM] sample_uids=["a","b"]') == ['a', 'b']
    assert extract_oom_uids('CUDA out of memory') == []
