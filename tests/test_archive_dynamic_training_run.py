import json
from pathlib import Path

from tools.archive_dynamic_training_run import archive


def test_archive_survives_original_run_and_subset_removal(tmp_path):
    import shutil
    outputs = tmp_path/'outputs'
    run = outputs/'training'
    (run/'recovery').mkdir(parents=True)
    (run/'recovery/training_state_latest.pt').write_bytes(b'checkpoint-optimizer-rng')
    (run/'run_config.json').write_text('{}')
    (run/'metrics.jsonl').write_text('{"step":42}\n')
    (run/'obsolete.pt').write_bytes(b'old')
    subset = run/'subset.json'
    subset.write_text('{"train":[1,2]}')
    root = tmp_path/'dataset'
    root.mkdir()
    (root/'root_manifest.json').write_text('{}')
    (outputs/'training.auto_oom.log').write_text('training history')
    payload = dict(model={}, optimizer={}, rng_states_by_rank=[{}], global_step=42,
                   epoch=3, completed_batches_in_epoch=2, quarantined_sample_uids=['excluded'],
                   training_contract=dict(subset_file=str(subset), pt_roots=[str(root)]))
    dest, receipt = archive(run, outputs, lambda p: payload)
    shutil.rmtree(run)
    assert (dest/'run/recovery/training_state_latest.pt').read_bytes() == b'checkpoint-optimizer-rng'
    assert (dest/'run/metrics.jsonl').is_file()
    assert not (dest/'run/obsolete.pt').exists()
    assert json.loads((dest/'inputs/subset.json').read_text())['train'] == [1,2]
    assert (dest/'inputs/quarantined_sample_uids.txt').read_text() == 'excluded\n'
    assert (dest/'adjacent/training.auto_oom.log').read_text() == 'training history'
    assert json.loads((dest/'ARCHIVE_COMPLETE.json').read_text())['global_step'] == 42
    assert receipt['original_run'] == str(run.resolve())
