import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('continue_gpu',
    Path(__file__).resolve().parents[2] / 'scripts/continue_dynamic_gpu_schedule.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_replay_removes_old_deadline_but_preserves_training():
    saved = dict(pt_root=['one', 'two'], stop_at='old-deadline', init_checkpoint='old',
                 resume_state='older', epochs=10, max_steps=100, lr=0.0001,
                 protein_source_policy='apo_near_v1', grad_accum_steps=2)
    args = module.training_args(saved, Path('/run'))
    assert '--stop-at' not in args and '--init-checkpoint' not in args
    assert '--resume-state' not in args
    assert args.count('--pt-root') == 2
    assert args[args.index('--max-steps') + 1] == '0'
    assert args[args.index('--lr') + 1] == '0.0001'
    assert saved['stop_at'] == 'old-deadline'
