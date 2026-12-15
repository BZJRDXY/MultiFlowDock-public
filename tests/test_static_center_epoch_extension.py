"""Exercise resume budget permission without importing the GPU training stack."""
import ast
from pathlib import Path

import pytest


def validator():
    source = Path(__file__).resolve().parents[1] / 'scripts/train_static_center.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'validate_resume_config')
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['validate_resume_config']


def config():
    return dict(sources={'total': 35252}, world_size=1, mode='joint', seed=20260919,
                epochs=10, lr=1e-4, trunk_lr=1e-5, center_weight=1., support_weight=1.,
                grad_accum_steps=1)


def test_same_budget_and_explicit_extension():
    saved = config()
    validator()(dict(saved), saved)
    validator()(dict(saved, epochs=20), saved, allow_epoch_extension=True)


@pytest.mark.parametrize('epochs,allowed', [(20, False), (9, False), (9, True)])
def test_unapproved_or_reduced_budget_rejected(epochs, allowed):
    with pytest.raises(ValueError, match='CENTER_RESUME_CHANGED:epochs'):
        validator()(dict(config(), epochs=epochs), config(), allow_epoch_extension=allowed)


@pytest.mark.parametrize('key,value', [('sources', {'total': 1}), ('world_size', 2),
    ('mode', 'head'), ('seed', 1), ('lr', 2e-4), ('trunk_lr', 2e-5),
    ('center_weight', 2.), ('support_weight', 0.), ('grad_accum_steps', 2)])
def test_extension_cannot_change_other_contract_fields(key, value):
    requested = dict(config(), epochs=20)
    requested[key] = value
    with pytest.raises(ValueError, match=f'CENTER_RESUME_CHANGED:{key}'):
        validator()(requested, config(), allow_epoch_extension=True)


def test_old_resume_defaults_to_legacy_heavy_labels():
    saved=config()
    validator()(dict(saved,static_heavy_target_mode='legacy_alias'),saved)


def test_heavy_label_binding_cannot_change_silently_on_resume():
    saved=config()
    with pytest.raises(ValueError,match='CENTER_RESUME_CHANGED:static_heavy_target_mode'):
        validator()(dict(saved,static_heavy_target_mode='strict_pt_v2'),saved)


def test_new_heavy_binding_resume_matches_same_contract():
    saved=dict(config(),static_heavy_target_mode='strict_pt_v2')
    validator()(dict(saved),saved)
