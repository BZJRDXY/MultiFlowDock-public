import copy
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from train_terminal_complex_quality import initialize_model
from multiflowdock.models.terminal_complex_quality import SCHEMA
from test_terminal_complex_quality import conditioned_model
from multiflowdock.models.terminal_pose_quality import SCHEMA as POSE_SCHEMA


def test_conditioned_component_preserves_all_weights():
    model = conditioned_model('static_interaction')
    with torch.no_grad():
        model.static_condition.weight.fill_(.1)
    saved = dict(schema=SCHEMA, model=copy.deepcopy(model.state_dict()),
                 config=dict(cfg=asdict(model.cfg), pose_cfg=asdict(model.pose_cfg)))
    restored, receipt = initialize_model(saved, 'static_interaction')
    assert all(torch.equal(v, restored.state_dict()[k]) for k,v in model.state_dict().items())
    assert receipt['initialization']=='strict_complex_weights_fresh_AdamW_new_cursor'
    with pytest.raises(ValueError, match='CONDITIONING_CHANGED'):
        initialize_model(saved, 'none')


def test_legacy_pose_still_migrates_without_changing_weights():
    model = conditioned_model('none').pose
    saved = dict(schema=POSE_SCHEMA, model=model.state_dict(), config=dict(cfg=asdict(model.cfg)))
    restored, receipt = initialize_model(saved, 'none')
    assert all(torch.equal(v, restored.pose.state_dict()[k]) for k,v in model.state_dict().items())
    assert receipt['initialization']=='strict_v1_weights_new_branches_fresh_AdamW_new_cursor'


def test_rank_protocol_migration_resets_only_final_rank_projection():
    model = conditioned_model('static_interaction')
    with torch.no_grad():
        model.rank_head.net[-1].weight.fill_(.5)
        model.rank_head.net[-1].bias.fill_(20.)
    saved = dict(schema=SCHEMA, model=copy.deepcopy(model.state_dict()),
                 config=dict(cfg=asdict(model.cfg), pose_cfg=asdict(model.pose_cfg)))
    restored, receipt = initialize_model(saved, 'static_interaction',
        rank_protocol='normalized_softsign_margin_v2')
    reset=receipt['rank_migration']['reset_keys']
    assert len(reset)==2 and restored.cfg.rank_protocol=='normalized_softsign_margin_v2'
    for key,value in model.state_dict().items():
        if key in reset:assert torch.count_nonzero(restored.state_dict()[key])==0
        else:assert torch.equal(value,restored.state_dict()[key])


