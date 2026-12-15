import copy
import random
import numpy as np
import pytest
import torch

from multiflowdock.train.static_sc53_runtime import make_optimizer,phase_for_epoch,set_epoch_learning_rates
from multiflowdock.dynamic_v2.recovery import restore_rng_state
from scripts.train_static_sc53 import checkpoint_payload,atomic_save


def test_ten_natural_epoch_phases_and_lr_endpoints():
    assert [phase_for_epoch(i) for i in range(10)]==list('AABBCCCCCC')
    with pytest.raises(ValueError):phase_for_epoch(10)
    model=torch.nn.Linear(4,2)
    optimizer=make_optimizer(model)
    set_epoch_learning_rates(optimizer,4,0,13)
    assert all(g['lr']==g['base_lr'] for g in optimizer.param_groups)
    set_epoch_learning_rates(optimizer,9,12,13)
    assert all(abs(g['lr']-g['base_lr']*.1)<1e-12 for g in optimizer.param_groups)


def test_complete_adam_rng_save_resume_matches_uninterrupted_updates(tmp_path):
    torch.manual_seed(37);np.random.seed(37);random.seed(37)
    model=torch.nn.Sequential(torch.nn.Linear(4,6),torch.nn.Dropout(.2),torch.nn.Linear(6,2))
    optimizer=make_optimizer(model)
    x=torch.randn(3,4)
    def step(m,o):
        o.zero_grad(set_to_none=True)
        m(x).square().mean().backward();o.step()
    step(model,optimizer)
    payload=checkpoint_payload(model,optimizer,{'UIDs':['a','b']},2,8,27,torch.device('cpu'))
    path=tmp_path/'state.pt';atomic_save(path,payload)
    step(model,optimizer)
    reference=copy.deepcopy(model.state_dict())
    expected=(random.random(),np.random.rand(),torch.rand(2))
    resumed=copy.deepcopy(model);other=make_optimizer(resumed)
    saved=torch.load(path,map_location='cpu',weights_only=False)
    resumed.load_state_dict(saved['model'],strict=True);other.load_state_dict(saved['optimizer'])
    restore_rng_state(saved['rng'],torch.device('cpu'))
    assert saved['epoch']==2 and saved['sample_slot']==8 and saved['optimizer_updates']==27
    step(resumed,other)
    assert all(torch.equal(reference[k],v) for k,v in resumed.state_dict().items())
    actual=(random.random(),np.random.rand(),torch.rand(2))
    assert expected[0]==actual[0] and expected[1]==actual[1] and torch.equal(expected[2],actual[2])
    for pa,pb in zip(optimizer.state.values(),other.state.values()):
        assert pa.keys()==pb.keys()
        assert all(torch.equal(pa[k],pb[k]) if torch.is_tensor(pa[k]) else pa[k]==pb[k] for k in pa)
