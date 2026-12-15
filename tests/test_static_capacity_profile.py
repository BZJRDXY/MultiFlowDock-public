import ast
import math
from pathlib import Path

import pytest


def helpers():
    p=Path(__file__).resolve().parents[1]/'scripts/train_static_center.py'
    tree=ast.parse(p.read_text(encoding='utf-8'))
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('capacity_lr_scale','validate_resume_config')]
    ns={'math':math}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),ns)
    return ns


def test_capacity_schedule_is_exposure_based_and_bounded():
    f=helpers()['capacity_lr_scale']
    assert f(0,100,256)==1.
    assert f(12800,100,256)==1.
    assert f(19200,100,256)==pytest.approx(.505)
    assert f(25600,100,256)==pytest.approx(.01)
    assert f(99999,100,256)==pytest.approx(.01)
    assert f(1920,10,256)==f(19200,100,256)


@pytest.mark.parametrize('args',[(-1,100,256),(0,0,256),(0,100,1)])
def test_capacity_schedule_rejects_bad_arguments(args):
    with pytest.raises(ValueError):helpers()['capacity_lr_scale'](*args)


def test_capacity_resume_cannot_silently_change_profile_or_schedule():
    f=helpers()['validate_resume_config']
    base=dict(sources={'total':100},world_size=1,mode='joint',seed=17,epochs=16,
              lr=1e-4,trunk_lr=1e-5,center_weight=1.,support_weight=1.,grad_accum_steps=1)
    f(base,base)
    with pytest.raises(ValueError,match='fit_capacity_profile'):
        f(dict(base,fit_capacity_profile=True),base)
    a=dict(base,fit_capacity_profile=True,fit_schedule_epochs=256)
    f(a,a)
    with pytest.raises(ValueError,match='fit_schedule_epochs'):
        f(dict(a,fit_schedule_epochs=128),a)


def test_disabling_randomness_preserves_parameters_and_train_mode():
    import torch
    from scripts.train_static_center import disable_capacity_randomness
    m=torch.nn.Sequential(torch.nn.Linear(3,4),torch.nn.Dropout(.2))
    m.ligand_geometry_dropout=.2;m.train()
    before={k:v.clone() for k,v in m.state_dict().items()}
    changed=disable_capacity_randomness(m)
    assert m.training and m[1].training and m[1].p==0 and m.ligand_geometry_dropout==0
    assert changed
    assert all(torch.equal(v,before[k]) for k,v in m.state_dict().items())
