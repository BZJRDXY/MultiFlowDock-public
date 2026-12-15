import torch
from types import SimpleNamespace
from test_static_dp53 import parent_data
from multiflowdock.models.static_dp53_pocket_v2 import migrate_parent,hard_mean_surrogate
from multiflowdock.train.static_dp53_pocket_v2 import pocket_set_loss
from scripts.train_static_dp53 import global_gate


def test_na_cannot_pass_gate():
    m=dict(true_positive=10,target_residues=10,predicted_residues=10,receptor_residues=100)
    rows=[dict(metrics=dict(m)) for _ in range(10)]
    rows[7]['metrics'].update(conditional_target_available=False,true_positive=None)
    rows[8]['metrics']['true_positive']=rows[9]['metrics']['true_positive']=0
    assert not global_gate(rows,10,dict(recall=.8,max_fraction=.75,required_passes=8))


def test_hard_center_forward_matches_deployment_backward_surrogate():
    z=torch.tensor([2.,-1.,1.],requires_grad=True);pos=torch.tensor([[0.,0,0],[100.,0,0],[4.,0,0]])
    c=hard_mean_surrogate(z,pos)
    assert torch.equal(c,torch.tensor([2.,0,0]))
    c.sum().backward();assert z.grad[1].abs()>0
    assert hard_mean_surrogate(torch.full((3,),-1.),pos) is None


def test_pocket_errors_and_unknowns():
    y=torch.tensor([True,False,False]);k=torch.tensor([True,True,False])
    good=torch.tensor([2.,-2.,100.],requires_grad=True)
    bad=torch.tensor([2.,2.,-100.],requires_grad=True)
    assert pocket_set_loss(bad,y,k)>pocket_set_loss(good,y,k)
    pocket_set_loss(good,y,k).backward();assert good.grad[2]==0


def test_seed_workspace_gradient_and_one_local_chain(parent_data):
    parent,kwargs=parent_data
    model,report=migrate_parent(parent)
    assert report['parameters']==report['parent_parameters']-263424+100609+4096+513
    model.train();counts=[]
    hook=model.local_pairformer.register_forward_hook(lambda *_:counts.append(1))
    result=model(**kwargs);hook.remove()
    result.initial_pocket_logits.retain_grad();result.input_route_logits.retain_grad()
    result.pocket_logits.square().mean().backward()
    assert len(counts)==1
    assert result.input_route_logits.grad is not None and result.input_route_logits.grad.norm()>0
    assert result.initial_pocket_logits.grad is not None and result.initial_pocket_logits.grad.norm()>0
    assert model.pocket_route.weight.grad.norm()>0


def test_distance_has_no_direct_route_head_dependency(parent_data):
    parent,kwargs=parent_data
    model,_=migrate_parent(parent);model.set_phase('global');model.train()
    result=model(**kwargs)
    result.static.global_distance_logits.square().mean().backward()
    assert model.pocket_route.weight.grad is None
    assert result.hard_center_surrogate is None or torch.allclose(result.hard_center_surrogate,result.center)
