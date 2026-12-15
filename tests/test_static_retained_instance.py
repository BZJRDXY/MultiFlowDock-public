import torch
from test_static_dp53 import parent_data
from multiflowdock.models.static_retained_instance import migrate_parent


def test_all_original_tensors_and_budget_retained(parent_data):
    parent,x=parent_data;model,report=migrate_parent(parent)
    assert report['retired_keys']==[] and report['added_parameters']==276450
    assert report['parameters']==report['parent_parameters']+276450
    assert len(model.center_head.transitions)==2
    assert len(model.local_pairformer.blocks)==len(parent.local_pairformer.blocks)
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in parent.state_dict().items())


def test_zero_residual_preserves_old_core_outputs(parent_data):
    parent,x=parent_data;model,_=migrate_parent(parent);parent.eval();model.eval()
    with torch.no_grad():original=parent(**x);new=model(**x,instance_seed_index=0)
    assert torch.equal(new.original_broad_res_mask,new.workspace_res_mask)
    for key in ('global_distance_logits','pairformer_distance_logits','selected_global_distance_logits',
                'broad_res_mask','workspace8_pair_logits','center_logits_res'):
        assert torch.equal(getattr(original,key),getattr(new.static,key)),key


def test_single_pair_condition_gradients_and_broad_bound(parent_data):
    parent,x=parent_data;model,_=migrate_parent(parent);model.train()
    calls=[];h=model.local_pairformer.register_forward_hook(lambda *_:calls.append(1))
    out=model(**x,instance_seed_index=0);h.remove()
    loss=out.pocket_logits.square().mean()+out.static.pairformer_distance_logits.square().mean()
    loss.backward();g=model.instance_adapter[-1].weight.grad
    assert g[:256].norm()>0 and g[256:].norm()>0
    assert len(calls)==1 and torch.all(out.workspace_res_mask[out.original_broad_res_mask])
    assert out.workspace_res_mask.sum()<=2*out.original_broad_res_mask.sum()
    assert all(p.grad is None for p in model.center_head.readout.parameters())


def test_global_is_seed_independent_and_global_gradients_active(parent_data):
    parent,x=parent_data;model,_=migrate_parent(parent);model.set_phase('global');model.train()
    out=model(**x,instance_seed_index=0)
    out.initial_pocket_logits.square().mean().backward()
    assert model.global_pocket[-1].weight.grad.norm()>0
    assert not model.instance_adapter[-1].weight.requires_grad
    model.set_phase('joint');model.eval()
    with torch.no_grad():a=model(**x,instance_seed_index=0);b=model(**x,instance_seed_index=1)
    assert torch.equal(a.static.global_distance_logits,b.static.global_distance_logits)
    assert torch.equal(a.initial_pocket_logits,b.initial_pocket_logits)


def test_independent_rigid_translation_and_P_mean(parent_data):
    parent,x=parent_data;model,_=migrate_parent(parent);model.eval()
    delta=torch.tensor([3.,-8.,5.]);y=dict(x,prot_res_pos=x['prot_res_pos']+delta,
        lig_atom_pos_seed=x['lig_atom_pos_seed']+torch.tensor([-6.,2.,1.]))
    with torch.no_grad():a=model(**x,instance_seed_index=0);b=model(**y,instance_seed_index=0)
    assert torch.allclose(a.pocket_logits,b.pocket_logits,atol=2e-4,rtol=2e-4)
    if a.valid:
        assert torch.equal(a.center,x['prot_res_pos'][a.pocket_res_mask].mean(0))
        assert torch.allclose(b.center,a.center+delta,atol=2e-4)
