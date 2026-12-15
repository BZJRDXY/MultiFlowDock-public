import copy
import pytest
import torch
from test_static_dp53 import parent_data
from multiflowdock.models.static_retained_instance import migrate_parent
from multiflowdock.models.static_retained_batch import forward_batch,pack_inputs


def second_input(x):
    y={k:v.clone() if torch.is_tensor(v) else v for k,v in x.items()}
    y['prot_res_feat']=y['prot_res_feat']+.1
    y['prot_res_pos']=y['prot_res_pos']+torch.tensor([11.,-3.,2.])
    return y


def objective(out):
    return out.initial_pocket_logits.square().mean()+out.pocket_logits.square().mean()


@pytest.mark.parametrize('phase',['global','joint'])
def test_packed_outputs_equal_individual_and_encoders_run_once(parent_data,phase):
    parent,x=parent_data;model,_=migrate_parent(parent);model.set_phase(phase);model.eval()
    y=second_input(x);calls=[]
    with torch.no_grad():
        expected=[model(**s,instance_seed_index=0) for s in (x,y)]
        hook=model.protein_blocks[0].register_forward_hook(lambda *_:calls.append(1))
        actual=forward_batch(model,[x,y],seed_indices=[0,0]);hook.remove()
    assert len(calls)==model.intra_recycle_steps
    for a,b in zip(actual,expected):
        assert torch.allclose(a.initial_pocket_logits,b.initial_pocket_logits,atol=3e-5,rtol=3e-5)
        assert torch.allclose(a.pocket_logits,b.pocket_logits,atol=3e-5,rtol=3e-5)
        assert torch.equal(a.workspace_res_mask,b.workspace_res_mask)
        assert torch.allclose(a.static.global_distance_logits,b.static.global_distance_logits,atol=3e-5,rtol=3e-5)
        if phase=='joint':
            assert torch.equal(a.static.edge_lig_index,b.static.edge_lig_index)
            assert torch.equal(a.static.edge_res_index,b.static.edge_res_index)
            assert torch.allclose(a.static.selected_global_distance_logits,b.static.selected_global_distance_logits,atol=3e-5,rtol=3e-5)


def test_one_sample_unchanged_api_exact(parent_data):
    parent,x=parent_data;model,_=migrate_parent(parent);model.eval()
    with torch.no_grad():
        a=model(**x,instance_seed_index=0);b=forward_batch(model,[x],seed_indices=[0])[0]
    assert torch.equal(a.pocket_logits,b.pocket_logits)
    assert torch.equal(a.static.global_distance_logits,b.static.global_distance_logits)


def test_batch_gradients_equal_mean_of_independent_losses(parent_data):
    parent,x=parent_data;model,_=migrate_parent(parent);model.eval();y=second_input(x)
    for m in model.modules():
        if isinstance(m,torch.nn.Dropout):m.p=0.
    for s in (x,y):(objective(model(**s,instance_seed_index=0))/2).backward()
    expected={n:p.grad.clone() for n,p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    actual=forward_batch(model,[x,y],seed_indices=[0,0])
    sum(objective(o) for o in actual).div(2).backward()
    total_error=total_reference=0.
    for n,p in model.named_parameters():
        if n not in expected:
            assert p.grad is None
        else:
            assert p.grad is not None
            total_error+=float((p.grad-expected[n]).double().square().sum())
            total_reference+=float(expected[n].double().square().sum())
    assert (total_error/max(total_reference,1e-30))**.5 < 2e-4


def test_no_other_sample_information_changes_first_result(parent_data):
    parent,x=parent_data;model,_=migrate_parent(parent);model.eval();y=second_input(x)
    with torch.no_grad():
        a=forward_batch(model,[x,y],seed_indices=[0,0])[0]
        y=dict(y,prot_res_feat=y['prot_res_feat']+3.,lig_atom_feat=y['lig_atom_feat']*1.5)
        b=forward_batch(model,[x,y],seed_indices=[0,0])[0]
    assert torch.equal(a.pocket_logits,b.pocket_logits)
    assert torch.equal(a.static.global_distance_logits,b.static.global_distance_logits)


def test_edges_are_offset_and_reference_inputs_rejected(parent_data):
    _,x=parent_data;p,ao,ro=pack_inputs([x,second_input(x)])
    assert p['n_atom'].numel()==2
    e=p['lig_bond_edge_index'];assert torch.equal(p['atom_batch'][e[0]],p['atom_batch'][e[1]])
    e=p['prot_res_edge_index'];assert torch.equal(p['res_batch'][e[0]],p['res_batch'][e[1]])
    with pytest.raises(ValueError,match='REFERENCE'):
        pack_inputs([dict(x,target_pocket=torch.ones(1))])


def test_hydrophobe_fallback_is_per_ligand(parent_data):
    parent,x=parent_data;model,_=migrate_parent(parent);model.eval()
    x=dict(x,sidecar_lig_is_hydrophobe=torch.zeros(len(x['atom_batch'])))
    y=second_input(x);y['sidecar_lig_is_hydrophobe']=torch.ones(len(y['atom_batch']))
    with torch.no_grad():
        expected=model(**x,instance_seed_index=0)
        actual=forward_batch(model,[x,y],seed_indices=[0,0])[0]
    assert torch.allclose(expected.pocket_logits,actual.pocket_logits,atol=3e-5,rtol=3e-5)
