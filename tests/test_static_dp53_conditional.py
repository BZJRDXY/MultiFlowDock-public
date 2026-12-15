import copy
from types import SimpleNamespace

import pytest
import torch

from multiflowdock.models.static_dp53_conditional import migrate_parent
from multiflowdock.train.static_dp53 import PocketTargets, center_distance_loss
from multiflowdock.train.static_dp53_conditional import reference_targets, choose_reference, reference_output
from test_static_dp53 import parent_data


def references():
    positions = torch.tensor([[0.,0,0],[1.,0,0],[20.,0,0],[21.,0,0]])
    p = torch.tensor([True,True,False,False])
    t = PocketTargets(p,torch.ones(4,dtype=torch.bool),positions[p].mean(0))
    permutation = torch.tensor([2,3,0,1])
    return positions,permutation,reference_targets(t,permutation,positions)


def test_one_reference_per_seed_and_unknown_tie():
    pos,pi,refs = references()
    assert choose_reference(refs,pos,0)==0
    assert choose_reference(refs,pos,int(pi[0]))==1
    assert torch.equal(refs[1].pocket,refs[0].pocket[pi])
    assert torch.equal(refs[1].center,torch.tensor([20.5,0,0]))
    refs[0].pocket[0]=False  # Seed outside both sets, exactly between their centers.
    assert choose_reference(refs,torch.tensor([[10.5,0,0.]]),0) is None


def test_invalid_reference_cannot_silently_train():
    pos,pi,refs = references()
    with pytest.raises(ValueError,match='INVOLUTION'):
        reference_targets(refs[0],torch.tensor([1,2,3,0]),pos)
    with pytest.raises(ValueError,match='DISJOINT'):
        reference_targets(refs[0],torch.arange(4),pos)


def test_loss_index_view_is_coherent_and_not_mutating():
    _,pi,_=references()
    o=SimpleNamespace(global_edge_res_index=torch.arange(4),pairformer_edge_res_index=torch.tensor([0,2]),
        edge_res_index=torch.tensor([1,3]),broad_res_mask=torch.tensor([True,True,False,True]),
        workspace8_residue_logits=torch.arange(4.),workspace8_pair_logits=torch.tensor([4.,8.]),
        global_distance_logits=torch.arange(12.).reshape(4,3))
    original=copy.deepcopy(o)
    v=reference_output(o,pi)
    assert torch.equal(v.pairformer_edge_res_index,torch.tensor([2,0]))
    assert torch.equal(v.broad_res_mask,o.broad_res_mask[pi])
    assert v.workspace8_pair_logits is o.workspace8_pair_logits
    assert v.global_distance_logits is o.global_distance_logits
    assert all(torch.equal(x,getattr(o,k)) for k,x in original.__dict__.items())


def test_local_condition_has_gradient_and_hard_center_is_p_mean(parent_data):
    parent,kwargs=parent_data
    model,report=migrate_parent(parent)
    assert report['instance_parameters']==4096
    assert report['parameters']==report['parent_parameters']-263424+100609+4096
    model.eval()
    counts=[]
    hook=model.local_pairformer.register_forward_hook(lambda *_:counts.append(1))
    out=model(**kwargs,instance_seed_index=0)
    hook.remove()
    assert len(counts)==1
    assert out.instance_permutation is None
    if out.valid: assert torch.equal(out.center,out.pocket_mean)
    out.pocket_logits.retain_grad()
    loss=center_distance_loss(out.soft_center,kwargs['prot_res_pos'][0].float()+10)
    loss.backward()
    assert out.pocket_logits.grad.norm()>0
    assert model.instance_projection.weight.grad.norm()>0
    assert all(not p.requires_grad for p in model.center_head.readout.parameters())


def test_seed_does_not_change_global_or_consume_rng_when_overridden(parent_data):
    parent,kwargs=parent_data
    model,_=migrate_parent(parent)
    model.eval()
    with torch.no_grad():
        state=torch.random.get_rng_state()
        a=model(**kwargs,instance_seed_index=0)
        b=model(**kwargs,instance_seed_index=1)
    assert torch.equal(state,torch.random.get_rng_state())
    assert torch.equal(a.static.global_distance_logits,b.static.global_distance_logits)
    assert a.seed_index==0 and b.seed_index==1
    model.set_phase('global')
    assert not model.instance_projection.weight.requires_grad


def test_soft_center_is_defined_with_empty_hard_pocket(parent_data):
    parent,kwargs=parent_data
    model,_=migrate_parent(parent)
    with torch.no_grad():
        model.pocket_membership.net[-1].bias.fill_(-100)
        model.pocket_membership.net[-1].weight.zero_()
        out=model.eval()(**kwargs,instance_seed_index=0)
    assert not out.valid
    assert torch.isfinite(out.soft_center).all()
    assert torch.allclose(out.soft_center,kwargs['prot_res_pos'].mean(0),atol=1e-5)


def test_all_local_losses_share_one_reference_and_global_uses_both(monkeypatch):
    import multiflowdock.train.static_dp53_conditional as objective
    import multiflowdock.train.static_pt_v2_loss_adapter as adapter
    import multiflowdock.data.static_trunk_labels as labels
    from multiflowdock.train.static_dp53 import DP53LossWeights
    pos,pi,refs=references()
    monkeypatch.setattr(objective,'build_pocket_targets',lambda *_:refs[0])
    monkeypatch.setattr(adapter,'bind_static_heavy_targets',lambda *a,**k:object())
    monkeypatch.setattr(labels,'build_static_endpoint_labels',lambda *a,**k:SimpleNamespace(valid=True))
    distance_calls=[];local_calls=[]
    def distance(parts,*_):
        ri=parts[0][2];distance_calls.append(ri.clone())
        return ri[0].float(),dict(test_indices=ri.tolist())
    def auxiliary(outputs,*a,global_objective,retrieval_objective,**kw):
        o=outputs[0];local_calls.append(o.pairformer_edge_res_index.tolist())
        assert float(global_objective[0])==1. # Equal scalar losses 0 and 2, not averaged coordinates.
        return dict(distance=global_objective[0]+o.pairformer_edge_res_index[0]),{}
    monkeypatch.setattr(objective,'pair_balanced_distance',distance)
    monkeypatch.setattr(objective,'static_auxiliary_objectives',auxiliary)
    base=SimpleNamespace(global_distance_logits=torch.zeros(4,2),global_edge_lig_index=torch.zeros(4,dtype=torch.long),
        global_edge_res_index=torch.arange(4),pairformer_edge_res_index=torch.tensor([0,1]),
        global_distance_bin_centers=torch.tensor([0.,20.]),global_route_logits_res=torch.zeros(4))
    for seed,ref in ((0,0),(2,1)):
        p=refs[ref].pocket
        result=SimpleNamespace(static=base,instance_permutation=pi,seed_index=seed,
            initial_pocket_logits=p.float()*10-5,pocket_logits=p.float()*10-5,pocket_res_mask=p,
            center=refs[ref].center,soft_center=refs[ref].center,pocket_mean=refs[ref].center,
            valid=True,seed_tie_indices=torch.tensor([seed]),workspace_res_mask=torch.ones(4,dtype=torch.bool),global_only=False)
        _,terms,stats,_=objective.loss_for(result,{'prot_res_pos':pos},{},DP53LossWeights(1,1,1,1),legacy=object(),cfg=object())
        assert stats['reference_index']==ref and stats['center_error_A']==0
        assert stats['true_positive']==2 and stats['false_positive']==0 and float(terms['center'])==0
        assert stats['strict_original_center_error_A']==(0 if ref==0 else 20)
    assert local_calls==[[0,1],[2,3]]
    assert len(distance_calls)==4
