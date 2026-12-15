from types import SimpleNamespace
import torch
from multiflowdock.train.static_dp53 import DP53LossWeights,PocketTargets
from multiflowdock.models.static_dp53_pocket_v2 import hard_mean_surrogate
import multiflowdock.train.static_retained_instance as loss


def test_only_center_term_and_gradient_removed(monkeypatch):
    pos=torch.tensor([[0.,0,0],[3.,0,0],[8.,0,0],[20.,0,0]])
    truth=torch.tensor([True,True,False,False]);known=torch.ones(4,dtype=torch.bool)
    target=PocketTargets(truth,known,pos[truth].mean(0))
    monkeypatch.setattr(loss,'build_pocket_targets',lambda *_:target)
    monkeypatch.setattr(loss,'bind_static_heavy_targets',lambda *a,**k:None)
    monkeypatch.setattr(loss,'build_static_endpoint_labels',lambda *a,**k:SimpleNamespace(valid=True))
    monkeypatch.setattr(loss,'pair_balanced_distance',lambda *a,**k:(torch.tensor(1.),{}))
    monkeypatch.setattr(loss,'static_auxiliary_objectives',lambda *a,**k:({'distance':torch.tensor(.5)},{}))
    z=torch.tensor([1.,-1.,1.,-1.],requires_grad=True);mask=z.detach()>=0
    static=SimpleNamespace(global_distance_logits=torch.zeros(4,2),global_edge_lig_index=torch.zeros(4,dtype=torch.long),
        global_edge_res_index=torch.arange(4),global_distance_bin_centers=torch.arange(2.))
    result=SimpleNamespace(static=static,initial_pocket_logits=z,pocket_logits=z,pocket_res_mask=mask,
        instance_permutation=None,seed_index=0,seed_tie_indices=torch.tensor([0]),global_only=False,
        hard_center_surrogate=hard_mean_surrogate(z,pos),center=pos[mask].mean(0),valid=True,
        workspace_res_mask=known,original_broad_res_mask=known)
    args=(result,{'prot_res_pos':pos},{},DP53LossWeights(1,1,1,1))
    on,terms,stats,_=loss.loss_for(*args)
    off,other,stats_off,_=loss.loss_for(*args,without_center=True)
    assert 'center' in terms and 'center' not in other
    assert all(torch.equal(v,other[k]) for k,v in terms.items() if k!='center')
    assert torch.allclose(on-off,terms['center'])
    gon=torch.autograd.grad(on,z,retain_graph=True)[0]
    goff=torch.autograd.grad(off,z,retain_graph=True)[0]
    gc=torch.autograd.grad(terms['center'],z)[0]
    assert torch.allclose(gon-goff,gc,atol=1e-6)
    assert stats['center_error_A']==stats_off['center_error_A']
    assert not stats_off['center_auxiliary_enabled']
