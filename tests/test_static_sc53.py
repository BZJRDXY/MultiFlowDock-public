import copy

import pytest
import torch

from multiflowdock.models.static_center import StaticCenterHead
from multiflowdock.models.static_sc53 import SC53Trunk, SiteMembership, propose_sites
from multiflowdock.models.static_global_pair_mixer import _SparseAxisUpdate
from scripts.check_static_v6c_workspace8_contract import _small_trunk, _fixture


def parent_fixture():
    parent = _small_trunk().eval()
    parent.center_head = StaticCenterHead(parent.hidden, parent.pair_hidden, parent.global_distance_bins)
    kwargs = _fixture()
    kwargs['workspace8_stage'] = 'B'
    with torch.no_grad():
        parent(**kwargs)
    return parent, kwargs


def test_global_cache_replay_is_legacy_exact_and_global_called_once():
    parent, kwargs = parent_fixture()
    with torch.no_grad():
        direct = parent(**kwargs)
        cache = parent(**kwargs, _sc53_cache={}, _sc53_cache_only=True)
        replay = parent(**kwargs, _sc53_cache=cache)
    for key in ('center_logits_res', 's_res', 's_lig', 'z_lr', 'global_distance_logits',
                'pairformer_distance_logits', 'final_broad_distance_logits'):
        assert torch.equal(getattr(direct, key), getattr(replay, key)), key
    assert cache['encoded']['protein_global'].data_ptr() != replay.s_res.data_ptr()


def test_head_counts_and_exact_parent_parameter_migration():
    assert sum(x.numel() for x in SiteMembership().parameters()) == 117714
    parent, kwargs = parent_fixture()
    model = SC53Trunk.from_parent(parent)
    old = parent.state_dict()
    retired = {k for k in old if k.startswith('center_head.transitions.1.')}
    assert len(retired) == 6
    new = model.state_dict()
    for key in old.keys()-retired:
        assert torch.equal(old[key], new[key]), key
    assert sum(x.numel() for x in model.site_score.parameters()) == 110369
    assert sum(x.numel() for x in parent.parameters())-sum(x.numel() for x in model.parameters()) == 35339
    assert not any(k.startswith('site_') for k in parent.state_dict())


def test_proposals_keep_both_symmetric_regions_and_geometric_cover():
    pos = torch.tensor([[0.,0,0],[1.,0,0],[35.,0,0],[36.,0,0]])
    hypotheses = propose_sites(pos, torch.zeros(4), torch.zeros(4), torch.zeros(2,3), torch.ones(4,dtype=torch.bool))
    assert hypotheses[0].global_multicomponent
    cover = torch.stack([h.center for h in hypotheses if 'apo_cover' in h.sources])
    assert torch.cdist(pos, cover).amin(-1).max() <= 12
    assert len(cover) >= 2


def test_phase_parameter_sets_and_role_subset_context():
    parent, kwargs = parent_fixture()
    model = SC53Trunk.from_parent(parent)
    kwargs['sc53_chain_index'] = torch.zeros(12,dtype=torch.long)
    kwargs['sc53_peptide_edge_index'] = kwargs['prot_res_edge_index']
    model.set_phase('A')
    assert sum(x.numel() for x in model.parameters() if x.requires_grad) == 228083
    result = model(**kwargs)
    assert result.candidates and all((p.role_mask <= p.context_mask).all() for p in result.candidates)
    assert all(torch.equal(p.context_probability,torch.full_like(p.context_probability,.75)) for p in result.candidates)
    shared=result.candidates[0].output.global_distance_logits
    assert all(p.output.global_distance_logits.data_ptr()==shared.data_ptr() for p in result.candidates)
    assert result.selected is None and result.ambiguous
    loss = sum(p.score+p.role_probability.mean() for p in result.candidates)
    loss.backward()
    assert model.site_membership.output.weight.grad is not None
    assert all(p.grad is None for n,p in model.named_parameters() if not n.startswith(('site_score.','site_membership.')))
    model.set_phase('B')
    assert all(p.requires_grad for p in model.center_head.parameters())
    assert not model.sc53_gamma_chain.requires_grad
    model.set_phase('C')
    assert all(p.requires_grad for p in model.parameters())


@pytest.mark.parametrize('axis',[0,1])
def test_axis_message_recompute_output_gradient_adam_equivalent(axis):
    torch.manual_seed(31)
    a = _SparseAxisUpdate(8,5,8,token_chunk_size=2,edge_chunk_size=2).train()
    b = copy.deepcopy(a)
    b.recompute_messages = True
    edge = torch.tensor([[0,1,2,1],[1,2,0,0]])
    feat = torch.randn(4,5)
    x = torch.randn(3,3,8,requires_grad=True)
    y = x.detach().clone().requires_grad_()
    oa, ob = a(x,edge,feat,axis=axis), b(y,edge,feat,axis=axis)
    assert torch.equal(oa,ob)
    oa.square().sum().backward(); ob.square().sum().backward()
    assert torch.equal(x.grad,y.grad)
    for pa,pb in zip(a.parameters(),b.parameters()):
        assert torch.equal(pa.grad,pb.grad)
    aa,ab=torch.optim.Adam(a.parameters()),torch.optim.Adam(b.parameters())
    aa.step();ab.step()
    for pa,pb in zip(a.parameters(),b.parameters()): assert torch.equal(pa,pb)


def test_private_support_does_not_use_global_topk():
    parent, kwargs = parent_fixture()
    mask = torch.zeros(12,dtype=torch.bool);mask[:4]=True
    with torch.no_grad():
        cache = parent(**kwargs, _sc53_cache={}, _sc53_cache_only=True)
        result = parent(**kwargs, _sc53_cache=cache, _sc53_broad_mask=mask, _sc53_return_features=True)
    assert torch.equal(result.broad_res_mask,mask)
    assert result.center_features_res.shape == (12,256)


def test_sc53_refuses_missing_or_bad_topology():
    parent, kwargs = parent_fixture()
    model = SC53Trunk.from_parent(parent)
    with pytest.raises(TypeError): model(**kwargs)
    with pytest.raises(ValueError,match='TOPOLOGY'):
        model(**kwargs,sc53_chain_index=torch.zeros(11,dtype=torch.long),
              sc53_peptide_edge_index=torch.empty(2,0,dtype=torch.long))


def test_pair_transition_chunked_preserves_values_and_gradients():
    from multiflowdock.models.static_local_pairformer import _PairTransition
    torch.manual_seed(9)
    a=_PairTransition(8)
    b=copy.deepcopy(a);b.pair_chunk_size=13
    x=torch.randn(7,11,8,requires_grad=True)
    y=x.detach().clone().requires_grad_()
    oa,ob=a(x),b(y)
    assert torch.allclose(oa,ob,atol=2e-7,rtol=2e-6)
    oa.square().sum().backward();ob.square().sum().backward()
    assert torch.allclose(x.grad,y.grad,atol=2e-7,rtol=2e-6)
    for pa,pb in zip(a.parameters(),b.parameters()):
        assert torch.allclose(pa.grad,pb.grad,atol=3e-5,rtol=2e-6)
