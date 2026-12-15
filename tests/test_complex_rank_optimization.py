"""Ranking saturation, feasible margins and checkpoint migration regressions."""
import copy

import torch
from test_terminal_complex_quality import model, fixture
from multiflowdock.models.terminal_complex_quality import ranking_loss
from multiflowdock.data_v2.complex_quality import complex_scorer_kwargs


def test_legacy_readout_and_state_dict_remain_exact():
    m=model(); torch.nn.init.normal_(m.rank_head.net[-1].weight,std=.1)
    x=torch.randn(4,56); base=torch.randn(4)
    expected=base+.5*m.rank_head(x).flatten().tanh()
    assert torch.equal(m.rank_readout(x,base)['joint_score'],expected)
    other=model();other.load_state_dict(m.state_dict(),strict=True)
    assert torch.equal(other.rank_readout(x,base)['joint_score'],expected)


def test_normalization_removes_latent_scale_without_changing_parameters():
    m=model();before=list(m.state_dict());m.cfg.rank_protocol='normalized_softsign_margin_v2'
    torch.nn.init.normal_(m.rank_head.net[-1].weight,std=.05)
    x=torch.randn(4,56);larger=x.clone();larger[:,:48]*=1000
    a=m.rank_readout(x,torch.zeros(4));b=m.rank_readout(larger,torch.zeros(4))
    assert torch.allclose(a['joint_score'],b['joint_score'],atol=1e-5)
    assert a['rank_correction'].abs().max()<.5
    assert a['rank_feature_rms']<1.1 and b['rank_feature_rms']<1.1
    assert before==list(m.state_dict())


def test_migration_preserves_geometry_heads_and_pose():
    x,y,l,p,s,roi=fixture();v=torch.ones(len(p),dtype=torch.bool)
    old=model();new=copy.deepcopy(old);new.cfg.rank_protocol='normalized_softsign_margin_v2'
    kwargs=complex_scorer_kwargs(x,l,p,v,roi,'cpu')
    a=old(s,**kwargs);b=new(s,**kwargs)
    assert torch.equal(a['backbone_logits'],b['backbone_logits'])
    assert torch.equal(a['chi_error_fraction'],b['chi_error_fraction'])
    assert torch.equal(a['pose_score'],b['pose_score'])
    assert torch.equal(b['joint_score'],b['rank_base_logit'])


def outputs(raw,base):
    correction=.5*torch.nn.functional.softsign(raw)
    return [dict(joint_score=(base+correction)[i:i+1],rank_raw=raw[i:i+1],
                 rank_base_logit=base[i:i+1]) for i in range(len(raw))]


def test_margin_stops_pushing_correct_pairs_and_counts_unreachable_pairs():
    raw=torch.tensor([0.,0.,0.],requires_grad=True)
    base=torch.tensor([2.,0.,-2.])
    loss,parts=ranking_loss(outputs(raw,base),[(0,1),(2,0)],
        protocol='normalized_softsign_margin_v2',raw_penalty=0,return_parts=True)
    assert loss==0 and parts['rank_reachable_pairs']==1
    assert parts['rank_active_pairs']==0 and parts['rank_unreachable_pairs']==1
    loss.backward();assert torch.equal(raw.grad,torch.zeros_like(raw))


def test_active_margin_and_regularizer_have_finite_correct_gradients():
    raw=torch.tensor([0.,0.],requires_grad=True)
    loss,parts=ranking_loss(outputs(raw,torch.zeros(2)),[(0,1)],
        protocol='normalized_softsign_margin_v2',return_parts=True)
    loss.backward()
    assert parts['rank_active_pairs']==1 and raw.grad[0]<0 and raw.grad[1]>0
    large=torch.tensor([100.,100.],requires_grad=True)
    regularized=ranking_loss(outputs(large,torch.zeros(2)),[],protocol='normalized_softsign_margin_v2')
    regularized.backward()
    assert torch.isfinite(large.grad).all() and (large.grad>0).all()


def test_optimizer_updates_head_without_backpropagating_to_features():
    m=model();m.cfg.rank_protocol='normalized_softsign_margin_v2'
    feature=torch.randn(2,56,requires_grad=True)
    before=m.rank_head.net[-1].weight.detach().clone()
    optimizer=torch.optim.AdamW(m.rank_head.parameters(),lr=1e-3)
    out=m.rank_readout(feature,torch.zeros(2))
    pieces=[{k:v[i:i+1] for k,v in out.items() if k!='rank_feature_rms'} for i in range(2)]
    ranking_loss(pieces,[(0,1)],protocol=m.cfg.rank_protocol).backward();optimizer.step()
    assert feature.grad is None and not torch.equal(before,m.rank_head.net[-1].weight)
