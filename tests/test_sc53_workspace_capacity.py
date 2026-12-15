import pytest
import torch

from multiflowdock.models.static_apo_ligand_prior_trunk import StaticApoLigandPriorTrunk


def select(logits,cap,expand):
    model=object.__new__(StaticApoLigandPriorTrunk)
    torch.nn.Module.__init__(model)
    model.max_refined_edges=cap
    return model._select_workspace8_edges(logits,torch.ones_like(logits,dtype=torch.bool),
        torch.arange(logits.shape[0]),torch.arange(logits.shape[1]),threshold_logit=0.,
        selector_protocol='recall_safety_v1',tau_low_logit=-.5,
        return_diagnostics=True,return_provenance=True,expand_to_cover=expand)


def test_growth_preserves_all_safety_anchors_not_all_pairs():
    logits=torch.full((3,9),-5.)
    with pytest.raises(RuntimeError,match='ANCHOR_CAP_INFEASIBLE'):select(logits,4,False)
    li,ri,mask,provenance,stats=select(logits,4,True)
    assert li.unique().numel()==3 and ri.unique().numel()==9
    assert len(li)==stats['configured_cap']==11 and len(li)<logits.numel()
    assert stats['base_cap']==4 and stats['anchor_cap_expanded']==1
    assert (provenance['residue_anchor']|provenance['ligand_anchor']).all()


def test_when_old_cap_is_sufficient_selection_remains_exact():
    torch.manual_seed(17)
    logits=torch.randn(3,9)
    a,b=select(logits,24,False),select(logits,24,True)
    assert all(torch.equal(a[i],b[i]) for i in range(3))
    assert all(torch.equal(a[3][k],b[3][k]) for k in a[3])
    assert a[4]==b[4]


def test_cap_equals_actual_anchor_union_for_varied_scores():
    torch.manual_seed(31)
    for A in (1,3,7):
        for R in (2,8,17):
            li,ri,_,provenance,stats=select(torch.randn(A,R),1,True)
            assert li.unique().numel()==A and ri.unique().numel()==R
            assert stats['configured_cap']==stats['unique_anchor_n']<=A+R-1
