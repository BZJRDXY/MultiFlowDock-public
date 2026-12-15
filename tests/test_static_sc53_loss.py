from types import SimpleNamespace

import torch

from multiflowdock.train.static_sc53_loss import (
    _balanced_probability_bce, pair_balanced_distance, build_site_targets,
)
from multiflowdock.train.static_sc53_runtime import topology_kwargs


def test_unknown_negatives_have_zero_loss_gradient():
    p = torch.tensor([.8,.3,.9],requires_grad=True)
    loss = _balanced_probability_bce(p,torch.tensor([True,False,False]),torch.tensor([True,True,False]))
    loss.backward()
    assert p.grad[0] != 0 and p.grad[1] != 0 and p.grad[2] == 0


def test_duplicate_candidate_pairs_do_not_change_distance_loss_or_gradient():
    endpoint = SimpleNamespace(ligand_pos=torch.tensor([[0.,0,0]]),
        residue_pos=torch.tensor([[3.,0,0],[15.,0,0],[30.,0,0]]),
        ligand_valid=torch.ones(1,dtype=torch.bool),residue_valid=torch.ones(3,dtype=torch.bool))
    logits = torch.randn(3,4,requires_grad=True)
    li,ri = torch.zeros(3,dtype=torch.long),torch.arange(3)
    centers = torch.tensor([2.,8.,20.,48.])
    a,sa = pair_balanced_distance([(logits,li,ri)],endpoint,centers)
    b,sb = pair_balanced_distance([(logits,li,ri),(logits,li,ri)],endpoint,centers)
    assert torch.allclose(a,b,atol=1e-7,rtol=1e-7)
    ga,gb = torch.autograd.grad(a,logits,retain_graph=True)[0],torch.autograd.grad(b,logits)[0]
    assert torch.allclose(ga,gb,atol=1e-7,rtol=1e-7)
    assert sa['unique_pair_n'] == sb['unique_pair_n'] == 3


def test_context_unknown_neighbors_not_fabricated_as_negatives():
    pos=torch.tensor([[0.,0,0],[15.,0,0],[17.,0,0]])
    inputs=dict(prot_atom_res_index=torch.arange(3),prot_atom_feat=torch.ones(3,17),
        prot_atom_pos_apo=pos,prot_res_pos=pos,res_batch=torch.zeros(3,dtype=torch.long),
        lig_batch=torch.zeros(1,dtype=torch.long),prot_atom_batch=torch.zeros(3,dtype=torch.long))
    targets=dict(target_lig_atom_pos_holo_apo=torch.zeros(1,3),target_lig_atom_valid=torch.ones(1,dtype=torch.bool),
        target_prot_atom_pos_holo_aligned=pos,target_prot_atom_valid=torch.tensor([True,False,True]))
    target=build_site_targets(inputs,targets)
    assert target.role.tolist()==[True,False,False]
    assert target.role_known.tolist()==[True,False,True]
    assert not target.context_known[2]
    assert torch.equal(targets['target_prot_atom_valid'],torch.tensor([True,False,True]))


def test_chain_renaming_preserves_relation_not_absolute_embedding():
    inputs=dict(prot_res_pos=torch.zeros(3,3),prot_res_feat=torch.ones(3,25),
        prot_res_chain=['A','A','B'],prot_peptide_res_pair_index=torch.tensor([[0],[1]]))
    kwargs={k:inputs[k] for k in ('prot_res_pos','prot_res_feat')}
    a=topology_kwargs(inputs,kwargs)['sc53_chain_index']
    inputs['prot_res_chain']=['Z','Z','C']
    b=topology_kwargs(inputs,kwargs)['sc53_chain_index']
    assert torch.equal(a[:,None]==a[None,:],b[:,None]==b[None,:])


def test_partial_reference_does_not_disable_all_candidate_score_supervision():
    from multiflowdock.train.static_sc53_loss import site_objectives
    from types import SimpleNamespace
    truth=torch.tensor([True,False,False])
    known=torch.tensor([True,True,False])
    target=SimpleNamespace(role=truth,role_known=known,context=truth,context_known=known,center=torch.zeros(3))
    def prediction(error):
        score=torch.tensor(0.,requires_grad=True)
        return SimpleNamespace(score=score,center=torch.tensor([error,0.,0.],requires_grad=True),valid=True,
            hypothesis=SimpleNamespace(initial_support=torch.ones(3,dtype=torch.bool),global_multicomponent=False),
            role_mask=truth,context_mask=truth,role_probability=torch.full((3,),.6,requires_grad=True),
            context_probability=torch.full((3,),.8,requires_grad=True))
    predictions=[prediction(0.),prediction(12.)]
    result=SimpleNamespace(candidates=predictions,abstain=False,ambiguous=True)
    terms,stats=site_objectives(result,target)
    assert stats['quality_n']==2 and stats['score_pair_n']==1
    assert stats['role_known_n']==2 and stats['context_known_n']==2
    terms['site_score'].backward()
    assert predictions[0].score.grad<0 and predictions[1].score.grad>0
