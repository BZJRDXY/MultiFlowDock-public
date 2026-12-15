import copy
from types import SimpleNamespace

import pytest
import torch

from multiflowdock.train.static_dp53 import PocketTargets,DP53LossWeights
from multiflowdock.train.static_instance_references import (
    build_references,select_reference,output_for_reference,
)
from multiflowdock.train.static_instance_policy import PROTOCOL,validate_input_policy,original_entry
from tools.prepare_instance_reference_policy import build_policy


def fixture_c3():
    pos=torch.tensor([[10.,0,0],[10.,0,1],[-5.,8.660254,0],[-5.,8.660254,1],[-5.,-8.660254,0],[-5.,-8.660254,1]])
    p=[2,3,4,5,0,1]
    entries=[original_entry(6),dict(id='second',source_to_instance=p),
             dict(id='third',source_to_instance=[4,5,0,1,2,3])]
    mask=torch.tensor([True,True,False,False,False,False]);known=torch.ones(6,dtype=torch.bool)
    target=PocketTargets(mask,known,pos[mask].mean(0))
    return pos,entries,target


def inputs_for_policy(pos):
    n=len(pos);edge=torch.tensor([[0,2,4],[1,3,5]])
    x=dict(prot_res_pos=pos,prot_atom_pos_apo=pos.clone(),prot_res_feat=torch.zeros(n,3),esm_res_emb=torch.ones(n,2),
        prot_res_resname=['ALA']*n,prot_atom_res_index=torch.arange(n),prot_atom_name=['CA']*n,
        prot_atom_element=['C']*n,prot_atom_feat=torch.zeros(n,12),prot_res_chain=['A','A','B','B','C','C'],
        prot_res_resseq=torch.tensor([1,2,1,2,1,2]),prot_res_icode=['']*n,
        prot_res_edge_index=edge,prot_peptide_res_pair_index=edge,prot_atom_bond_index=edge,
        prot_atom_bond_order=torch.ones(3),prot_atom_bond_is_aromatic=torch.zeros(3,dtype=torch.bool))
    for k in ('prot_res_is_modified','prot_res_has_ca','prot_res_bb_complete','prot_res_frame_input_valid','prot_res_frame_action_valid'):
        x[k]=torch.ones(n,dtype=torch.bool)
    return x


def policy(entries,status='strict_input'):
    entries=[dict(e,site_id=e['id']) for e in entries]
    return dict(protocol=PROTOCOL,sample_uid='sample',build_uid='build',status=status,
                evidence=['explicit synthetic INPUT and source fixture'],references=entries)


def test_three_instances_non_involution_targets_and_seed_selection():
    pos,entries,target=fixture_c3();refs=build_references(target,pos,entries)
    assert len(refs)==3
    assert [r.target.pocket.nonzero().flatten().tolist() for r in refs]==[[0,1],[2,3],[4,5]]
    assert [select_reference(refs,pos,i) for i in (0,2,4)]==[0,1,2]


def test_four_instances_D2_and_single_chain_original_default():
    pos=torch.tensor([[-10.,-10,0],[-10.,-10,1],[10.,-10,0],[10.,-10,1],
                      [10.,10,0],[10.,10,1],[-10.,10,0],[-10.,10,1]])
    target=PocketTargets(torch.tensor([1,1,0,0,0,0,0,0],dtype=torch.bool),torch.ones(8,dtype=torch.bool),pos[:2].mean(0))
    entries=[original_entry(8),dict(id='B',source_to_instance=[2,3,0,1,6,7,4,5]),
        dict(id='C',source_to_instance=[4,5,6,7,0,1,2,3]),dict(id='D',source_to_instance=[6,7,4,5,2,3,0,1])]
    refs=build_references(target,pos,entries)
    assert len(refs)==4
    assert [select_reference(refs,pos,i) for i in (0,2,4,6)]==[0,1,2,3]
    assert len(build_references(target,pos,[original_entry(8)]))==1


def test_non_involution_pair_inverse_and_dense_forward_mapping():
    pos,entries,target=fixture_c3();ref=build_references(target,pos,entries)[1]
    original=SimpleNamespace(global_edge_res_index=torch.arange(6),pairformer_edge_res_index=torch.tensor([0,2,4]),
        edge_res_index=torch.tensor([1,3,5]),final_broad_edge_res_index=torch.arange(6),
        broad_res_mask=torch.tensor([True,False,True,True,False,False]),
        workspace8_residue_logits=torch.arange(6.),workspace8_pair_logits=torch.arange(3.),
        global_distance_logits=torch.zeros(6,2))
    before=copy.deepcopy(original);view=output_for_reference(original,ref)
    p=ref.source_to_instance;inv=p.argsort()
    assert torch.equal(view.global_edge_res_index,inv)
    assert torch.equal(view.workspace8_residue_logits,original.workspace8_residue_logits[p])
    assert torch.equal(view.broad_res_mask,original.broad_res_mask[p])
    assert view.workspace8_pair_logits is original.workspace8_pair_logits
    assert all(torch.equal(v,getattr(original,k)) for k,v in before.__dict__.items())


def test_overlap_shared_residue_tie_is_not_arbitrary_label():
    pos=torch.tensor([[-10.,0,0],[-10.,0,1],[10.,0,0],[10.,0,1],[0.,0,.5]])
    mask=torch.tensor([True,True,False,False,True])
    target=PocketTargets(mask,torch.ones(5,dtype=torch.bool),pos[mask].mean(0))
    refs=build_references(target,pos,[original_entry(5),dict(id='other',source_to_instance=[2,3,0,1,4])])
    assert int((refs[0].target.pocket&refs[1].target.pocket).sum())==1
    assert select_reference(refs,pos,0)==0 and select_reference(refs,pos,2)==1
    assert select_reference(refs,pos,4) is None


def test_shared_seed_unique_nearest_reference():
    pos=torch.tensor([[-10.,0,0],[10.,0,0],[0.,0,0]])
    a=PocketTargets(torch.tensor([1,0,1],dtype=torch.bool),torch.ones(3,dtype=torch.bool),torch.tensor([-5.,0,0]))
    b=PocketTargets(torch.tensor([0,1,1],dtype=torch.bool),torch.ones(3,dtype=torch.bool),torch.tensor([3.,0,0]))
    refs=[SimpleNamespace(target=a),SimpleNamespace(target=b)]
    assert select_reference(refs,pos,2)==1


def test_invariant_complete_cross_chain_pocket_not_split():
    pos,entries,target=fixture_c3();target.pocket[:]=True;target.center=pos.mean(0)
    refs=build_references(target,pos,entries)
    assert len(refs)==3 and refs[0].target is target
    from multiflowdock.train.static_instance_references import reference_plan
    for item in entries:item['site_id']='same_site'
    target.known[1]=False
    plan,views,selected=reference_plan(target,pos,0,SimpleNamespace(),entries)
    assert selected==0 and len(views)==3 and len({r.site_id for r in plan})==1
    assert not torch.equal(plan[0].target.known,plan[1].target.known)


def test_missing_observations_permute_not_negative_fill():
    pos,entries,target=fixture_c3();target.known[3]=False
    refs=build_references(target,pos,entries)
    assert not refs[1].target.known[5] and int(refs[1].target.known.sum())==5


def test_invalid_maps_and_duplicate_ids_fail():
    pos,entries,target=fixture_c3()
    with pytest.raises(ValueError,match='BIJECTIVE'):
        build_references(target,pos,[original_entry(6),dict(id='bad',source_to_instance=[0]*6)])
    with pytest.raises(ValueError,match='DUPLICATE_OR_EMPTY_ID'):
        build_references(target,pos,[original_entry(6),dict(id='original',source_to_instance=entries[1]['source_to_instance'])])


def test_strict_three_chain_validation_does_not_require_C2():
    pos,entries,_=fixture_c3();x=inputs_for_policy(pos)
    checked=validate_input_policy(policy(entries),x,dict(UID='sample',build_uid='build'))
    assert len(checked['entries'])==3 and all(d['residue_graph_exact'] for d in checked['diagnostics'])


@pytest.mark.parametrize('change,error',[
    ('build','UID_OR_BUILD'),('features','FEATURE_MISMATCH'),('topology','TOPOLOGY'),
    ('strict_limit','NOT_OVERRIDABLE'),('near_unreviewed','REVIEWED_SOURCE'),('geometry','GEOMETRY'),
])
def test_policy_rejects_unreviewed_or_changed_input(change,error):
    pos,entries,_=fixture_c3();x=inputs_for_policy(pos);p=policy(entries)
    if change=='build':p['build_uid']='other'
    elif change=='features':x['esm_res_emb'][0,0]+=1
    elif change=='topology':x['prot_atom_bond_order'][0]=2
    elif change=='strict_limit':p['geometry_limits_A']={'atom_max':1}
    elif change=='near_unreviewed':p['status']='source_supported'
    elif change=='geometry':x['prot_atom_pos_apo'][0,0]+=1
    with pytest.raises(ValueError,match=error):validate_input_policy(p,x,dict(UID='sample',build_uid='build'))


@pytest.mark.parametrize('status',['original_only','unresolved','not_equivalent'])
def test_ordinary_and_unresolved_only_original_no_auto_exchange(status):
    pos,_,_=fixture_c3();p=policy([],status);p['reason']='No approved distinct-instance correspondence'
    checked=validate_input_policy(p,{'prot_res_pos':pos},dict(UID='sample',build_uid='build'))
    assert checked['entries']==[original_entry(6)]


def test_source_supported_requires_explicit_limits_and_evidence():
    pos,entries,_=fixture_c3();x=inputs_for_policy(pos);x['prot_atom_pos_apo'][0,0]+=.01
    p=policy(entries,'source_supported');p.update(reviewed_by='fixture reviewer',source_instance_evidence=['measured fixture'],
        geometry_limits_A=dict(residue_max=.002,atom_max=.02))
    with pytest.raises(ValueError,match='SOURCE_INSTANCE_RECORD_REQUIRED'):validate_input_policy(p,x,dict(UID='sample',build_uid='build'))
    for e in p['references']:
        e['measured_source']=dict(assembly_id='fixture/1',ligand_identity='L',ligand_instance=e['id'],site_id=e['site_id'])
    checked=validate_input_policy(p,x,dict(UID='sample',build_uid='build'))
    assert checked['status']=='source_supported'


def test_chain_builder_covers_partial_repeat_group_and_fixed_other_chain():
    pos=torch.tensor([[-10.,0,0],[-10.,0,1],[10.,0,0],[10.,0,1],[0.,0,2],[0.,0,3]])
    x=inputs_for_policy(pos);x['prot_res_feat'][4:]=3
    row=dict(UID='sample',build_uid='build')
    review=dict(status='strict_input',sample_uid='sample',build_uid='build',site_ids=['original','other'],evidence=['fixture'],chain_maps=[{'A':'B','B':'A','C':'C'}])
    with pytest.raises(ValueError,match='STALE'):build_policy(row,x,dict(review,build_uid='old'))
    p,check=build_policy(row,x,review)
    assert p['references'][1]['source_to_instance']==[2,3,0,1,4,5]
    assert check['input_target_reads']==0
    review['chain_maps']=[{'A':'B','B':'A'}]
    with pytest.raises(ValueError,match='WHOLE_RECEPTOR'):build_policy(row,x,review)


def mock_loss(monkeypatch):
    import multiflowdock.train.static_retained_instance as base
    pos,entries,original=fixture_c3()
    monkeypatch.setattr(base,'build_pocket_targets',lambda *_:original)
    monkeypatch.setattr(base,'bind_static_heavy_targets',lambda *a,**k:None)
    monkeypatch.setattr(base,'build_static_endpoint_labels',lambda *a,**k:SimpleNamespace(valid=True))
    seen=[]
    def dist(parts,*_):
        ri=parts[0][2];seen.append(ri.tolist());return ri[0].float(),dict(test=ri.tolist())
    monkeypatch.setattr(base,'pair_balanced_distance',dist)
    def aux(outputs,*a,global_objective,retrieval_objective,**kw):
        assert len(outputs)==1
        assert global_objective[0]==2.
        assert outputs[0].pairformer_edge_res_index.tolist()==[4,5]
        assert outputs[0].workspace8_residue_logits.tolist()==[2.,3.,4.,5.,0.,1.]
        return dict(distance=global_objective[0]),dict(single_reference=True)
    monkeypatch.setattr(base,'static_auxiliary_objectives',aux)
    static=SimpleNamespace(global_distance_logits=torch.zeros(6,2),global_edge_lig_index=torch.zeros(6,dtype=torch.long),
        global_edge_res_index=torch.arange(6),global_distance_bin_centers=torch.tensor([0.,10.]),
        pairformer_edge_res_index=torch.tensor([0,1]),workspace8_residue_logits=torch.arange(6.))
    z=torch.tensor([-4.,-4.,4.,4.,-4.,-4.],requires_grad=True);mask=z.detach()>=0
    result=SimpleNamespace(static=static,instance_permutation=None,seed_index=2,seed_tie_indices=torch.tensor([2]),
        initial_pocket_logits=z,pocket_logits=z,pocket_res_mask=mask,center=pos[mask].mean(0),valid=True,
        hard_center_surrogate=pos[mask].mean(0),workspace_res_mask=torch.ones(6,dtype=torch.bool),
        original_broad_res_mask=torch.ones(6,dtype=torch.bool),global_only=False)
    return base,pos,entries,original,result,z,seen


def test_all_local_objectives_single_consistent_reference_and_global_mean(monkeypatch):
    from multiflowdock.train.static_retained_multi_reference import loss_for
    _,pos,entries,_,result,z,seen=mock_loss(monkeypatch)
    x=dict(prot_res_pos=pos,_loss_instance_references=dict(entries=entries,status='strict_input'))
    total,terms,stats,_=loss_for(result,x,{},DP53LossWeights(1,1,1,1),legacy=object())
    assert stats['reference_count']==3 and stats['selected_reference_id']=='second'
    assert stats['center_error_A']==0 and stats['true_positive']==2
    assert 'center' not in terms and seen==[[0,1,2,3,4,5],[4,5,0,1,2,3],[2,3,4,5,0,1]]
    total.backward();assert torch.isfinite(z.grad).all() and z.grad.norm()>0


def test_ambiguous_shared_seed_only_global_objective_no_local_arbitrary_target(monkeypatch):
    from multiflowdock.train.static_retained_multi_reference import loss_for
    base,pos,entries,target,result,z,seen=mock_loss(monkeypatch)
    # Seed lies outside all three two-residue instances at a common center.
    target.pocket=torch.tensor([True,False,False,False,False,False])
    pos[1]=0;target.center=pos[0].clone();result.seed_index=1
    # The seed is not in any mapped target, all three centers equidistant.
    total,terms,stats,_=loss_for(result,dict(prot_res_pos=pos,_loss_instance_references=dict(entries=entries,status='strict_input')),
        {},DP53LossWeights(1,1,1,1),legacy=object())
    assert stats['reference_index'] is None and stats['false_positive'] is None
    assert set(terms)=={'global_pocket','global_distance'}


def test_no_policy_matches_existing_loss_and_grad_exactly(monkeypatch):
    from multiflowdock.train.static_retained_multi_reference import loss_for
    base,pos,entries,target,result,z,seen=mock_loss(monkeypatch)
    monkeypatch.setattr(base,'static_auxiliary_objectives',lambda *a,**k:({'distance':z.sum()*0},{}))
    args=(result,dict(prot_res_pos=pos),{},DP53LossWeights(1,1,1,1))
    a,ta,sa,_=base.loss_for(*args,legacy=object(),without_center=True)
    b,tb,sb,_=loss_for(*args,legacy=object())
    assert torch.equal(a,b) and all(torch.equal(v,tb[k]) for k,v in ta.items())
    ga=torch.autograd.grad(a,z,retain_graph=True)[0];gb=torch.autograd.grad(b,z)[0]
    assert torch.equal(ga,gb)
    assert sa['false_positive']==sb['false_positive'] and sb['reference_count']==1


def test_data_policy_never_added_to_blind_forward(monkeypatch):
    from multiflowdock.train.static_instance_reference_data import InstanceReferenceData
    from multiflowdock.train.static_dp53_conditional_data import ConditionalDP53Data
    data=object.__new__(InstanceReferenceData)
    monkeypatch.setattr(ConditionalDP53Data,'forward_inputs',lambda self,i:({'apo_only':'value'},{}))
    original_inputs={'prot_res_pos':torch.zeros(3,3)}
    monkeypatch.setattr(ConditionalDP53Data,'loss_inputs',lambda self,i:(None,original_inputs,{}))
    data.reference_policy=lambda i:dict(entries=[original_entry(3)],status='original_only')
    kwargs,_=data.forward_inputs(0)
    assert kwargs=={'apo_only':'value'}
    _,x,_=data.loss_inputs(0)
    assert '_loss_instance_references' in x and '_loss_instance_references' not in original_inputs
