import copy
import inspect
from dataclasses import asdict

import torch
from test_terminal_pose_quality import fixture as pose_fixture
from multiflowdock.data_v2.complex_quality import complex_scorer_kwargs, complex_quality_labels, ranking_preferences
from multiflowdock.models.terminal_complex_quality import (
    TerminalComplexQualityScorer, ComplexQualityConfig, chi_geometry, complex_quality_loss, ranking_loss,
)
from multiflowdock.models.terminal_pose_quality import TerminalPoseQualityScorer, PoseQualityConfig, SCHEMA
from multiflowdock.dynamic_v2.state import so3_exp


def fixture():
    x,y,l,_,static=pose_fixture()
    ca=x['prot_res_pos']; n=len(ca)
    offsets=torch.tensor([[-.7,1.,0.],[0.,0.,0.],[1.5,0.,0.],[0.,0.,1.5],[.5,1.,2.]])
    p=(ca[:,None]+offsets).flatten(0,1)
    x.update(prot_atom_pos_apo=p,prot_atom_name=['N','CA','C','CB','CG']*n,
        prot_atom_res_index=torch.arange(n).repeat_interleave(5),prot_atom_feat=torch.randn(5*n,32),
        prot_atom_is_heavy=torch.ones(5*n,dtype=torch.bool),
        prot_atom_is_backbone=torch.tensor([1,1,1,0,0]).repeat(n),
        prot_atom_is_sidechain=torch.tensor([0,0,0,1,1]).repeat(n),
        prot_atom_bond_index=torch.stack((torch.arange(5*n-1),torch.arange(1,5*n))),
        prot_res_edge_index=torch.stack((torch.arange(n-1),torch.arange(1,n))),
        prot_res_frame_input_valid=torch.ones(n,dtype=torch.bool),
        prot_res_frame_action_valid=torch.ones(n,dtype=torch.bool),
        prot_chi_quad=torch.arange(n)[:,None]*5+torch.tensor([0,1,3,4]),
        prot_chi_res_index=torch.arange(n),prot_chi_order=torch.ones(n),
        prot_chi_period_rad=torch.full((n,),2*torch.pi),prot_chi_input_valid=torch.ones(n,dtype=torch.bool))
    y.update(target_prot_atom_pos_holo_aligned=p,target_prot_atom_valid=torch.ones(len(p),dtype=torch.bool))
    return x,y,l,p,static,torch.ones(n,dtype=torch.bool)


def model():
    return TerminalComplexQualityScorer(ComplexQualityConfig(protein_width=16,protein_ffn=24,protein_layers=1,dropout=0),
        PoseQualityConfig(width=16,ffn=24,readout=32,pair_layers=1,protein_layers=1,dropout=0)).eval()


def test_budget_and_old_weights_migrate_exactly():
    m=TerminalComplexQualityScorer()
    assert 31_000_000 < sum(p.numel() for p in m.parameters()) <= 35_000_000
    old=TerminalPoseQualityScorer()
    receipt=m.migrate_pose(dict(schema=SCHEMA,model=old.state_dict(),config={'cfg':asdict(old.cfg)}))
    assert receipt['loaded_pose_parameters']==30_907_844
    assert all(torch.equal(v,m.pose.state_dict()[k]) for k,v in old.state_dict().items())


def test_initial_joint_score_preserves_pose_order():
    x,y,l,p,static,roi=fixture();v=torch.ones(len(p),dtype=torch.bool);m=model()
    out=m(static,**complex_scorer_kwargs(x,l,p,v,roi,'cpu'))
    assert torch.allclose(out['joint_score'],torch.logit(out['pose_score'].clamp(1e-6,1-1e-6)))


def test_common_transform_invariance():
    x,y,l,p,static,roi=fixture();v=torch.ones(len(p),dtype=torch.bool);m=model()
    a=m(static,**complex_scorer_kwargs(x,l,p,v,roi,'cpu'))
    r=so3_exp(torch.tensor([.3,-.2,.4]));s=torch.tensor([15.,-5.,4.])
    xx=copy.copy(x);xx['prot_atom_pos_apo']=p@r.T+s;xx['prot_res_pos']=x['prot_res_pos']@r.T+s
    b=m(static,**complex_scorer_kwargs(xx,l@r.T+s,p@r.T+s,v,roi,'cpu'))
    assert torch.allclose(a['backbone_logits'],b['backbone_logits'],atol=2e-5,rtol=2e-5)
    assert torch.allclose(a['chi_error_fraction'],b['chi_error_fraction'],atol=2e-5,rtol=2e-5)


def test_backbone_and_chi_labels_distinguish_motion():
    x,y,l,p,_,roi=fixture();v=torch.ones(len(p),dtype=torch.bool)
    good=complex_quality_labels(x,y,l,p,v,[(0,1,2)],roi)
    assert good['backbone_error_a'].max()<1e-4 and good['chi_error_fraction'].max()<1e-4
    bad=p.clone();bad[0]+=torch.tensor([2.,0.,0.])
    label=complex_quality_labels(x,y,l,bad,v,[(0,1,2)],roi)
    assert label['backbone_error_a'][0]>.5 and label['chi_error_fraction'][0]>.01


def test_new_heads_sense_small_candidate_protein_changes():
    x,_,l,p,static,roi=fixture();v=torch.ones(len(p),dtype=torch.bool);m=model()
    a=m(static,**complex_scorer_kwargs(x,l,p,v,roi,'cpu'))
    altered=p.clone();altered[0,0]+=.1;altered[4,0]+=.1
    b=m(static,**complex_scorer_kwargs(x,l,altered,v,roi,'cpu'))
    assert (a['backbone_logits'][0]-b['backbone_logits'][0]).abs().max()>1e-6
    assert (a['chi_error_fraction'][0]-b['chi_error_fraction'][0]).abs()>1e-6


def test_absent_reference_has_no_protein_loss():
    x,y,l,p,static,roi=fixture();v=torch.ones(len(p),dtype=torch.bool)
    # Keep CA reference for the common alignment; all N/C/chi labels unavailable.
    y['target_prot_atom_valid'][:]=False;y['target_prot_atom_valid'][1::5]=True
    label=complex_quality_labels(x,y,l,p,v,[(0,1,2)],roi)
    assert not label['backbone_mask'].any() and not label['chi_mask'].any()
    out=model()(static,**complex_scorer_kwargs(x,l,p,v,roi,'cpu'))
    loss,parts=complex_quality_loss(out,label)
    assert torch.isfinite(loss) and parts['backbone_ce']==0 and parts['chi_huber']==0
    assert label['protein_summary']['binding']['backbone_error_a'] is None


def test_missing_candidate_keeps_reference_denominator():
    x,y,l,p,_,roi=fixture();v=torch.ones(len(p),dtype=torch.bool);v[0]=False
    label=complex_quality_labels(x,y,l,p,v,[(0,1,2)],roi)
    assert label['backbone_mask'][0] and label['backbone_error_a'][0]==16
    assert label['chi_mask'][0] and label['chi_error_fraction'][0]==1


def test_correct_large_motion_is_not_penalized_for_leaving_apo():
    x,y,l,p,_,roi=fixture();v=torch.ones(len(p),dtype=torch.bool)
    reference=p.clone();reference[:5]+=torch.tensor([3.,0.,0.])
    y['target_prot_atom_pos_holo_aligned']=reference
    apo=complex_quality_labels(x,y,l,p,v,[(0,1,2)],roi,fit_mode='fixed_apo_gauge')
    restored=complex_quality_labels(x,y,l,reference,v,[(0,1,2)],roi,fit_mode='fixed_apo_gauge')
    assert apo['backbone_error_a'][0]==3 and restored['backbone_error_a'][0]==0
    assert restored['protein_summary']['binding']['backbone_delta_apo_a']>0


def test_pt_chi_symmetry_period_is_used():
    x,y,l,p,_,roi=fixture();v=torch.ones(len(p),dtype=torch.bool)
    x['prot_chi_period_rad'][0]=torch.pi
    moved=p.clone();center=p[1]
    moved[4]=(p[4]-center)@so3_exp(torch.tensor([0.,0.,torch.pi])).T+center
    label=complex_quality_labels(x,y,l,moved,v,[(0,1,2)],roi)
    assert label['chi_error_fraction'][0]<1e-5 and label['backbone_error_a'][0]<1e-4


def test_nonfinite_chi_is_masked_not_nan():
    x,_,_,p,_,_=fixture();p=p.clone();p[0]=float('nan')
    angle,valid=chi_geometry(p,x['prot_chi_quad'],torch.ones(len(p),dtype=torch.bool),x['prot_chi_input_valid'])
    assert not valid[0] and torch.isfinite(angle).all()


def test_sequential_point_backward_and_small_rank_backward():
    x,y,l,p,static,roi=fixture();v=torch.ones(len(p),dtype=torch.bool);m=model();outputs=[];labels=[]
    for shift in (0.,3.):
        label=complex_quality_labels(x,y,l+shift,p,v,[(0,1,2)],roi)
        out=m(static,**complex_scorer_kwargs(x,l+shift,p,v,roi,'cpu'))
        loss,_=complex_quality_loss(out,label);loss.backward()
        outputs.append({'joint_score':out['joint_score']});labels.append(label)
    prefs=ranking_preferences(labels);assert prefs==[(0,1)]
    ranking_loss(outputs,prefs).backward()
    for module in (m.pose,m.protein_global,m.backbone_head,m.chi_head,m.rank_head):
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters())


def test_forward_never_accepts_reference_and_ambiguous_rank_skipped():
    assert not any(k in inspect.signature(TerminalComplexQualityScorer.forward).parameters
                   for k in ('targets','holo','source','time','true_pocket'))
    a=dict(rmsd=1.,interface_quality=.8,protein_summary={'binding':{'backbone_error_a':2.,'chi_error_fraction':.2}})
    b=dict(rmsd=3.,interface_quality=.9,protein_summary={'binding':{'backbone_error_a':.3,'chi_error_fraction':.1}})
    assert ranking_preferences([a,b])==[]


def conditioned_model(mode):
    return TerminalComplexQualityScorer(ComplexQualityConfig(protein_width=16,protein_ffn=24,
        protein_layers=1,dropout=0,conditioning=mode),
        PoseQualityConfig(width=16,ffn=24,readout=32,pair_layers=1,protein_layers=1,dropout=0)).eval()


def test_conditioned_budget_zero_initialization_and_old_load():
    m=TerminalComplexQualityScorer(ComplexQualityConfig(conditioning='static_interaction'))
    assert sum(p.numel() for p in m.parameters())==34_734_927
    x,y,l,p,s,roi=fixture();s.s_res=torch.randn(len(roi),256);s.s_lig=torch.randn(len(l),256)
    v=torch.ones(len(p),dtype=torch.bool);a=model();b=conditioned_model('static_interaction')
    b.load_state_dict(a.state_dict(),strict=False)
    aa=a(s,**complex_scorer_kwargs(x,l,p,v,roi,'cpu'))
    bb=b(s,**complex_scorer_kwargs(x,l,p,v,roi,'cpu'))
    assert torch.equal(aa['backbone_logits'],bb['backbone_logits'])
    assert torch.equal(aa['chi_error_fraction'],bb['chi_error_fraction'])
    a.load_state_dict(a.state_dict(),strict=True)


def test_static_condition_is_pose_independent_but_identity_sensitive():
    x,y,l,p,s,roi=fixture();s.s_res=torch.randn(len(roi),256);s.s_lig=torch.randn(len(l),256)
    m=conditioned_model('static');torch.nn.init.normal_(m.static_condition.weight,std=.01)
    v=torch.ones(len(p),dtype=torch.bool);kw=complex_scorer_kwargs(x,l,p,v,roi,'cpu')
    a=m(s,**kw);b=m(s,**dict(kw,candidate_lig_pos=kw['candidate_lig_pos']+5))
    assert torch.equal(a['backbone_logits'],b['backbone_logits'])
    other=copy.deepcopy(s);other.s_lig=torch.randn_like(s.s_lig)
    c=m(other,**kw)
    assert not torch.allclose(a['backbone_logits'],c['backbone_logits'])


def test_interaction_condition_and_gradients():
    x,y,l,p,s,roi=fixture();s.s_res=torch.randn(len(roi),256);s.s_lig=torch.randn(len(l),256)
    m=conditioned_model('static_interaction');v=torch.ones(len(p),dtype=torch.bool)
    kw=complex_scorer_kwargs(x,l,p,v,roi,'cpu')
    label=complex_quality_labels(x,y,l,p,v,[(0,1,2)],roi)
    a=m(s,**kw);loss,_=complex_quality_loss(a,label);loss.backward()
    assert m.static_condition.weight.grad.abs().sum()>0
    assert m.interaction_condition.weight.grad.abs().sum()>0
    torch.nn.init.normal_(m.interaction_condition.weight,std=.05)
    a=m(s,**kw);b=m(s,**dict(kw,candidate_lig_pos=kw['candidate_lig_pos']+5))
    assert (a['backbone_logits']-b['backbone_logits']).abs().max()>1e-8
