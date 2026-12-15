import inspect
from types import SimpleNamespace
import torch
from multiflowdock.models.terminal_pose_quality import TerminalPoseQualityScorer,PoseQualityConfig,pose_quality_loss
from multiflowdock.data_v2.pose_quality import scorer_kwargs,quality_labels
from multiflowdock.dynamic_v2.state import so3_exp


def fixture():
    torch.manual_seed(77)
    ca=torch.randn(24,3)*3
    protein=torch.cat((ca,ca+torch.tensor([1.,.6,.2])))
    ri=torch.arange(24).repeat(2)
    lig=torch.tensor([[0.,0.,0.],[1.4,0.,0.],[1.7,1.3,0.]])
    inputs=dict(prot_atom_name=['CA']*24+['CB']*24,prot_atom_res_index=ri,
        prot_res_bb_complete=torch.ones(24,dtype=torch.bool),prot_atom_pos_apo=protein,
        prot_res_pos=ca,prot_res_resname=['ALA']*24,prot_atom_feat=torch.randn(48,32),
        prot_atom_is_heavy=torch.ones(48,dtype=torch.bool),
        prot_atom_is_backbone=torch.cat((torch.ones(24),torch.zeros(24))),
        prot_atom_is_sidechain=torch.cat((torch.zeros(24),torch.ones(24))),
        prot_atom_bond_index=torch.stack((torch.arange(24),torch.arange(24)+24)),
        lig_atom_pos_seed=lig+torch.tensor([100.,0.,0.]),lig_atom_feat=torch.randn(3,32),
        lig_bond_edge_index=torch.tensor([[0,1,1,2],[1,0,2,1]]),lig_bond_edge_attr=torch.randn(4,8),
        torsion_v2_dihedral_quads=torch.zeros((0,4),dtype=torch.long))
    for key in ('lig_partial_charge','lig_is_hbond_donor','lig_is_hbond_acceptor','lig_is_aromatic','lig_is_hydrophobe'):
        inputs[key]=torch.zeros(3)
    targets=dict(target_lig_atom_pos_holo_apo=lig,target_lig_atom_valid=torch.ones(3,dtype=torch.bool),
        target_prot_atom_pos_holo_aligned=protein,target_prot_atom_valid=torch.ones(48,dtype=torch.bool))
    prior=SimpleNamespace(s_lig=torch.randn(3,256),s_res=torch.randn(24,256))
    return inputs,targets,lig,protein,prior


def test_reference_and_bad_pose_labels():
    x,y,l,p,_=fixture();v=torch.ones(len(p),dtype=torch.bool);perms=[(0,1,2)]
    good=quality_labels(x,y,l,p,v,perms)
    bad=quality_labels(x,y,l+torch.tensor([3.,0.,0.]),p,v,perms)
    assert good['bin']==0 and good['rmsd']<1e-5 and good['interface_quality']==1
    assert bad['bin']==2 and abs(bad['rmsd']-3)<1e-5 and bad['interface_quality']<1


def test_joint_transform_labels_and_model_invariant():
    x,y,l,p,prior=fixture();v=torch.ones(len(p),dtype=torch.bool)
    rot=so3_exp(torch.tensor([.5,.2,-.7]));shift=torch.tensor([15.,-5.,3.])
    ll,pp=l@rot.T+shift,p@rot.T+shift
    label=quality_labels(x,y,ll,pp,v,[(0,1,2)])
    assert label['rmsd']<1e-4 and label['interface_quality']==1
    model=TerminalPoseQualityScorer(PoseQualityConfig(width=16,ffn=24,readout=32,dropout=0,
        pair_layers=1,protein_layers=1,protein_neighbors=24)).eval()
    a=model(prior,**scorer_kwargs(x,l,p,v,'cpu'))
    b=model(prior,**scorer_kwargs(x,ll,pp,v,'cpu'))
    assert torch.allclose(a['rmsd_bin_logits'],b['rmsd_bin_logits'],atol=2e-5,rtol=2e-5)


def test_protein_counterfactual_changes_structure_branch_and_label():
    x,y,l,p,prior=fixture();v=torch.ones(len(p),dtype=torch.bool)
    bad=p.clone();bad[24:]+=torch.tensor([3.,0.,0.])
    label=quality_labels(x,y,l,bad,v,[(0,1,2)])
    assert label['rmsd']<1e-5 and label['interface_quality']<1
    model=TerminalPoseQualityScorer(PoseQualityConfig(width=16,ffn=24,readout=32,dropout=0,
        pair_layers=1,protein_layers=1)).eval()
    a=model(prior,**scorer_kwargs(x,l,p,v,'cpu'))
    b=model(prior,**scorer_kwargs(x,l,bad,v,'cpu'))
    assert not torch.allclose(a['interface_quality'],b['interface_quality'],atol=1e-7,rtol=1e-7)
    loss,_=pose_quality_loss(b,torch.tensor([0]),torch.tensor([label['interface_quality']]))
    loss.backward()
    for module in (model.protein_local,model.interface_head,model.rmsd_bin_head):
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters())


def test_missing_atoms_keep_reference_denominator():
    x,y,l,p,_=fixture();v=torch.ones(len(p),dtype=torch.bool)
    a=quality_labels(x,y,l,p,v,[(0,1,2)])
    v[24:]=False
    b=quality_labels(x,y,l,p,v,[(0,1,2)])
    assert a['interface_pairs']==b['interface_pairs'] and b['interface_quality']<a['interface_quality']
    assert b['interface_coverage']<1


def test_no_target_or_source_forward_inputs():
    names=inspect.signature(TerminalPoseQualityScorer.forward).parameters
    assert not any(k in names for k in ('targets','rmsd','seed','source','time','true_pocket','holo'))


def test_global_ligand_and_grouped_sidechain_symmetry():
    x,y,l,p,_=fixture();v=torch.ones(len(p),dtype=torch.bool)
    x['prot_res_resname'][0]='ASP'
    x['prot_atom_name'][24]='OD1';x['prot_atom_name'][25]='OD2'
    x['prot_atom_res_index'][25]=0
    pp=p.clone();pp[24],pp[25]=p[25].clone(),p[24].clone()
    label=quality_labels(x,y,l[[1,0,2]],pp,v,[(0,1,2),(1,0,2)])
    assert label['rmsd']<1e-5 and label['interface_quality']==1


def test_core_missing_is_not_silent_fit_fallback():
    x,y,l,p,_=fixture();v=torch.ones(len(p),dtype=torch.bool)
    y['target_prot_atom_valid'][:24]=False
    import pytest
    with pytest.raises(ValueError,match='POSE_CORE_MAPPING_INCOMPLETE'):
        quality_labels(x,y,l,p,v,[(0,1,2)])
    measured=quality_labels(x,y,l,p,v,[(0,1,2)],fit_mode='fixed_apo_gauge')
    assert measured['fit_mode']=='fixed_apo_gauge' and measured['core_atoms']==0


def test_frozen_constructor_rng_isolation():
    torch.manual_seed(123)
    saved=torch.get_rng_state().clone()
    with torch.random.fork_rng(devices=[]):
        TerminalPoseQualityScorer(PoseQualityConfig(width=16,ffn=24,readout=32,pair_layers=1,protein_layers=1))
    assert torch.equal(torch.get_rng_state(),saved)


def test_common_core_missing_reference_is_fixed_across_candidates():
    from multiflowdock.data_v2.pose_quality import stable_core
    x,y,l,p,_=fixture();v=torch.ones(len(p),dtype=torch.bool)
    nominal=stable_core(x,v,allow_partial=True)
    y['target_prot_atom_valid'][nominal[:2]]=False
    common=stable_core(x,y['target_prot_atom_valid'],allow_partial=True)
    assert len(common)==len(nominal)-2 and not torch.isin(nominal[:2],common).any()
    native=quality_labels(x,y,l,p,v,[(0,1,2)],fit_mode='apo_dense_common_core')
    bad=quality_labels(x,y,l+3,p,v,[(0,1,2)],fit_mode='apo_dense_common_core')
    assert native['rmsd']<1e-5 and bad['rmsd']>5 and native['core_atoms']==bad['core_atoms']
    moved=p.clone();moved[nominal[:2]]=1000
    unchanged=quality_labels(x,y,l,moved,v,[(0,1,2)],fit_mode='apo_dense_common_core')
    assert unchanged['rmsd']<1e-5


def test_common_core_candidate_missing_does_not_change_reference_core():
    from multiflowdock.data_v2.pose_quality import stable_core
    import pytest
    x,y,l,p,_=fixture();v=torch.ones(len(p),dtype=torch.bool)
    core=stable_core(x,y['target_prot_atom_valid'],allow_partial=True)
    v[core[0]]=False
    with pytest.raises(ValueError,match='POSE_CANDIDATE_CORE_INCOMPLETE'):
        quality_labels(x,y,l,p,v,[(0,1,2)],fit_mode='apo_dense_common_core')
