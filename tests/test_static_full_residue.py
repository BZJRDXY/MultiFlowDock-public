import torch
import pytest
from test_static_dp53 import parent_data
from multiflowdock.models.static_full_residue import FullResidueTrunk,migration_report


def model_for(parent):
    return FullResidueTrunk.from_parent(parent,width=64,joint_blocks=2,instance_recycles=2)


def test_only_encoders_inherited_and_no_learned_pruning(parent_data):
    parent,x=parent_data;model=model_for(parent)
    report=migration_report(parent,model)
    assert report['inherited_exact']
    assert 'local_pairformer' in report['removed_modules']
    assert 'cross_blocks' in report['removed_modules']
    assert not any('workspace8' in k or 'center_head' in k for k in model.state_dict())
    out=model.eval()(**x,instance_seed_index=0)
    assert len(out.pocket_logits)==len(x['prot_res_pos'])
    assert len(out.recycle_logits)==2


def test_ligand_can_change_residue_ranking_scores(parent_data):
    parent,x=parent_data;model=model_for(parent).eval()
    x2=dict(x,lig_atom_feat=x['lig_atom_feat'].clone())
    x2['lig_atom_feat'][0]+=torch.arange(x2['lig_atom_feat'].shape[-1])*0.1
    with torch.no_grad():a=model(**x,instance_seed_index=0);b=model(**x2,instance_seed_index=0)
    # A constant shift would cancel in seed sampling/ranking (the old v2 bug).
    delta=(a.global_logits-a.global_logits.mean())-(b.global_logits-b.global_logits.mean())
    assert delta.abs().max()>1e-6


def test_gradient_reaches_encoders_and_all_residue_decoder(parent_data):
    parent,x=parent_data;model=model_for(parent).train()
    out=model(**x,instance_seed_index=0)
    loss=out.pocket_logits.square().mean()+out.global_logits.square().mean()
    loss+=sum(y.square().mean() for _,y in model.distance_chunks(out,3))
    loss.backward()
    for name in ('encoder.protein_input.weight','encoder.ligand_input.weight',
                 'protein_project.weight','pocket_readout.1.weight','seed_condition.0.weight',
                 'distance_protein.weight'):
        p=dict(model.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0,name


def test_apo_and_ligand_pose_independence(parent_data):
    parent,x=parent_data;model=model_for(parent).eval()
    shift=torch.tensor([7.,-3.,2.])
    x2=dict(x,prot_res_pos=x['prot_res_pos']+shift,
            lig_atom_pos_seed=x['lig_atom_pos_seed']+torch.tensor([-11.,4.,9.]))
    with torch.no_grad():a=model(**x,instance_seed_index=0);b=model(**x2,instance_seed_index=0)
    assert torch.allclose(a.pocket_logits,b.pocket_logits,atol=1e-4,rtol=1e-4)
    if a.center is not None:assert torch.allclose(b.center,a.center+shift,atol=1e-4)


def test_no_reference_input_or_empty_fallback(parent_data):
    parent,x=parent_data;model=model_for(parent).eval()
    with pytest.raises(ValueError,match='FORBIDDEN'):model(**x,target_pocket=torch.ones(1))
    with torch.no_grad():
        model.pocket_readout[-1].weight.zero_();model.pocket_readout[-1].bias.fill_(-10)
        out=model(**x,instance_seed_index=0)
    assert out.center is None
    with pytest.raises(ValueError,match='EMPTY_POCKET'):out.dynamic_inputs()


def test_global_phase_skips_instance_recycles(parent_data):
    parent,x=parent_data;model=model_for(parent);model.set_phase('global')
    out=model(**x)
    assert out.recycle_logits==() and out.center is None
    assert not model.seed_condition[0].weight.requires_grad


def test_residue_permutation_equivariance(parent_data):
    parent,x=parent_data;model=model_for(parent).eval()
    n=len(x['prot_res_pos']);perm=torch.arange(n-1,-1,-1);inv=torch.argsort(perm)
    y=dict(x)
    for key in ('prot_res_feat','prot_res_pos','res_batch','sidecar_esm_res_emb'):
        if torch.is_tensor(x.get(key)) and len(x[key])==n:y[key]=x[key][perm]
    if x.get('prot_res_edge_index') is not None:y['prot_res_edge_index']=inv[x['prot_res_edge_index']]
    with torch.no_grad():a=model(**x,instance_seed_index=0);b=model(**y,instance_seed_index=int(inv[0]))
    assert torch.allclose(a.global_logits[perm],b.global_logits,atol=2e-4,rtol=2e-4)
    assert torch.allclose(a.pocket_logits[perm],b.pocket_logits,atol=2e-4,rtol=2e-4)


def test_independent_rotation_invariance(parent_data):
    parent,x=parent_data;model=model_for(parent).eval()
    rotation=torch.tensor([[0.,-1,0],[1,0,0],[0,0,1.]])
    y=dict(x,prot_res_pos=x['prot_res_pos']@rotation,
           lig_atom_pos_seed=x['lig_atom_pos_seed']@rotation.T)
    with torch.no_grad():a=model(**x,instance_seed_index=0);b=model(**y,instance_seed_index=0)
    assert torch.allclose(a.pocket_logits,b.pocket_logits,atol=2e-4,rtol=2e-4)
    if a.center is not None:assert torch.allclose(a.center@rotation,b.center,atol=2e-4)


def test_distance_chunking_matches_dense_and_bfloat_features(parent_data):
    parent,x=parent_data;model=model_for(parent).eval()
    with torch.no_grad():out=model(**x,instance_seed_index=0)
    out.residue_features=out.residue_features.bfloat16();out.ligand_features=out.ligand_features.bfloat16()
    chunked=torch.cat([v for _,v in model.distance_chunks(out,3)],1)
    dense=torch.cat([v for _,v in model.distance_chunks(out,10000)],1)
    assert torch.allclose(chunked,dense,atol=1e-6,rtol=1e-6)
