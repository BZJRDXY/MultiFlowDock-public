from types import SimpleNamespace
import pytest
import torch
from multiflowdock.train.static_pt_v2_loss_adapter import bind_static_heavy_targets


def example():
    x=dict(prot_atom_pos_apo=torch.arange(12,dtype=torch.float32).reshape(4,3),
        prot_atom_feat=torch.ones(4,17),prot_atom_res_index=torch.tensor([0,0,1,1]),
        prot_atom_batch=torch.zeros(4,dtype=torch.long),res_batch=torch.zeros(2,dtype=torch.long),
        prot_res_pos=torch.arange(6,dtype=torch.float32).reshape(2,3),lig_atom_feat=torch.ones(3,31))
    y=dict(target_prot_atom_pos_holo_aligned=x['prot_atom_pos_apo']+1,
           target_prot_atom_valid=torch.tensor([True,True,False,True]))
    legacy=SimpleNamespace(prot_atom_pos=x['prot_atom_pos_apo'].clone(),
        prot_atom_feat=x['prot_atom_feat'].clone(),prot_atom_res_index=x['prot_atom_res_index'].clone(),
        prot_res_pos=x['prot_res_pos'].clone(),res_batch=x['res_batch'].clone(),
        lig_atom_feat=x['lig_atom_feat'].clone(),coflow_cold_protein_atom_pos_holo_aligned=torch.empty(0,3))
    return legacy,x,y


def test_explicit_separate_loss_batch_does_not_mutate_inputs():
    legacy,x,y=example();before={k:v.clone() for k,v in x.items()}
    bound=bind_static_heavy_targets(legacy,x,y)
    assert bound is not legacy
    assert legacy.coflow_cold_protein_atom_pos_holo_aligned.shape==(0,3)
    assert bound.coflow_cold_protein_atom_pos_holo_aligned is y['target_prot_atom_pos_holo_aligned']
    assert torch.equal(bound.coflow_cold_protein_atom_valid,y['target_prot_atom_valid'])
    assert all(torch.equal(x[k],v) for k,v in before.items())
    assert not any('target' in k or 'holo' in k for k in x)


@pytest.mark.parametrize('key',['prot_atom_pos','prot_atom_feat','prot_atom_res_index','prot_res_pos','res_batch','lig_atom_feat'])
def test_unrelated_or_reordered_legacy_batch_rejected(key):
    legacy,x,y=example();setattr(legacy,key,getattr(legacy,key)+1)
    with pytest.raises(ValueError,match='PACKING_IDENTITY_MISMATCH'):
        bind_static_heavy_targets(legacy,x,y)


def test_existing_nonempty_conflicting_alias_rejected():
    legacy,x,y=example();legacy.coflow_cold_protein_atom_pos_holo_aligned=y['target_prot_atom_pos_holo_aligned']+1
    with pytest.raises(ValueError,match='ALIAS_CONFLICT'):
        bind_static_heavy_targets(legacy,x,y)


def test_binding_is_idempotent_on_same_authoritative_labels():
    legacy,x,y=example();bound=bind_static_heavy_targets(legacy,x,y)
    again=bind_static_heavy_targets(bound,x,y)
    assert torch.equal(again.coflow_cold_protein_atom_pos_holo_aligned,bound.coflow_cold_protein_atom_pos_holo_aligned)


def test_cross_complex_index_rejected():
    legacy,x,y=example();x['prot_atom_batch'][0]=1
    with pytest.raises(ValueError,match='COMPLEX_INDEX'):
        bind_static_heavy_targets(legacy,x,y)


def test_invalid_target_not_converted_to_valid_negative():
    legacy,x,y=example();y['target_prot_atom_pos_holo_aligned'][2]=float('nan')
    bound=bind_static_heavy_targets(legacy,x,y)
    assert not bound.coflow_cold_protein_atom_valid[2]
    assert torch.isnan(bound.coflow_cold_protein_atom_pos_holo_aligned[2]).all()


def test_valid_nonfinite_target_rejected():
    legacy,x,y=example();y['target_prot_atom_pos_holo_aligned'][0]=float('nan')
    with pytest.raises(ValueError,match='VALID_HOLO_ATOM_NONFINITE'):
        bind_static_heavy_targets(legacy,x,y)


def test_wrong_feature_schema_rejected():
    legacy,x,y=example();x['prot_atom_feat']=torch.ones(4,16)
    with pytest.raises(ValueError,match='FEATURE_SCHEMA'):
        bind_static_heavy_targets(legacy,x,y)


def test_partial_heavy_residue_omitted_without_mutating_center_targets():
    legacy,x,y=example();original=y['target_prot_atom_valid'].clone()
    bound=bind_static_heavy_targets(legacy,x,y,complete_heavy_residues_only=True)
    assert bound.coflow_cold_protein_atom_valid.tolist()==[True,True,False,False]
    assert bound.static_heavy_partial_residues_omitted==1
    assert torch.equal(y['target_prot_atom_valid'],original)
    assert bound.static_heavy_target_binding_protocol.endswith('_v2')


def test_complete_heavy_policy_does_not_require_unmapped_hydrogens():
    legacy,x,y=example();x['prot_atom_feat'][2,11]=0.01
    legacy.prot_atom_feat=x['prot_atom_feat'].clone()
    bound=bind_static_heavy_targets(legacy,x,y,complete_heavy_residues_only=True)
    assert bound.coflow_cold_protein_atom_valid.tolist()==[True,True,False,True]
    assert bound.static_heavy_partial_residues_omitted==0
