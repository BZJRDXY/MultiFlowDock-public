import copy
import pytest
import torch

from multiflowdock.models.pocket_instance_readout import detect_strict_c2, resolve_pocket_instance


def fixture():
    # Each spatial site contains residues from BOTH chains. C2 swaps chains,
    # but selecting a site is explicitly not selecting a chain.
    a=torch.tensor([[14.,0,0],[15.,1,1],[14.,2,-1],[-14.,0,0],[-15.,-1,1],[-14.,-2,-1]])
    rotation=torch.diag(torch.tensor([-1.,-1.,1.]))
    pos=torch.cat((a,a@rotation))
    n=len(pos)
    feat=torch.randn(6,4).repeat(2,1)
    x=dict(prot_res_chain=['A']*6+['B']*6,prot_res_pos=pos,
        prot_res_resseq=torch.arange(6).repeat(2),prot_res_icode=['']*n,
        prot_res_resname=['ALA']*n,prot_res_feat=feat,esm_res_emb=feat,
        prot_atom_res_index=torch.arange(n),prot_atom_name=['CA']*n,
        prot_atom_element=['C']*n,prot_atom_feat=feat,prot_atom_pos_apo=pos.clone(),
        prot_atom_bond_index=torch.empty(2,0,dtype=torch.long),prot_atom_bond_order=torch.empty(0),
        prot_atom_bond_is_aromatic=torch.empty(0,dtype=torch.bool),
        prot_peptide_res_pair_index=torch.empty(2,0,dtype=torch.long),
        lig_atom_pos_seed=torch.tensor([[-1.,0,0],[1.,0,0]]))
    for key in ('prot_res_is_modified','prot_res_has_ca','prot_res_bb_complete',
                'prot_res_frame_input_valid','prot_res_frame_action_valid'):
        x[key]=torch.ones(n,dtype=torch.bool)
    return x,torch.full((n,),.99)


def resolve(x,p):
    return resolve_pocket_instance(x,p,generator=torch.Generator().manual_seed(7))


def test_exact_input_detection_and_single_cross_chain_instance():
    x,p=fixture();check=detect_strict_c2(x)
    assert check.status=='STRICT_INPUT_C2'
    out=resolve(x,p)
    assert out.status=='CANDIDATE_STRICT_C2_INSTANCE' and out.valid
    assert len(out.alternatives)==2 and out.pocket_res_mask.sum()==6
    assert out.pocket_res_mask[:6].sum()==3 and out.pocket_res_mask[6:].sum()==3
    assert out.center.norm()>12 and torch.equal(out.center,x['prot_res_pos'][out.pocket_res_mask].mean(0))
    assert out.diagnostics['model_calls']==0
    assert set(out.dynamic_inputs(allow_experimental=True))=={'initial_center','pocket_res_mask'}
    with pytest.raises(ValueError,match='NOT_PROMOTED'):out.dynamic_inputs()


def test_c2_domains_do_not_require_disconnected_core_graph():
    x,p=fixture()
    a=torch.tensor([[18.5,0,0],[11.,0,1],[3.5,0,-1],[-18.5,0,0],[-11.,0,1],[-3.5,0,-1]])
    x['prot_res_pos']=torch.cat((a,a@torch.diag(torch.tensor([-1.,-1.,1.]))))
    x['prot_atom_pos_apo']=x['prot_res_pos'].clone()
    adjacency=torch.cdist(x['prot_res_pos'],x['prot_res_pos'])<=8
    reached=adjacency[0]
    for _ in range(len(p)):reached=adjacency[reached].any(0)
    assert reached.all()  # A connected graph is not treated as one instance.
    out=resolve(x,p)
    assert out.valid and len(out.alternatives)==2 and out.pocket_res_mask.sum()==6


def test_chain_names_do_not_select_a_site():
    x,p=fixture();a=resolve(x,p)
    x['prot_res_chain']=['renamed-Z']*6+['renamed-C']*6
    b=resolve(x,p)
    assert torch.equal(a.pocket_res_mask,b.pocket_res_mask)


def test_rigid_transform_preserves_alternative_set():
    x,p=fixture();a=resolve(x,p)
    q,_=torch.linalg.qr(torch.randn(3,3));q[:,0]*=torch.det(q)
    translation=torch.tensor([31.,-10.,5.])
    for key in ('prot_res_pos','prot_atom_pos_apo'):x[key]=x[key]@q+translation
    x['lig_atom_pos_seed']=x['lig_atom_pos_seed']@q+torch.tensor([-20.,1.,0.])
    b=resolve(x,p)
    assert b.valid
    assert all(any(torch.equal(mask,other) for other in b.alternatives) for mask in a.alternatives)
    assert torch.allclose(b.center,x['prot_res_pos'][b.pocket_res_mask].mean(0),atol=1e-5)


def test_residue_and_atom_reindexing_preserves_alternative_set():
    x,p=fixture();a=resolve(x,p);order=torch.randperm(len(p));inverse=torch.argsort(order)
    y={}
    for k,v in x.items():
        if k=='prot_atom_res_index':y[k]=torch.arange(len(p))
        elif torch.is_tensor(v) and len(v)==len(p):y[k]=v[order]
        elif isinstance(v,list) and len(v)==len(p):y[k]=[v[i] for i in order]
        else:y[k]=v
    b=resolve(y,p[order]);assert b.valid
    assert all(any(torch.equal(mask,other[inverse]) for other in b.alternatives) for mask in a.alternatives)


@pytest.mark.parametrize('change',['features','atoms','bonds','masks','near_geometry','missing'])
def test_no_automatic_split_when_input_equivalence_not_confirmed(change):
    x,p=fixture()
    if change=='features':x['prot_res_feat']=x['prot_res_feat'].clone();x['prot_res_feat'][0,0]+=.1
    elif change=='atoms':x['prot_atom_pos_apo']=x['prot_atom_pos_apo'].clone();x['prot_atom_pos_apo'][0,0]+=.1
    elif change=='bonds':
        x['prot_atom_bond_index']=torch.tensor([[0],[1]])
        x['prot_atom_bond_order']=torch.ones(1);x['prot_atom_bond_is_aromatic']=torch.zeros(1,dtype=torch.bool)
    elif change=='masks':x['prot_res_frame_action_valid'][0]=False
    elif change=='near_geometry':x['prot_res_pos']=x['prot_res_pos'].clone();x['prot_res_pos'][0,0]+=.16
    else:del x['esm_res_emb']
    out=resolve(x,p)
    assert out.status=='UNCHANGED_P_MEAN' and not out.alternatives
    assert out.diagnostics['symmetry_status']!='STRICT_INPUT_C2'


def test_single_mode_is_not_forced_to_split():
    x,p=fixture();p[(x['prot_res_pos'][:,0]<0)]=.01
    out=resolve(x,p)
    assert out.status=='UNCHANGED_SINGLE_MODE' and torch.equal(out.pocket_res_mask,p>=.5)


def test_extended_ligand_and_weak_or_connected_predictions_abstain():
    x,p=fixture();x['lig_atom_pos_seed']=torch.tensor([[-20.,0,0],[20.,0,0]])
    out=resolve(x,p);assert not out.valid
    with pytest.raises(ValueError,match='ABSTAIN'):out.dynamic_inputs(allow_experimental=True)
    x,p=fixture();p[:]=.6
    assert not resolve(x,p).valid


def test_no_target_read_or_input_mutation():
    x,p=fixture();before=copy.deepcopy(x)
    class InputOnly(dict):
        def __getitem__(self,key):
            assert 'target' not in key and 'holo' not in key
            return super().__getitem__(key)
    resolve(InputOnly(x),p)
    assert all(torch.equal(v,before[k]) if torch.is_tensor(v) else v==before[k] for k,v in x.items())


def test_empty_and_single_chain():
    x,p=fixture()
    assert not resolve(x,torch.zeros_like(p)).valid
    x['prot_res_chain']=['one']*len(p)
    out=resolve(x,p);assert out.valid and not out.alternatives


def test_explicit_inference_adapter_one_call_and_frozen_only():
    from multiflowdock.models.pocket_instance_readout import predict_pocket_for_denoiser
    x,p=fixture()
    class Output:
        def instance_readout(self,inputs,*,generator,config):
            return resolve_pocket_instance(inputs,p,generator=generator,config=config)
    class Model:
        training=False
        dp53_sampling_training=False
        calls=0
        def __call__(self,**kwargs):self.calls+=1;return Output()
    model=Model()
    out=predict_pocket_for_denoiser(model,{},x,seed_generator=torch.Generator().manual_seed(1),
        instance_generator=torch.Generator().manual_seed(1))
    assert out.valid and model.calls==1
    model.training=True
    with pytest.raises(ValueError,match='FROZEN'):
        predict_pocket_for_denoiser(model,{},x,seed_generator=None,instance_generator=None)
