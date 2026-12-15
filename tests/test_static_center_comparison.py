import sys
from pathlib import Path
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from static_center_comparison import prediction_centers, score_centers, paired_summary


def test_mode_localizes_without_changing_broad_and_is_equivariant():
    x=torch.tensor([[0.,0,0],[1,0,0],[2,0,0],[40,0,0],[41,0,0],[999,0,0]],dtype=torch.float64)
    mask=torch.tensor([True]*5+[False]); logits=torch.tensor([2.,3,2,-2,-2,float('-inf')])
    before=mask.clone()
    centers=prediction_centers(x,mask,logits)
    assert torch.equal(mask,before)
    assert centers['broad_mean'][0]>16
    assert centers['workspace8_spatial_mode_v1'][0]<2
    rot=torch.tensor([[0.,-1,0],[1,0,0],[0,0,1]],dtype=torch.float64)
    shift=torch.tensor([3.,-8,12])
    changed=prediction_centers(x@rot+shift,mask,logits)
    for k in centers: assert torch.allclose(changed[k],centers[k]@rot+shift)
    # Atom/residue order does not matter when the maximum is unique.
    perm=torch.tensor([4,3,2,1,0,5])
    swapped=prediction_centers(x[perm],mask[perm],logits[perm])
    for k in centers: assert torch.allclose(swapped[k],centers[k])


def test_exact_formula_and_extreme_logits():
    x=torch.arange(12,dtype=torch.float64).reshape(4,3)
    l=torch.tensor([-2.,1,3,4],dtype=torch.float64); mask=torch.ones(4,dtype=torch.bool)
    k=torch.exp(-(x[:,None]-x[None,:]).square().sum(-1)/128)
    w=l.sigmoid(); i=(k@w).argmax(); v=k[i]*w
    result=prediction_centers(x,mask,l)
    assert torch.allclose(result['workspace8_spatial_mode_v1'],(x*v[:,None]).sum(0)/v.sum())
    assert torch.isfinite(prediction_centers(x,mask,l-10000)['workspace8_spatial_mode_v1']).all()
    with pytest.raises(ValueError): prediction_centers(x,mask,torch.full((4,),float('-inf')))
    with pytest.raises(ValueError): prediction_centers(x,~mask,l)


def test_oracle_distance_is_vector_distance_and_targets_do_not_select_center():
    x=torch.tensor([[2.,0,0],[3,0,0]])
    centers=prediction_centers(x,torch.ones(2,dtype=torch.bool),torch.zeros(2))
    unchanged={k:v.clone() for k,v in centers.items()}
    a=score_centers(centers,torch.tensor([[0.,0,0]]),torch.tensor([-2.,0,0]))
    score_centers(centers,torch.tensor([[100.,100,100]]),torch.tensor([20.,20,20]))
    assert a['broad_mean']['oracle_center_a']==4.5
    for k in centers: assert torch.equal(centers[k],unchanged[k])


def test_paired_protection_and_strata_keep_failures_separate():
    def row(old,new,oracle):
        return {'status':'SUCCESS','metrics':{'center_comparison':{'broad_mean':{'centroid_a':old},
            'workspace8_spatial_mode_v1':{'centroid_a':new}},'broad':{'recall':1.},'oracle_gt8_center_a':oracle}}
    out=paired_summary([row(20,3,2),row(3,12,6),row(8,8,20),{'status':'FAILED'}])
    assert (out['n'],out['improved_n'],out['worsened_n'],out['unchanged_n'])==(3,1,1,1)
    assert out['thresholds']['4']=={'old_success_n':1,'new_success_n':1,'lost_n':1,'rescued_n':1}
    assert out['oracle_strata']['gt10']['n']==1


def test_real_workspace8_output():
    from scripts.check_static_v6c_workspace8_contract import _fixture,_small_trunk
    kwargs=_fixture(); kwargs['workspace8_stage']='B'
    with torch.no_grad(): out=_small_trunk().eval()(**kwargs)
    x=torch.zeros(len(out.broad_res_mask),3)
    centers=prediction_centers(x,out.broad_res_mask,out.workspace8_residue_logits)
    assert torch.equal(centers['broad_mean'],centers['workspace8_spatial_mode_v1'])
