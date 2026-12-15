"""Pure CPU regression for assembly-aware TARGET chain mapping."""
import numpy as np
import pytest
from multiflowdock.coflowdock.apo2mol import (
    _build_apo_holo_residue_mapping, _build_apo_holo_residue_mapping_legacy,
)
from multiflowdock.coflowdock.assembly_mapping import fit_proper, require_resolved_mapping

def tables(symmetric=False):
    rng=np.random.default_rng(20261111)
    apo={};holo={};n=32
    names=["A","B","C"];perm={"A":"B","B":"C","C":"A"}
    for j,c in enumerate(names):
        if symmetric:
            local=np.stack((np.linspace(0,5,n),np.sin(np.arange(n)),np.cos(np.arange(n))),-1)
            angle=j*2*np.pi/3
            rot=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1.]])
            xyz=(local+np.array([15.,0,0]))@rot
        else:
            xyz=rng.normal(size=(n,3))*3+np.array([[0,0,0],[30,2,4],[9,25,-8]])[j]
        for i,x in enumerate(xyz,1):
            key=(c,i,"_")
            apo[key]=dict(resname="ALA",has_ca=True,ca=x.copy())
            holo[(perm[c],i,"_")]=dict(resname="ALA",has_ca=True,ca=x.copy()+[3,-7,9])
    return apo,holo

def test_unique_joint_geometry_repairs_same_name_lock():
    apo,holo=tables()
    old,_=_build_apo_holo_residue_mapping_legacy(apo,holo,list(apo))
    new,meta=_build_apo_holo_residue_mapping(apo,holo,list(apo))
    e=meta["assembly_mapping"]
    assert e["changed"] and e["best_found_fixed_RMSD_A"]<1e-10
    assert set(new)==set(old) and len(set(new.values()))==len(new)
    assert meta["chain_map"]=={"A":"B","B":"C","C":"A"}

def test_symmetric_equal_solutions_never_silently_choose_target():
    apo,holo=tables(symmetric=True)
    old,_=_build_apo_holo_residue_mapping_legacy(apo,holo,list(apo))
    new,meta=_build_apo_holo_residue_mapping(apo,holo,list(apo))
    # A coherent original mapping may already align a full symmetric assembly.
    assert new==old
    assert not meta["assembly_mapping"]["changed"]

def test_rigid_transform_and_order_preserve_physical_assignment():
    apo,holo=tables()
    first,_=_build_apo_holo_residue_mapping(apo,holo,list(apo))
    q,_=np.linalg.qr(np.random.default_rng(4).normal(size=(3,3)))
    if np.linalg.det(q)<0:q[:,0]*=-1
    for r in apo.values():r["ca"]=r["ca"]@q+[8,11,-20]
    second,_=_build_apo_holo_residue_mapping(dict(reversed(list(apo.items()))),holo,list(reversed(apo)))
    assert first==second

def test_single_chain_and_legacy_replay_unchanged():
    a,h=tables();a={k:v for k,v in a.items() if k[0]=="A"};h={k:v for k,v in h.items() if k[0]=="B"}
    old,meta=_build_apo_holo_residue_mapping_legacy(a,h,list(a))
    new,newmeta=_build_apo_holo_residue_mapping(a,h,list(a))
    assert new==old and newmeta["assembly_mapping"]["status"]=="SINGLE_CHAIN_UNCHANGED"
    assert _build_apo_holo_residue_mapping(a,h,list(a),mapping_protocol="legacy_v05")== (old,meta)

def test_no_unknown_mapping_protocol():
    a,h=tables()
    with pytest.raises(ValueError,match="UNKNOWN_APO_HOLO_MAPPING_PROTOCOL"):
        _build_apo_holo_residue_mapping(a,h,list(a),mapping_protocol="typo")

def test_correct_multichain_kept_without_fitting_motion_away():
    a,_=tables();h={k:dict(v,ca=v["ca"]+[2,-5,1]) for k,v in a.items()}
    old,_=_build_apo_holo_residue_mapping_legacy(a,h,list(a))
    new,meta=_build_apo_holo_residue_mapping(a,h,list(a))
    assert new==old and not meta["assembly_mapping"]["changed"]

def test_shared_transform_cannot_hide_mirror_geometry():
    x=np.random.default_rng(12).normal(size=(100,3))
    y=x.copy();y[:,0]*=-1
    score,r,_=fit_proper(x,y)
    assert np.linalg.det(r)>0 and score>.1

def test_unsafe_ambiguous_baseline_blocked_from_target_publication():
    a,h=tables(symmetric=True)
    # Preserve cyclic symmetry but make a reflected helical chain strongly
    # incompatible with the same proper rigid transform.
    for table in (a,h):
        for residue in table.values():residue['ca'][2]*=10.
    # A transposition is not a cyclic rigid assembly correspondence.
    rename={'A':'A','B':'C','C':'B'}
    h={(rename[k[0]],k[1],k[2]):v for k,v in h.items()}
    old,_=_build_apo_holo_residue_mapping_legacy(a,h,list(a))
    new,meta=_build_apo_holo_residue_mapping(a,h,list(a))
    assert new==old
    assert meta['assembly_mapping']['status']=='AMBIGUOUS_ASSEMBLY_ASSIGNMENT_REVIEW_REQUIRED'
    with pytest.raises(ValueError,match='ASSEMBLY_MAPPING_UNRESOLVED'):
        require_resolved_mapping(meta)

def test_insufficient_support_not_misrepresented_as_repaired():
    a,h=tables();a={k:v for k,v in a.items() if k[1]<5}
    old,_=_build_apo_holo_residue_mapping_legacy(a,h,list(a))
    new,meta=_build_apo_holo_residue_mapping(a,h,list(a))
    assert new==old and not meta['assembly_mapping']['changed']

