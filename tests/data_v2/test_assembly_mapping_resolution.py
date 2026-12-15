"""Regression for direct target gaps and full-heavy symmetry certification."""
import copy
import numpy as np

from multiflowdock.coflowdock.apo2mol import _build_apo_holo_residue_mapping
from multiflowdock.coflowdock.assembly_mapping import certify_exact_assembly_equivalence
from test_assembly_mapping_geometry import tables


def full_symmetric_tables():
    apo, holo = {}, {}
    for j, chain in enumerate("ABC"):
        theta = j * 2*np.pi/3
        rotation = np.array([[np.cos(theta),-np.sin(theta),0],
                             [np.sin(theta),np.cos(theta),0],[0,0,1.]])
        for n in range(1,6):
            local = np.array([10+n,.3*n,n*n*.1])
            atoms = {name:(local+delta)@rotation for name,delta in
                [("N",[0,0,0]),("CA",[.5,.8,0]),("C",[1.2,0,.3]),("O",[1.2,-.8,.3])]}
            row = dict(resname="GLY",resname_raw="GLY",atoms=atoms,
                elements={name:name[0] for name in atoms},ca=atoms["CA"],has_ca=True)
            apo[chain,n,"_"] = row
            holo[chain,n,"_"] = copy.deepcopy(row)
    maps=[dict(zip("ABC",target)) for target in ["ABC","BCA","CAB"]]
    residues=[{k:(cm[k[0]],k[1],k[2]) for k in apo} for cm in maps]
    return apo,holo,maps,residues


def test_exact_symmetry_requires_and_preserves_full_atom_inventory():
    a,h,cm,rm=full_symmetric_tables()
    proof=certify_exact_assembly_equivalence(a,h,cm,rm)
    assert proof["status"]=="EXACT_FULL_SELECTED_HEAVY_ASSEMBLY_EQUIVALENCE"
    assert proof["full_selected_heavy_n"]==60
    assert max(x["apo"]["max_A"] for x in proof["alternatives"])<1e-10


def test_ca_tie_with_changed_sidechain_or_input_is_not_exact():
    a,h,cm,rm=full_symmetric_tables()
    a["A",2,"_"]["atoms"]["O"][0]+=.018
    proof=certify_exact_assembly_equivalence(a,h,cm,rm)
    assert proof["status"]=="EXACT_EQUIVALENCE_NOT_ESTABLISHED"
    assert proof["reason"]=="NONEXACT_FULL_HEAVY_SELF_SYMMETRY"


def test_different_candidate_observation_masks_cannot_be_symmetry():
    a,h,cm,rm=full_symmetric_tables()
    del h["A",2,"_"]["atoms"]["O"]
    del h["A",2,"_"]["elements"]["O"]
    proof=certify_exact_assembly_equivalence(a,h,cm,rm)
    assert proof["status"]=="EXACT_EQUIVALENCE_NOT_ESTABLISHED"


def test_direct_mapping_recovers_composed_gap_without_inventing_reference():
    a,h=tables()
    names="ACDEFGHIKLMNPQRSTVWY"
    three=["ALA","CYS","ASP","GLU","PHE","GLY","HIS","ILE","LYS","LEU",
           "MET","ASN","PRO","GLN","ARG","SER","THR","VAL","TRP","TYR"]
    for table in (a,h):
        for k,r in table.items():
            r['resname']=three[(k[1]-1)%len(names)]
            r['resname_raw']=r['resname']
    # True A->B has a real missing reference at position 10. True B->C must
    # still supervise its position 10, even though old apoA->apoB composition
    # passed through the incomplete legacy slot B.
    del h['B',10,'_']
    mapping,meta=_build_apo_holo_residue_mapping(a,h,list(a))
    evidence=meta['assembly_mapping']
    assert evidence['changed']
    assert mapping['B',10,'_']==('C',10,'_')
    assert ('A',10,'_') not in mapping
    assert evidence['documented_reference_mask_changes']==[
        dict(apo_key=['A',10,'_'],old_holo_key=['A',10,'_'],assigned_holo_key=['B',10,'_'],
             apo_component='LEU',target_component=None,reason='TARGET_REFERENCE_CA_UNOBSERVED')]
    assert len(mapping)==len(a)-1


def test_explicit_v1_replay_retains_no_mask_loss_contract():
    a,h=tables()
    _,meta=_build_apo_holo_residue_mapping(a,h,list(a),mapping_protocol='assembly_geometry_v1')
    assert meta['assembly_mapping']['protocol']=='coflowdock-sequence-gated-assembly-mapping-v1'
