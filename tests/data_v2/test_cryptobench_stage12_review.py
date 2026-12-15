from types import SimpleNamespace

import numpy as np
import pytest

gemmi=pytest.importorskip('gemmi')
from tools.audit_cryptobench_remaining import identity_assembly_coverage
from tools.audit_cryptobench_sifts_pairs import unique_assignment
from tools.prepare_cryptobench_pt_smoke import ligand_instance


def test_sifts_pairs_do_not_assume_official_list_order():
    row=dict(apo_pocket_selection=['A_1','B_2'],holo_pocket_selection=['Y_2','X_1'])
    a={('A','1'):{('P1','10')},('B','2'):{('P2','20')}}
    h={('X','1'):{('P1','10')},('Y','2'):{('P2','20')}}
    solution=unique_assignment(row,a,h,{('A','1'):'ALA',('B','2'):'GLY'},
                                {('X','1'):'ALA',('Y','2'):'GLY'})
    assert solution['chain_mapping']=={'X':'A','Y':'B'}
    assert set(solution['pairs'])=={('A_1','X_1'),('B_2','Y_2')}


def test_sifts_does_not_mask_mutation_or_choose_homomer_arbitrarily():
    row=dict(apo_pocket_selection=['A_1'],holo_pocket_selection=['X_1'])
    with pytest.raises(ValueError,match='NOT_UNIQUE:0'):
        unique_assignment(row,{('A','1'):{('P','1')}},{('X','1'):{('P','1')}},
                          {('A','1'):'ALA'},{('X','1'):'GLY'})
    row=dict(apo_pocket_selection=['A_1','B_1'],holo_pocket_selection=['X_1','Y_1'])
    with pytest.raises(ValueError,match='NOT_UNIQUE:2'):
        unique_assignment(row,{(c,'1'):{('P','1')} for c in 'AB'},
                          {(c,'1'):{('P','1')} for c in 'XY'},
                          {(c,'1'):'ALA' for c in 'AB'}, {(c,'1'):'ALA' for c in 'XY'})


def test_assembly_union_never_combines_distinct_assemblies():
    def gen(chain,identity=True):
        transform=SimpleNamespace(mat=np.eye(3),vec=[0,0,0] if identity else [1,0,0])
        return SimpleNamespace(chains=[chain],subchains=[],operators=[SimpleNamespace(transform=transform)])
    class Structure:
        assemblies=[]
        def __len__(self):return 1
        def __getitem__(self,key):return []
    st=Structure()
    st.assemblies=[SimpleNamespace(name='one',generators=[gen('A')]),SimpleNamespace(name='two',generators=[gen('B')])]
    assert identity_assembly_coverage(st,{'A','B'})['per_assembly']==[]
    st.assemblies=[SimpleNamespace(name='one',generators=[gen('A'),gen('B')])]
    result=identity_assembly_coverage(st,{'A','B'})
    assert result['per_generator']==[] and result['per_assembly']==['one']
    st.assemblies=[SimpleNamespace(name='one',generators=[gen('A'),gen('B',False)])]
    assert identity_assembly_coverage(st,{'A','B'})['per_assembly']==[]


def test_altloc_override_is_deposited_and_does_not_change_default():
    st=gemmi.Structure();model=gemmi.Model('1');chain=gemmi.Chain('L')
    residue=gemmi.Residue();residue.name='TEST';residue.seqid=gemmi.SeqId('1')
    for alt,occupancy,x in [('A',0.8,1.0),('B',0.2,2.0)]:
        atom=gemmi.Atom();atom.name='C1';atom.element=gemmi.Element('C');atom.altloc=alt
        atom.occ=occupancy;atom.pos=gemmi.Position(x,0,0);residue.add_atom(atom)
    chain.add_residue(residue);model.add_chain(chain);st.add_model(model)
    row=dict(ligand_chain='L',ligand='TEST',ligand_index='1',holo_chain='P')
    assert ligand_instance(st,row)[2]=='A'
    assert ligand_instance(st,row,forced_altloc='B')[1][0,0]==2.0
    with pytest.raises(ValueError,match='NOT_DEPOSITED'):ligand_instance(st,row,forced_altloc='C')
