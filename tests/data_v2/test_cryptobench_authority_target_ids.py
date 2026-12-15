import pytest

gemmi=pytest.importorskip('gemmi')
from multiflowdock.data_v2.experimental_pairs import normalize_authoritative_target_ids,parse_author_residue_id
from multiflowdock.coflowdock.apo2mol import read_residue_atom_table,build_apo_holo_residue_mapping_for_audit
from tools.audit_cryptobench_sifts_pairs import full_observed_pairs


def protein(path,numbers):
    st=gemmi.Structure();model=gemmi.Model('1');chain=gemmi.Chain('A')
    for i,n in enumerate(numbers):
        r=gemmi.Residue();r.name='ALA';r.seqid=gemmi.SeqId(n,' ')
        for name,x in [('N',0),('CA',1),('C',2),('O',3)]:
            a=gemmi.Atom();a.name=name;a.element=gemmi.Element(name[0]);a.pos=gemmi.Position(i*4+x,1,2)
            r.add_atom(a)
        chain.add_residue(r)
    model.add_chain(chain);st.add_model(model);st.write_pdb(str(path))


def test_target_only_ids_preserve_atoms_and_prevent_accidental_matches(tmp_path):
    ap=tmp_path/'apo.pdb';hp=tmp_path/'holo.pdb'
    protein(ap,range(1,26));protein(hp,range(2,28))
    original=ap.read_bytes();a=read_residue_atom_table(ap);h=read_residue_atom_table(hp)
    pairs=[(('A',i,'_'),('A',i+1,'_')) for i in range(1,26)]
    report=normalize_authoritative_target_ids(hp,a,h,pairs)
    assert ap.read_bytes()==original
    normalized=read_residue_atom_table(hp)
    mapping,meta=build_apo_holo_residue_mapping_for_audit(a,normalized)
    assert mapping=={ak:ak for ak,hk in pairs}
    assert meta['common_res_ratio']==1
    assert report['unmapped_target_n']==1
    for ak,hk in pairs:
        assert normalized[ak]['atoms']['CA'].tolist()==h[hk]['atoms']['CA'].tolist()
    assert ('A',9999,'_') in normalized


def test_low_coverage_duplicates_and_mutations_are_not_relaxed(tmp_path):
    ap=tmp_path/'apo.pdb';hp=tmp_path/'holo.pdb'
    protein(ap,range(1,31));protein(hp,range(1,31))
    a=read_residue_atom_table(ap);h=read_residue_atom_table(hp);before=hp.read_bytes()
    pairs=[(k,k) for k in list(a)[:20]]
    with pytest.raises(ValueError,match='PT_MAPPING_CONTRACT_NOT_MET'):
        normalize_authoritative_target_ids(hp,a,h,pairs)
    with pytest.raises(ValueError,match='NOT_INJECTIVE'):
        normalize_authoritative_target_ids(hp,a,h,pairs+[pairs[0]])
    h[list(h)[0]]['resname']='GLY'
    with pytest.raises(ValueError,match='IDENTITY_MISMATCH'):
        normalize_authoritative_target_ids(hp,a,h,[(k,k) for k in a])
    assert hp.read_bytes()==before


def test_full_sifts_pairs_are_identity_only_and_reject_ambiguity():
    a={('A','1'):{('P','8')},('A','2'):{('P','9')}}
    h={('B','10'):{('P','8')},('B','11'):{('P','9')}}
    ar={('A','1'):'ALA',('A','2'):'GLY'};hr={('B','10'):'ALA',('B','11'):'VAL'}
    assert full_observed_pairs(a,h,ar,hr,{'B':'A'})==[('A_1','B_10')]
    h[('B','12')]={('P','8')};hr[('B','12')]='ALA'
    with pytest.raises(ValueError,match='NOT_UNIQUE'):
        full_observed_pairs(a,h,ar,hr,{'B':'A'})


def test_insertion_codes_are_case_sensitive_and_not_lowercased():
    assert parse_author_residue_id('122A')==(122,'A')
    assert parse_author_residue_id('-2b')==(-2,'b')
    assert parse_author_residue_id('58')==(58,'_')
    with pytest.raises(ValueError):parse_author_residue_id('58AA')
