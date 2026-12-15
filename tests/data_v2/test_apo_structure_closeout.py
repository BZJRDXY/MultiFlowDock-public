import json
from copy import deepcopy
from pathlib import Path
from urllib.error import HTTPError
import numpy as np
import pytest
import gemmi
import subprocess
import sys
import shutil
from multiflowdock.apo_reference_frame import align_raw_reference
from multiflowdock.apo_final_rescue import uniprot_candidates
from multiflowdock.apo_pair_export import verify_pair, validate_mapping
from tools.closeout_experimental_apo_dataset import repair_reasons, materialize, isolated_export
from tools.refine_experimental_apo_results import export_selected_pair, val


def protein(chain='A', offset=0, transform=None):
    structure = gemmi.Structure(); model = gemmi.Model('1'); c = gemmi.Chain(chain)
    for i, name in enumerate(['ALA','GLY','SER','THR','VAL','LEU','ASP','GLU','ARG','LYS','PHE','TYR']):
        r = gemmi.Residue(); r.name=name; r.seqid=gemmi.SeqId(i+1+offset,' '); r.subchain=chain
        a=gemmi.Atom(); a.name='CA'; a.element=gemmi.Element('C')
        xyz=np.array([i*1.2, np.sin(i)*2, np.cos(i)*2])
        if transform:xyz=xyz@transform[0]+transform[1]
        a.pos=gemmi.Position(*xyz); r.add_atom(a); c.add_residue(r)
    model.add_chain(c); structure.add_model(model)
    return structure


def add_ligand(structure, xyz):
    r=gemmi.Residue();r.name='LIG';r.seqid=gemmi.SeqId(501,' ')
    a=gemmi.Atom();a.name='C1';a.element=gemmi.Element('C');a.pos=gemmi.Position(*xyz);r.add_atom(a)
    structure[0][0].add_residue(r)


def test_frame_renaming_numbering_and_global_rotation():
    rot=np.array([[0,-1,0],[1,0,0],[0,0,1.]])
    shift=np.array([12,40,-8])
    original=protein(); raw=protein('JJJ',offset=70,transform=(rot,shift))
    xyz=np.array([[3.,1.,4.]])
    add_ligand(raw,xyz[0]@rot+shift)
    before=raw[0][0][0][0].pos.x
    resolved,evidence=align_raw_reference(original[0],raw[0],xyz)
    assert evidence['status']=='CONFIRMED' and evidence['chain_mapping']=={'A':'JJJ'}
    assert raw[0][0][0][0].pos.x==before
    assert resolved[0][-1][0].pos.dist(gemmi.Position(*xyz[0]))<1e-6


def test_frame_wrong_ligand_or_changed_protein_not_repaired():
    original=protein();raw=protein('B');add_ligand(raw,[40,40,40])
    assert align_raw_reference(original[0],raw[0],[[3,1,4]])[0] is None
    raw=protein('B');add_ligand(raw,[3,1,4]);raw[0][0][3][0].pos.x+=1
    assert align_raw_reference(original[0],raw[0],[[3,1,4]])[0] is None


def test_partial_accession_failure_keeps_valid_hits():
    def get(url):
        if '/uniprot/' in url:return {'1abc':{'UniProt':{p:{'mappings':[{'chain_id':'A'}]} for p in ['P1','P2']}}}
        if url.endswith('P1'):raise HTTPError(url,404,'not found',{},None)
        return {'P2':[{'pdb_id':'2abc'}]}
    entries,evidence=uniprot_candidates('1abc',{'A'},set(),get_json=get,tolerate_accession_errors=True)
    assert entries==['2abc'] and evidence['queries'][0]['error']


def test_target_mapping_404_rcsb_requires_contact_identity():
    def get(url):
        if '/uniprot/' in url:raise HTTPError(url,404,'not found',{},None)
        if '/entry/' in url:return {'rcsb_entry_container_identifiers':{'polymer_entity_ids':['1','2']}}
        if '/polymer_entity/' in url:
            return {'rcsb_polymer_entity_container_identifiers':{
                'auth_asym_ids':['A' if url.endswith('/1') else 'B'], 'asym_ids':[],
                'reference_sequence_identifiers':[{'database_name':'UniProt','database_accession':'P1' if url.endswith('/1') else 'P2'}]}}
        assert url.endswith('P1');return {'P1':[{'pdb_id':'2abc'}]}
    entries,e=uniprot_candidates('1abc',{'A'},set(),get_json=get,tolerate_accession_errors=True)
    assert entries==['2abc'] and e['mapping_issues']==['PDBe_TARGET_MAPPING_404']


def export_fixture(tmp_path):
    from rdkit import Chem
    holo=protein();hp=tmp_path/'holo.pdb';holo.write_pdb(str(hp))
    apo=protein('B');ap=tmp_path/'apo.cif';apo.make_mmcif_document().write_file(str(ap))
    ligand=tmp_path/'ligand.sdf';mol=Chem.MolFromSmiles('C');conf=Chem.Conformer(1);conf.SetAtomPosition(0,(3,1,4));mol.AddConformer(conf)
    ligand.write_text(Chem.MolToMolBlock(mol)+'\n$$$$\n',encoding='utf-8')
    h=val.load_holo_files(hp,ligand)
    r=dict(candidate_id='1abc:2abc:B:A',target_pdb_id='1abc',apo_pdb_id='2abc',apo_path=str(ap),
           selected_holo_author_chain_id='A',apo_label_chain_id='B',
           contact_chain_mapping={'status':'COMPLETE','chain_mapping':{'A':'B'}})
    return h,r


def test_export_readback_and_tamper_detection(tmp_path):
    h,r=export_fixture(tmp_path);sample=Path(export_selected_pair(tmp_path,r,h))
    assert verify_pair(sample,r,h)['apo_protein.cif']==12
    s=val.read_coordinate_structure(sample/'apo_protein.cif');s[0][0][0][0].pos.x+=1
    s.make_mmcif_document().write_file(str(sample/'apo_protein.cif'))
    with pytest.raises(ValueError,match='COORDINATE_CHANGED'):verify_pair(sample,r,h)


def test_mapping_missing_or_missing_contact_chain_rejected(tmp_path):
    h,r=export_fixture(tmp_path)
    bad=deepcopy(r);bad.pop('contact_chain_mapping')
    with pytest.raises(ValueError,match='MAPPING'):validate_mapping(bad,h)
    h['chains']['C']=deepcopy(h['chains']['A'])
    with pytest.raises(ValueError,match='MAPPING'):validate_mapping(r,h)


def test_export_worker_reuses_verified_pair_and_resume(tmp_path):
    h,r=export_fixture(tmp_path);r['sample_dir']=export_selected_pair(tmp_path,r,h)
    out=tmp_path/'published';out.mkdir()
    job=dict(dataset='pdbbind',selected=r,holo_protein=h['protein_path'],holo_ligand=h['ligand_path'],
             destination=str(out/'samples'/'1abc'))
    first=isolated_export(job,out,60)
    assert first['state']=='EXPORTED' and first['reused']
    second=isolated_export(job,out,60)
    assert second['state']=='EXPORTED'
    assert verify_pair(second['sample_dir'],r,h)


def test_locked_candidate_never_replaced_by_alternative(tmp_path,monkeypatch):
    h,r=export_fixture(tmp_path)
    monkeypatch.setattr('tools.expand_experimental_apo_candidates.review_entry',
                        lambda *a,**kw:[dict(r,candidate_id='other')])
    with pytest.raises(ValueError,match='LOCKED_CANDIDATE_NOT_PRESENT'):
        materialize(dict(dataset='pdbbind',selected=r,holo_protein=h['protein_path'],holo_ligand=h['ligand_path'],
                        destination=str(tmp_path/'not_created'),work_dir=str(tmp_path)))
    assert not (tmp_path/'not_created').exists()


def test_focused_scope_does_not_include_generic_review():
    assert not repair_reasons({'state':'PROVISIONAL_REVIEW'})
    assert repair_reasons({'issues':['RAW_REFERENCE_FRAME_NOT_CONFIRMED','SIFTS_RETRIEVAL:404']})==['reference_frame','identity_query']


def test_complete_cli_preserves_selection_exports_and_packages(tmp_path):
    h,r=export_fixture(tmp_path);r['sample_dir']=export_selected_pair(tmp_path,r,h)
    base=tmp_path/'server';root=base/'datasets/raw/test/PDBbind_2020_timesplit/experimental_apo_holo'
    release=root/'experimental_apo_final_1';previous=root/'final_rescue_1'
    release.mkdir(parents=True);previous.mkdir()
    def jsonl(path,rows):path.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    jsonl(release/'accepted_pairs.jsonl',[r])
    unsolved=dict(target_pdb_id='3abc',release_state='REVIEW_REQUIRED',issues=['old reason'])
    jsonl(release/'unresolved_targets.jsonl',[unsolved])
    jsonl(previous/'target_results.jsonl',[])
    (base/'datasets/raw/pdbbind2020_timesplit_test_ids.txt').write_text('1abc\n3abc\n')
    sample=base/'datasets/raw/PDBbind_v2020/1abc';sample.mkdir(parents=True)
    shutil.copy2(h['protein_path'],sample/'1abc_protein.pdb')
    shutil.copy2(h['ligand_path'],sample/'1abc_ligand.sdf')
    script=Path(__file__).resolve().parents[2]/'tools/closeout_experimental_apo_dataset.py'
    cmd=[sys.executable,str(script),'--base',str(base),'--dataset','pdbbind','--source-stamp','1','--stamp','2','--workers','1','--timeout','60']
    subprocess.run(cmd,check=True,capture_output=True)
    output=root/'structure_closeout_2'
    summary=json.loads((output/'summary.json').read_text())
    assert summary['exported_verified_n']==1 and summary['focused_repair_n']==0
    assert json.loads((output/'selection/accepted_pairs.jsonl').read_text())==r
    assert json.loads((output/'selection/unresolved_targets.jsonl').read_text())==unsolved
    assert json.loads((output/'selection/summary.json').read_text())['states']['REVIEW_REQUIRED']==1
    assert list((base/'outputs').glob('*evidence.tar.gz'))
    subprocess.run(cmd+['--resume'],check=True,capture_output=True)
    assert json.loads((output/'summary.json').read_text())['exported_verified_n']==1
