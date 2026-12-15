from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

from multiflowdock.apo_final_rescue import (
    identity_assemblies, rescue_native_mapping, refresh_site_screen,
    reference_context_matches, uniprot_candidates, REVIEW_METHOD,
)
from tools.summarize_experimental_apo_readiness import classify_candidate


def fixture():
    def residues(c,z):
        return [dict(key=[c,c,str(i),''],name='ALA',atoms={'CA':[x,y,z]})
                for i,(x,y) in enumerate([(0,0),(1,0),(0,1)])]
    holo = {'H':residues('H',0),'I':residues('I',2)}
    apo = {'A':residues('A',0),'B':residues('B',5)}
    rows=[]
    for h,a in [('H','A'),('I','B')]:
        rows.append(dict(selected_holo_author_chain_id=h,apo_label_chain_id=a,
            sequence_pocket_eligible=True,review_method=REVIEW_METHOD,
            comparison=dict(pocket_alignment_ambiguous=False,pocket_ca_alignment_rmsd_a=0,
                pocket_residue_mapping=[dict(holo_key=x['key'],apo_key=y['key'])
                                        for x,y in zip(holo[h],apo[a])],
                pocket_transform=dict(rotation=np.eye(3).tolist(),source_center=[0,0,0],
                                      destination_center=[0,0,0 if h=='H' else 3])),
            contact_chain_mapping=dict(status='UNRESOLVED'),
            component_screen=dict(component_review_required=True)))
    op={'id':'1',**{f'matrix[{i}][{j}]':str(int(i==j)) for i in (1,2,3) for j in (1,2,3)},
        **{f'vector[{i}]':'0' for i in (1,2,3)}}
    entry=dict(assembly_operators=[op],assemblies=[dict(id='1',details='author_defined_assembly')],
               assembly_generators=[dict(assembly_id='1',oper_expression='1',asym_id_list='A,B')])
    return rows,holo,apo,entry


def test_native_motion_not_automatic_mapping_failure():
    rows,holo,apo,entry=fixture()
    before=deepcopy(apo)
    rescue_native_mapping(rows,holo,apo,entry)
    assert rows[0]['contact_chain_mapping']['chain_mapping']=={'H':'A','I':'B'}
    assert rows[0]['contact_chain_mapping']['assembly_ids']==['1']
    assert apo==before  # No superposition or stitching to create an apo.


def test_no_fake_assembly_or_distant_identical_chain():
    for fault in ['no_assembly','nonidentity','far_chain','quality_failed']:
        rows,holo,apo,entry=fixture()
        if fault=='no_assembly': entry['assemblies']=[]
        if fault=='nonidentity': entry['assembly_operators'][0]['vector[1]']='30'
        if fault=='far_chain':
            for r in apo['B']: r['atoms']['CA'][0]+=30
        if fault=='quality_failed': rows[1]['sequence_pocket_eligible']=False
        rescue_native_mapping(rows,holo,apo,entry)
        assert rows[0]['contact_chain_mapping']['status']=='UNRESOLVED',fault


def test_single_chain_motion_uses_native_pocket_and_keeps_external_polymer(monkeypatch):
    rows,holo,apo,entry=fixture()
    rows=rows[:1]
    rows[0]['comparison'].update(pocket_ca_alignment_rmsd_a=4,
        mapped_pocket_occupancy={'status':'MAPPED_POCKET_NONPOLYMER_EMPTY','hits':[]})
    rescue_native_mapping(rows,{'H':holo['H']},{'A':apo['A']},entry)
    assert rows[0]['contact_chain_mapping']['mapped_site_only']
    monkeypatch.setattr('multiflowdock.apo_final_rescue._reference_components',lambda h:[])
    atoms=[]
    for r in apo['A']:
        x,y,z=r['atoms']['CA']
        atoms.append(dict(label_chain='A',auth_chain='A',auth_seq_id=r['key'][2],ins_code='',
                          comp_id='ALA',is_polymer=True,is_protein=True,element='C',x=x,y=y,z=z))
    refresh_site_screen(rows,atoms,{'chains':{'H':holo['H']}})
    assert classify_candidate(rows[0])=='READY_NATIVE_SITE_CONTEXT'
    atoms.append(dict(atoms[0],label_chain='DNA',auth_chain='D',is_protein=False,comp_id='DT'))
    refresh_site_screen(rows,atoms,{'chains':{'H':holo['H']}})
    assert not classify_candidate(rows[0]).startswith('READY_')


def test_context_match_allows_atom_label_permutation_not_free_fit():
    def atom(n,e,xyz):
        return dict(atom_name=n,element=e,label_chain='X',auth_chain='A',auth_seq_id='9',
                    ins_code='',comp_id='F3S',is_polymer=False,x=xyz[0],y=xyz[1],z=xyz[2])
    atoms=[atom('FE2','FE',[0,0,0]),atom('FE1','FE',[3,0,0]),atom('S','S',[0,3,0])]
    ref=[('F3S','H','1',{'FE1':np.array([0,0,0]),'FE2':np.array([3,0,0]),'S':np.array([0,3,0])},
          {'FE1':'FE','FE2':'FE','S':'S'})]
    transforms=[dict(rotation=np.eye(3).tolist(),source_center=[0,0,0],destination_center=[0,0,0])]
    assert reference_context_matches(atoms,ref,transforms)
    for a in atoms: a['x']+=20
    assert not reference_context_matches(atoms,ref,transforms)


def test_sifts_only_contact_accessions_unseen_entries_and_budget():
    def get(url):
        if 'uniprot/' in url:
            return {'1abc':{'UniProt':{'P1':{'mappings':[{'chain_id':'A'}]},
                                       'P2':{'mappings':[{'chain_id':'B'}]}}}}
        assert url.endswith('/P1')
        return {'P1':[dict(pdb_id=p) for p in ['1abc','2abc','3abc','3abc','4abc','5abc']]}
    entries,evidence=uniprot_candidates('1abc',{'A'},{'2abc'},limit=2,get_json=get)
    assert entries==['3abc','4abc']
    assert evidence['source']=='PDBe_SIFTS_UniProt'


def test_context_tier_is_not_strict_empty():
    row=dict(sequence_pocket_eligible=True,review_method=REVIEW_METHOD,
        contact_chain_mapping={'status':'COMPLETE','assembly_ids':['1']},
        component_screen={'component_review_required':False})
    assert classify_candidate(row)=='READY_NATIVE_SITE_CONTEXT'


def test_unicode_gz_cif_read(tmp_path):
    import gzip
    from multiflowdock.experimental_apo_validation import read_cif_document
    folder=tmp_path/'中文结构';folder.mkdir()
    path=folder/'1abc.cif.gz'
    with gzip.open(path,'wt',encoding='utf-8') as handle:
        handle.write('data_1abc\n_entry.id 1abc\n')
    assert read_cif_document(path).sole_block().find_value('_entry.id')=='1abc'


def test_new_mapping_never_falls_back_to_stale_mapped_empty():
    row=dict(sequence_pocket_eligible=True,review_method=REVIEW_METHOD,
        contact_chain_mapping={'status':'COMPLETE'},quality={'alignment_ambiguous':False},
        comparison={'mapped_pocket_occupancy':{'status':'MAPPED_POCKET_NONPOLYMER_EMPTY','hits':[]}},
        component_screen={'component_review_required':True,'nearby_component_ids':['ATP'],
                          'nearby_component_categories':{'ORGANIC_OR_OTHER_COMPONENT_REVIEW':['ATP']}})
    assert classify_candidate(row)=='REVIEW_ORGANIC_OR_OVERLAPPING_COMPONENT'


def test_final_release_keeps_old_rows_and_requires_new_export(tmp_path):
    old,run,out=tmp_path/'old',tmp_path/'run',tmp_path/'out'
    old.mkdir();run.mkdir()
    frozen=dict(target_pdb_id='1abc',candidate_id='frozen',admission_policy='old',apo_path='old-server-path')
    (old/'accepted_pairs.jsonl').write_text(json.dumps(frozen)+'\n')
    targets=tmp_path/'targets.txt';targets.write_text('1abc\n2abc\n')
    row=dict(target_pdb_id='2abc',candidate_id='new',sequence_pocket_eligible=True,
             component_screen=dict(component_review_required=False))
    (run/'target_results.jsonl').write_text(json.dumps(dict(target_pdb_id='2abc',selected=row))+'\n')
    script=Path(__file__).resolve().parents[2]/'tools/finalize_experimental_apo_pairs.py'
    subprocess.run([sys.executable,str(script),'--dataset','fixture','--target-list',str(targets),
        '--preserve-release',str(old),'--result-dir',str(run),'--require-new-export',
        '--output-dir',str(out)],check=True,capture_output=True)
    assert json.loads((out/'accepted_pairs.jsonl').read_text())==frozen
    remaining=json.loads((out/'unresolved_targets.jsonl').read_text())
    assert remaining['target_pdb_id']=='2abc' and remaining['reviewed_candidate_n']==1
    assert remaining['release_state']=='REVIEW_REQUIRED'
