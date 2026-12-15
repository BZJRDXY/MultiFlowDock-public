from types import SimpleNamespace
import json
import pytest
import torch
from scripts.evaluate_static_trunk_dynamic_init import distance_metrics, aligned_logits, mask_metrics
from scripts.merge_static_trunk_eval_results import summarize, merge
from multiflowdock.dynamic_v2.local_selection import select_local_residues


def test_distance_uses_edges_and_validity():
    endpoint=SimpleNamespace(ligand_pos=torch.tensor([[0.,0,0],[50.,0,0]]),
        residue_pos=torch.tensor([[2.,0,0],[4.,0,0]]),
        ligand_valid=torch.tensor([True,False]),residue_valid=torch.tensor([True,True]))
    logits=torch.tensor([[-100.,100.],[100.,-100.],[100.,-100.]])
    out=distance_metrics(logits,torch.tensor([0,0,1]),torch.tensor([1,0,0]),endpoint,torch.tensor([2.,4.]))
    assert out['pair_n']==2
    assert out['mae_a']==pytest.approx(0.)
    shuffled=aligned_logits(logits,torch.tensor([0,0,1]),torch.tensor([1,0,0]),torch.tensor([0,0]),torch.tensor([0,1]),2)
    assert torch.equal(shuffled,logits[torch.tensor([1,0])])


def test_mask_excludes_unknown():
    out=mask_metrics(torch.tensor([True,True,True]),torch.tensor([True,False,False]),torch.tensor([True,True,False]))
    assert out['recall']==1 and out['precision']==.5 and out['unknown_selected']==1


def test_local_selection_includes_whole_residue_without_cross_batch():
    batch={'prot_atom_res_index':torch.tensor([0,1,1,2]),'prot_atom_batch':torch.tensor([0,0,0,1]),'lig_batch':torch.tensor([0,1])}
    state=SimpleNamespace(t=torch.zeros(2),lig_atom_pos=torch.tensor([[0.,0,0],[100.,0,0]]),
        prot_atom_pos=torch.tensor([[50.,0,0],[1.,0,0],[30.,0,0],[0.,0,0]]))
    actual=select_local_residues(batch,state,torch.tensor([True,False,False]),12.)
    assert actual.tolist()==[True,True,False]


def test_failures_counted():
    out=summarize([{'status':'FAILED','failure_stage':'LOAD'}]*3)
    assert out['expected_n']==3 and out['failure_stages']=={'LOAD':3}


def test_merge_missing_keeps_denominator(tmp_path):
    root=tmp_path/'root'; root.mkdir()
    (root/'root_manifest.json').write_text(json.dumps({'samples':[{'sample_uid':'u','raw_sample_id':'s'}]}))
    out=merge(tmp_path,{'total':1,'sources':[{'source':'pdb','root':str(root),'count':1}]})
    assert out['expected_n']==1 and out['failed_n']==1 and not out['complete']


def test_publish_unpublished_source_reuses_and_validates(tmp_path,monkeypatch):
    import os
    from pathlib import Path
    if os.name == 'nt':
        import _winapi
        monkeypatch.setattr(Path,'symlink_to',lambda self,target,**kw: _winapi.CreateJunction(str(target),str(self)))
    from tests.data_v2.test_loader_contract import _build_minimal_pt_root
    from multiflowdock.data_v2 import loader as lm
    from tools.publish_successful_pt_subset import publish_source
    root,_=_build_minimal_pt_root(tmp_path)
    monkeypatch.setattr(lm,'validate_torsion_v2_payload',lambda *a,**k:None)
    report=json.loads((root/'root_manifest.json').read_text())
    aid=tmp_path/'aid'; aid.mkdir()
    (aid/'root_manifest.json').write_text(json.dumps({'root_build_uid':report['aidocking_root_build_uid']}))
    report['aidocking_root']=str(aid)
    report['failures']=[{'raw_sample_id':'failed'}]; report['n_failed']=1
    (root/'build_report.json').write_text(json.dumps(report))
    (root/'root_manifest.json').unlink()
    dest=tmp_path/'published'
    first=publish_source(root,dest)
    assert first['count']==1 and not (root/'root_manifest.json').exists()
    assert (dest/'samples/sample1').resolve()==(root/'samples/sample1').resolve()
    assert publish_source(root,dest)==first


def test_publish_source_relocates_missing_aidocking_root_by_bound_name(tmp_path, monkeypatch):
    import os
    from pathlib import Path
    if os.name == 'nt':
        import _winapi
        monkeypatch.setattr(Path,'symlink_to',lambda self,target,**kw: _winapi.CreateJunction(str(target),str(self)))
    from tests.data_v2.test_loader_contract import _build_minimal_pt_root
    from multiflowdock.data_v2 import loader as lm
    from tools.publish_successful_pt_subset import publish_source
    root,_=_build_minimal_pt_root(tmp_path)
    monkeypatch.setattr(lm,'validate_torsion_v2_payload',lambda *a,**k:None)
    report=json.loads((root/'root_manifest.json').read_text())
    relocated=tmp_path/'aidocking'/'dataset-build'/'aidocking_v2'; relocated.mkdir(parents=True)
    (relocated/'root_manifest.json').write_text(json.dumps({'root_build_uid':report['aidocking_root_build_uid']}))
    report['aidocking_root']='/missing/old/server/dataset-build/aidocking_v2'
    (root/'build_report.json').write_text(json.dumps(report))
    (root/'root_manifest.json').unlink()
    result=publish_source(root,tmp_path/'published',aidocking_base=tmp_path/'aidocking')
    assert result['count']==1


def test_real_trunk_state_loading_and_forward():
    from scripts.check_static_v6c_workspace8_contract import _small_trunk,_fixture
    from scripts.evaluate_static_trunk_dynamic_init import materialize_state
    kwargs=_fixture(); kwargs['workspace8_stage']='FRONT'
    source=_small_trunk().eval()
    with torch.no_grad(): expected=source(**kwargs)
    clone=_small_trunk().eval()
    materialize_state(clone,source.state_dict(),kwargs,torch.device('cpu'))
    with torch.no_grad(): actual=clone(**kwargs)
    assert torch.allclose(expected.global_distance_logits,actual.global_distance_logits)
    assert torch.equal(expected.broad_res_mask,actual.broad_res_mask)


def test_score_wiring_and_real_dynamic_initialization(monkeypatch):
    import scripts.evaluate_static_trunk_dynamic_init as ev
    from tests.dynamic_v2.test_state_contract import _fixture
    fixture=_fixture()
    batch,targets=fixture[:2]
    targets['target_prot_atom_pos_holo_aligned']=batch['prot_atom_pos_apo'].clone()
    targets['target_prot_atom_valid']=torch.ones(6,dtype=torch.bool)
    li=torch.arange(4).repeat_interleave(2); ri=torch.arange(2).repeat(4)
    output=SimpleNamespace(broad_res_mask=torch.ones(2,dtype=torch.bool),
        edge_lig_index=li,edge_res_index=ri,global_route_logits_res=torch.zeros(2),
        global_distance_bin_centers=torch.tensor([2.,4.]),workspace8_stage='B',
        pairformer_stats={},global_distogram_stats={},recycle_stats={})
    for prefix in ('global','pairformer','final_broad'):
        setattr(output,prefix+'_distance_logits',torch.zeros(8,2))
        setattr(output,prefix+'_edge_lig_index',li)
        setattr(output,prefix+'_edge_res_index',ri)
    output.selected_global_distance_logits=torch.zeros(8,2)
    for name in ('atomwise','route_quota','workspace8','workspace8_residue_anchor',
                 'workspace8_ligand_anchor','workspace8_core','workspace8_boundary'):
        setattr(output,'selected_pair_'+name+'_mask',None)
    endpoint=SimpleNamespace(valid=True,ligand_pos=targets['target_lig_atom_pos_holo_apo'],
        ligand_valid=torch.ones(4,dtype=torch.bool),residue_pos=batch['prot_res_pos'],
        residue_valid=torch.ones(2,dtype=torch.bool))
    monkeypatch.setattr(ev,'collate_strict_pt_v2',lambda x:SimpleNamespace(inputs=batch,targets=targets))
    monkeypatch.setattr(ev,'frozen_item',lambda x:x)
    monkeypatch.setattr(ev,'prepare_batch',lambda *a:None)
    monkeypatch.setattr(ev,'build_static_endpoint_labels',lambda *a,**kw:endpoint)
    result=ev.score(output,None,torch.device('cpu'),17,2,12.)
    assert len(result['q0_geometry'])==2
    assert result['sparse_ligand_atom_coverage']==1
    assert result['distance']['global']['pair_n']==8
    from scripts.static_center_comparison import prediction_centers
    predicted=prediction_centers(batch['prot_res_pos'],output.broad_res_mask,torch.zeros(2))
    compared=ev.score(output,None,torch.device('cpu'),17,2,12.,predicted)
    assert compared['center_comparison']['broad_mean']['centroid_a']==pytest.approx(result['center_to_centroid_a'],abs=1e-5)
    assert compared['q0_geometry']==result['q0_geometry']


def test_capture_actual_output_without_targets():
    from scripts.diagnose_static_trunk_init_cases import prediction_payload
    from scripts.check_static_v6c_workspace8_contract import _small_trunk,_fixture
    kwargs=_fixture(); kwargs['workspace8_stage']='B'
    with torch.no_grad(): output=_small_trunk().eval()(**kwargs)
    sample=SimpleNamespace(artifacts={'input_graph':{'prot_res_pos':torch.zeros(12,3),
        'prot_res_ids':[str(i) for i in range(12)]}})
    payload=prediction_payload(output,sample)
    assert torch.equal(payload['broad_res_mask'],output.broad_res_mask)
    assert payload['global_distance_logits'].shape[0]==payload['global_edge_res_index'].numel()
    assert not any(k.startswith('target_') for k in payload)


def test_capture_structure_source_follows_producer(tmp_path):
    from scripts.diagnose_static_trunk_init_cases import collect_structures
    root=tmp_path/'cache'; root.mkdir()
    src=tmp_path/'export';src.mkdir()
    for name in ('apo_protein.cif','holo_protein.cif','holo_ligand.sdf','pair.json'):
        (src/name).write_text('source')
    listing=tmp_path/'sources.jsonl'
    listing.write_text(json.dumps({'target_pdb_id':'6dql','sample_dir':str(src)})+'\n')
    (root/'full_build_summary.json').write_text(json.dumps({'source_samples':str(listing)}))
    collect_structures(root/'pt_v2','6dql',tmp_path/'collected')
    assert (tmp_path/'collected/pair.json').read_text()=='source'
