import json
import sys
from types import ModuleType, SimpleNamespace

from tools.build_exported_pairs_full import census, run
from tests.data_v2.test_apo_structure_closeout import export_fixture
from tools.refine_experimental_apo_results import export_selected_pair


def test_census_keeps_all_failure_stages():
    result=census([{'target_pdb_id':'a','status':'FAILED','error':'BAD_CHAIN'}],
        [{'raw_sample_id':'b','reason':'BAD_CHEMISTRY'}],
        [{'sample_dir':'/data/c','reason':'BAD_SEED'}])
    assert [r['sample'] for r in result]==['a','b','c']
    assert [r['stage'] for r in result]==['conversion','aidocking_admission','pt']


def test_full_admission_excludes_bad_ligand_then_attempts_pt(tmp_path,monkeypatch):
    rows=[]
    for target in ['good','bad']:
        folder=tmp_path/target;folder.mkdir()
        h,r=export_fixture(folder)
        sample=export_selected_pair(folder,r,h)
        if target=='bad':
            from pathlib import Path
            (Path(sample)/'holo_ligand.sdf').write_text('invalid sdf\n')
        rows.append({'target_pdb_id':target,'sample_dir':sample})
    listing=tmp_path/'samples.jsonl'
    listing.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    calls=[]
    fake=ModuleType('multiflowdock.data_v2.pt_builder')
    def build(**kw):
        calls.append(kw)
        root=kw['output_root'];root.mkdir(exist_ok=True)
        report={'n_published':0,'n_failed':1,'failures':[
            {'sample_dir':str(kw['aidocking_root']/'good'),'reason':'TEST_SEED_FAILURE'}]}
        (root/'build_report.json').write_text(json.dumps(report))
        raise RuntimeError('PT_V2_BUILD_FAILED')
    fake.build_pt_v2_root=build
    monkeypatch.setitem(sys.modules,'multiflowdock.data_v2.pt_builder',fake)
    args=SimpleNamespace(base=tmp_path,samples=listing,dataset='pdbbind_experimental_apo',
        stamp='123',workers=1,esm_model=tmp_path/'unused_esm')
    assert run(args)==0
    cache=tmp_path/'datasets/cache/pdbbind_experimental_apo_123'
    summary=json.loads((cache/'full_build_summary.json').read_text())
    assert summary['source_n']==2 and summary['converted_n']==2
    assert summary['admission_excluded_n']==1 and summary['aidocking_n']==1
    assert summary['status']=='COMPLETE_WITH_PT_FAILURES_ROOT_UNPUBLISHED'
    problems=[json.loads(s) for s in (cache/'problems.jsonl').read_text().splitlines()]
    assert {r['stage'] for r in problems}=={'aidocking_admission','pt'}
    assert len(calls)==1
    args.resume=True
    args.pt_devices=['cuda:0','cuda:1','cuda:2','cuda:3']
    args.pt_workers_per_device=8
    assert run(args)==0
    assert len(calls)==2
    assert calls[-1]['recover_incomplete'] is True
    assert calls[-1]['pt_worker_devices']==('cuda:0','cuda:1','cuda:2','cuda:3')
    assert calls[-1]['pt_workers_per_device']==8
