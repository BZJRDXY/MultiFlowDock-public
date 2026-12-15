import json
from pathlib import Path
from types import SimpleNamespace

import gemmi
import pytest

from multiflowdock.apo_assembly_export import build_assembly, write_assembly, verify_assembly_source, materialize_assembly
from tests.data_v2.test_apo_structure_closeout import export_fixture


def assembly_fixture(tmp_path):
    h, r = export_fixture(tmp_path)
    st = gemmi.read_structure(r['apo_path'])
    assembly = gemmi.Assembly('1')
    assembly.author_determined = True
    gen = gemmi.Assembly.Gen()
    gen.subchains = ['B']
    for i, shift in enumerate([0,100]):
        op = gemmi.Assembly.Operator()
        op.name = str(i+1)
        op.transform.vec.x = shift
        gen.operators.append(op)
    assembly.generators.append(gen)
    st.assemblies.append(assembly)
    st.make_mmcif_document().write_file(r['apo_path'])
    return h,r


def test_deposited_copies_keep_source_and_no_mutation(tmp_path):
    h,r=assembly_fixture(tmp_path)
    source=Path(r['apo_path']); before=source.read_bytes()
    expanded,copies=build_assembly(source,'1')
    assert len(expanded[0])==2
    assert {v['source_label_chain'] for v in copies.values()}=={'B'}
    assert expanded[0][1][0][0].pos.x-expanded[0][0][0][0].pos.x==100
    path=tmp_path/'expanded.cif'
    provenance=write_assembly(source,'1',path)
    verify_assembly_source(path,provenance)
    from multiflowdock.experimental_apo_validation import _category_records
    from multiflowdock.apo_final_rescue import identity_assemblies
    doc=gemmi.cif.read(str(path));block=doc.sole_block()
    entry={key:_category_records(block,category) for key,category in [
        ('assemblies','_pdbx_struct_assembly.'),
        ('assembly_generators','_pdbx_struct_assembly_gen.'),
        ('assembly_operators','_pdbx_struct_oper_list.') ]}
    assert identity_assemblies(entry)=={'1':set(copies)}
    assert source.read_bytes()==before
    st=gemmi.read_structure(str(path));st[0][1][0][0].pos.x+=1
    st.make_mmcif_document().write_file(str(path))
    with pytest.raises(ValueError,match='COORDINATE_MISMATCH'):
        verify_assembly_source(path,provenance)


def test_unknown_assembly_fails(tmp_path):
    h,r=assembly_fixture(tmp_path)
    with pytest.raises(ValueError,match='NOT_UNIQUE'):
        build_assembly(r['apo_path'],'missing')


def test_derived_assembly_does_not_invent_deposited_authority(tmp_path):
    _,r=assembly_fixture(tmp_path)
    doc=gemmi.cif.read(r['apo_path'])
    doc.sole_block().set_mmcif_category('_pdbx_struct_assembly.',
        {'id':['1'],'details':['unverified assembly']})
    doc.write_file(r['apo_path'])
    path=tmp_path/'expanded.cif'
    # Gemmi itself excludes this unrecognized assembly definition. Do not
    # fabricate author/software authority to make it eligible.
    with pytest.raises(ValueError,match='DEPOSITED_ASSEMBLY_NOT_UNIQUE'):
        write_assembly(r['apo_path'],'1',path)


def test_materialize_assembly_freezes_source_anchor_and_verifies(tmp_path,monkeypatch):
    h,r=assembly_fixture(tmp_path)
    import tools.closeout_experimental_apo_dataset as closeout
    import tools.expand_experimental_apo_candidates as exp
    import tools.summarize_experimental_apo_readiness as readiness
    monkeypatch.setattr(closeout,'_load_job_holo',lambda j:h)
    monkeypatch.setattr(readiness,'classify_candidate',lambda row:row['tier'])
    def review(path,*args,**kw):
        return [dict(r,apo_path=str(path),apo_label_chain_id='S1',
            contact_chain_mapping={'status':'COMPLETE','chain_mapping':{'A':'S1'}},
            tier='READY_STRICT_CLEAN_SCREEN',sequence_pocket_eligible=True)]
    monkeypatch.setattr(exp,'review_entry',review)
    work=tmp_path/'work';work.mkdir()
    out=materialize_assembly(dict(selected=r,work_dir=str(work),destination=str(tmp_path/'sample')))
    assert out['state']=='EXPORTED'
    assert out['selected']['candidate_id']==r['candidate_id']
    assert out['selected']['assembly_source']['source_apo']==str(Path(r['apo_path']).resolve())
    assert out['atom_counts']['apo_protein.cif']==12
    pair=json.loads((tmp_path/'sample/pair.json').read_text())
    assert pair['assembly_source']==out['selected']['assembly_source']


def test_assembly_never_overrides_occupancy_failure(tmp_path,monkeypatch):
    h,r=assembly_fixture(tmp_path)
    import tools.closeout_experimental_apo_dataset as closeout
    import tools.expand_experimental_apo_candidates as exp
    import tools.summarize_experimental_apo_readiness as readiness
    monkeypatch.setattr(closeout,'_load_job_holo',lambda j:h)
    monkeypatch.setattr(readiness,'classify_candidate',lambda row:'REVIEW_ORGANIC_OR_OVERLAPPING_COMPONENT')
    monkeypatch.setattr(exp,'review_entry',lambda *a,**k:[dict(r,apo_label_chain_id='S1',
        sequence_pocket_eligible=True,contact_chain_mapping={'status':'COMPLETE','chain_mapping':{'A':'S1'}})])
    work=tmp_path/'work';work.mkdir()
    out=materialize_assembly(dict(selected=r,work_dir=str(work),destination=str(tmp_path/'sample')))
    assert out['state']=='EXPORT_PENDING'
    assert not (tmp_path/'sample').exists()
    assert (work/'assembly_0/reviewed_candidates.jsonl').is_file()


def test_runner_only_mapping_failures_preserves_finished_and_resume(tmp_path,monkeypatch):
    from tools import recover_apo_assembly_exports as runner
    root=tmp_path/'datasets/raw/test/PDBbind_2020_timesplit/experimental_apo_holo'
    source=root/'structure_closeout_1';source.mkdir(parents=True)
    runner.write_json(source/'summary.json',{'selected_n':3,'scientifically_unresolved_n':2})
    runner.write_jsonl(source/'samples.jsonl',[{'target_pdb_id':'done','sample_dir':'unchanged'}])
    folder=source/'attempt';folder.mkdir()
    runner.write_json(folder/'job.json',{'selected':{'target_pdb_id':'retry','candidate_id':'locked'}})
    runner.write_jsonl(source/'export_pending.jsonl',[
        {'target_pdb_id':'retry','candidate_id':'locked','log_path':str(folder/'run.log'),'errors':[runner.MAPPING_ERROR]},
        {'target_pdb_id':'other','errors':['DIFFERENT_ERROR']}])
    calls=[]
    def export(job,out,timeout):
        calls.append(job)
        row={'target_pdb_id':'retry','state':'EXPORT_PENDING','errors':['NO_ASSEMBLY']}
        runner.write_json(out/'export_results/retry.json',row)
        return row
    monkeypatch.setattr(runner,'isolated_export',export)
    args=SimpleNamespace(base=tmp_path,dataset='pdbbind',source_stamp='1',stamp='2',resume=True,workers=1,timeout=60)
    runner.recover(args);runner.recover(args)
    assert len(calls)==1 and calls[0]['deposited_assembly']
    assert runner.read_jsonl(root/'assembly_exports_2/samples.jsonl')==runner.read_jsonl(source/'samples.jsonl')
    assert len(runner.read_jsonl(root/'assembly_exports_2/export_pending.jsonl'))==2


def test_incremental_runner_keeps_prior_assembly_success(tmp_path,monkeypatch):
    from tools import recover_apo_assembly_exports as runner
    root=tmp_path/'datasets/raw/test/PDBbind_2020_timesplit/experimental_apo_holo'
    source=root/'structure_closeout_1';source.mkdir(parents=True)
    runner.write_json(source/'summary.json',{'selected_n':4,'scientifically_unresolved_n':2})
    original=[{'target_pdb_id':'original','sample_dir':'old'}]
    runner.write_jsonl(source/'samples.jsonl',original)
    folder=source/'retry';folder.mkdir()
    runner.write_json(folder/'job.json',{'selected':{'target_pdb_id':'retry','candidate_id':'locked'}})
    runner.write_jsonl(source/'export_pending.jsonl',[
        {'target_pdb_id':'rescued','errors':[runner.MAPPING_ERROR]},
        {'target_pdb_id':'retry','candidate_id':'locked','log_path':str(folder/'run.log'),'errors':[runner.MAPPING_ERROR]},
        {'target_pdb_id':'other','errors':['OTHER']}])
    prior=root/'assembly_exports_2';prior.mkdir()
    successes=original+[{'target_pdb_id':'rescued','sample_dir':'prior-assembly'}]
    runner.write_jsonl(prior/'samples.jsonl',successes)
    runner.write_jsonl(prior/'export_pending.jsonl',[
        {'target_pdb_id':'retry','errors':['NO_ACCEPTABLE_DEPOSITED_ASSEMBLY']},
        {'target_pdb_id':'other','errors':['OTHER']}])
    calls=[]
    def export(job,out,timeout):
        calls.append(job['selected']['target_pdb_id'])
        return {'target_pdb_id':'retry','state':'EXPORT_PENDING','errors':['STILL_PENDING']}
    monkeypatch.setattr(runner,'isolated_export',export)
    runner.recover(SimpleNamespace(base=tmp_path,dataset='pdbbind',source_stamp='1',
        prior_assembly_stamp='2',stamp='3',resume=False,workers=1,timeout=60))
    assert calls==['retry']
    output=root/'assembly_exports_3'
    assert runner.read_jsonl(output/'samples.jsonl')==successes
    summary=json.loads((output/'summary.json').read_text())
    assert summary['attempted_n']==1 and summary['preserved_exported_n']==2
    assert summary['export_pending_n']==2
