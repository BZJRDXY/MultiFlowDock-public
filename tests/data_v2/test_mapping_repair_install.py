"""Original-path commit and rollback tests using only private pytest fixtures."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from multiflowdock.data_v2 import mapping_repair_install as inst
from multiflowdock.data_v2_candidate.identity import canonical_json_bytes,sha256_file
from multiflowdock.data_v2.contracts import BuildProfile

def fixture_tree(tmp_path,monkeypatch,fail=False):
    root=(tmp_path/'dataset/pt_v2').resolve();(root/'samples').mkdir(parents=True)
    backup=tmp_path/'backup';ready=tmp_path/'ready';stage=tmp_path/'stage'
    rows=[];reps=[]
    for i in range(17):
        ident=f'C{i:02d}';uid=f'uid{i}';old=root/'samples'/ident;old.mkdir()
        om=dict(sample_uid=uid,build_uid=f'old{i}',artifacts=[])
        (old/'artifact_manifest.json').write_bytes(canonical_json_bytes(om))
        (old/'marker.txt').write_text('old')
        sha=sha256_file(old/'artifact_manifest.json')
        sr=stage/ident;new=sr/'samples'/ident;new.mkdir(parents=True)
        nm=dict(om,build_uid=f'new{i}')
        (new/'artifact_manifest.json').write_bytes(canonical_json_bytes(nm))
        (new/'marker.txt').write_text('new')
        (sr/'root_manifest.json').write_bytes(canonical_json_bytes(
            dict(samples=[dict(sample_uid=uid,sample_directory=ident)])))
        rows.append(dict(sample_uid=uid,sample_directory=ident,build_uid=f'old{i}',sample_manifest_sha256=sha))
        reps.append(dict(id=ident,UID=uid,old_root=str(root),old_manifest_SHA256=sha,
            stage_root=str(sr),new_build_uid=f'new{i}',
            mapping_evidence=dict(status='UNIQUE_SEQUENCE_GATED_ASSEMBLY_REPAIR')))
    rd=dict(samples=rows,root_build_uid='parent',root_protocol_bundle={},
            root_software_versions={},root_build_parameters={})
    (root/'root_manifest.json').write_bytes(canonical_json_bytes(rd))
    oldbytes=(root/'root_manifest.json').read_bytes()
    summary=tmp_path/'staging.json'
    summary.write_bytes(canonical_json_bytes(dict(failure_n=0,validated_n=17,repairs=reps)))
    monkeypatch.setattr(inst,'EXPECTED_ROOT',root)
    monkeypatch.setattr(inst,'BACKUP_ROOT',backup)
    monkeypatch.setattr(inst,'READY_ROOT',ready)
    monkeypatch.setattr(inst,'GLOBAL_CPU_LOCK',tmp_path/'CPU.lock')
    monkeypatch.setattr(inst,'reader_candidates',lambda:[])
    class Loader:
        def __init__(self,r,profile):
            self.root=Path(r);self.profile=profile
            if fail and self.root==root and profile==BuildProfile.GENERATOR_TRAINING:
                raise ValueError('injected_post_commit_error')
            self.rows=json.loads((self.root/'root_manifest.json').read_text())['samples']
        def load_index(self,i):
            m=json.loads((self.root/'samples'/self.rows[i]['sample_directory']/'artifact_manifest.json').read_text())
            return SimpleNamespace(meta=m,targets=None if self.profile==BuildProfile.INPUT_ONLY else {})
    monkeypatch.setattr(inst,'StrictPTV2Loader',Loader)
    return root,backup,ready,summary,oldbytes

def test_install_removes_only_old_active_copy_retains_verified_backup(tmp_path,monkeypatch):
    root,backup,ready,summary,_=fixture_tree(tmp_path,monkeypatch)
    r=inst.install(summary)
    assert r['repaired_n']==17 and r['old_active_copies_removed_n']==17
    for i in range(17):
        ident=f'C{i:02d}'
        assert (root/'samples'/ident/'marker.txt').read_text()=='new'
        assert (backup/'samples'/ident/'marker.txt').read_text()=='old'
        assert not (ready/ident).exists()

def test_failed_validation_rolls_back_exact_live_root_and_all_samples(tmp_path,monkeypatch):
    root,backup,ready,summary,oldbytes=fixture_tree(tmp_path,monkeypatch,fail=True)
    with pytest.raises(ValueError,match='injected_post_commit_error'):inst.install(summary)
    assert (root/'root_manifest.json').read_bytes()==oldbytes
    assert all((root/'samples'/f'C{i:02d}'/'marker.txt').read_text()=='old' for i in range(17))
    assert json.loads((backup/'installation_receipt.json').read_text())['status']=='ROLLED_BACK_LIVE_CACHE'


def new_batch_fixture(tmp_path,monkeypatch):
    root,_,_,summary,oldbytes=fixture_tree(tmp_path,monkeypatch)
    d=json.loads(summary.read_text());d['repairs']=d['repairs'][:2];d['validated_n']=2
    d['repairs'][0]['mapping_evidence']['status']='UNIQUE_DIRECT_SEQUENCE_ASSEMBLY_REPAIR_WITH_DOCUMENTED_REFERENCE_GAPS'
    summary.write_bytes(canonical_json_bytes(d))
    population=tmp_path/'population.json';population.write_text(json.dumps({'unresolved':[{'UID':'uid0'},{'UID':'uid1'}]}))
    return root,summary,population,oldbytes


def test_incremental_batch_scoped_to_unresolved_preserves_other_rows(tmp_path,monkeypatch):
    root,summary,population,oldbytes=new_batch_fixture(tmp_path,monkeypatch)
    backup=tmp_path/'apo_holo_mapping_repair227_test_backup'
    ready=tmp_path/'apo_holo_mapping_repair227_test_ready'
    receipt=inst.install(summary,backup_root=backup,ready_root=ready,
        population_receipt=population,expected_root_build_uid='parent')
    assert receipt['repaired_n']==2
    before=json.loads(oldbytes)['samples'];after=json.loads((root/'root_manifest.json').read_text())['samples']
    assert before[2:]==after[2:]
    assert (backup/'samples/C00/marker.txt').read_text()=='old'


def test_incremental_batch_refuses_changed_parent_before_backup_creation(tmp_path,monkeypatch):
    _,summary,population,_=new_batch_fixture(tmp_path,monkeypatch)
    backup=tmp_path/'apo_holo_mapping_repair227_test_backup'
    with pytest.raises(ValueError,match='LIVE_ROOT_CHANGED'):
        inst.install(summary,backup_root=backup,
            ready_root=tmp_path/'apo_holo_mapping_repair227_test_ready',
            population_receipt=population,expected_root_build_uid='wrong-parent')
    assert not backup.exists()

