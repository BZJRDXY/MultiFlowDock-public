import json
import sys
from pathlib import Path

import pytest

from multiflowdock.cuda_oom import is_cuda_oom_message
from multiflowdock.dynamic_v2.subset import load_subset
from scripts import run_dynamic_v2_auto_oom as wrapper
from tools.prepare_a100_dynamic_expansion import build_population, population_from_source


def test_new_population_inherits_adamw_but_refuses_changed_contract():
    import torch
    from multiflowdock.dynamic_v2.recovery import DYNAMIC_V2_RECOVERY_FORMAT
    from scripts.train_dynamic_v2 import _inherit_adamw_for_new_population

    original = torch.nn.Linear(2, 1)
    old = torch.optim.AdamW(original.parameters(), lr=0.0001)
    original(torch.ones(1, 2)).sum().backward()
    old.step()
    target = torch.nn.Linear(2, 1)
    new = torch.optim.AdamW(target.parameters(), lr=0.0001)
    contract = {"lr": 0.0001, "dataset_sample_n": 38817}
    state = {"checkpoint_format": DYNAMIC_V2_RECOVERY_FORMAT,
             "optimizer": old.state_dict(), "training_contract": contract}
    _inherit_adamw_for_new_population(new, state, {**contract, "dataset_sample_n": 61})
    for a, b in zip(old.state.values(), new.state.values(), strict=True):
        for name in ("step", "exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(a[name], b[name])
    with pytest.raises(ValueError, match="CONTRACT_MISMATCH"):
        _inherit_adamw_for_new_population(new, state, {**contract, "lr": 0.001})


@pytest.mark.parametrize('message', [
    'RuntimeError: CUDA error: out of memory',
    'CUDA out of memory. Tried to allocate 12GiB',
    'torch.OutOfMemoryError: CUDA out of memory',
    '[DYNAMIC_V2_OOM] sample_uids=["x"]',
])
def test_cuda_oom_forms(message):
    assert is_cuda_oom_message(message)


@pytest.mark.parametrize('message', [
    'DefaultCPUAllocator: out of memory', 'CUDA error: illegal memory access',
    'RuntimeError: device-side assert triggered', 'NCCL timeout',
])
def test_other_errors_not_cuda_oom(message):
    assert not is_cuda_oom_message(message)


def test_real_subprocess_cuda_error_spelling_is_oom(tmp_path):
    child = tmp_path/'child.py'
    child.write_text('raise RuntimeError("CUDA error: out of memory")\n')
    rc, oom, uids = wrapper._stream_attempt(
        [sys.executable, str(child)], tmp_path/'run.log', tmp_path/'attempt.log', tmp_path)
    assert rc != 0 and oom and uids == []


def test_new_run_inherits_uid_lists_then_offloads_new_uid(tmp_path, monkeypatch):
    source, run = tmp_path/'source', tmp_path/'run'
    source.mkdir()
    (source/'oom_quarantine_sample_uids.txt').write_text('old-q\n')
    (source/'activation_cpu_offload_sample_uids.txt').write_text('old-o\n')
    calls = 0
    def attempt(command, *args):
        nonlocal calls
        calls += 1
        assert wrapper._read_uid_list(run/'oom_quarantine_sample_uids.txt') == {'old-q'}
        assert 'old-o' in wrapper._read_uid_list(run/'activation_cpu_offload_sample_uids.txt')
        assert wrapper._find_option(command, '--oom-quarantine-ids-file') == str(run/'oom_quarantine_sample_uids.txt')
        if calls == 1:
            (run/'recovery').mkdir()
            (run/'recovery/training_state_latest.pt').write_bytes(b'state')
            return 1, True, ['new-o']
        assert wrapper._find_option(command, '--resume-state')
        assert wrapper._read_uid_list(run/'activation_cpu_offload_sample_uids.txt') == {'old-o', 'new-o'}
        return 0, False, []
    monkeypatch.setattr(wrapper, '_stream_attempt', attempt)
    assert wrapper.main(['--outdir', str(run), '--sidecars-inside-run', '1',
                         '--inherit-oom-state-from', str(source), '--sleep-after-oom-sec', '0',
                         '--', 'python', 'train.py', '--outdir', str(run)]) == 0
    assert (source/'activation_cpu_offload_sample_uids.txt').read_text() == 'old-o\n'


def root(tmp_path, name, uids):
    path = tmp_path/name
    path.mkdir()
    (path/'root_manifest.json').write_text(json.dumps(dict(root_build_uid=name,
        samples=[dict(sample_uid=uid, raw_sample_id='unknown') for uid in uids])))
    return str(path)


def test_population_obeys_received_indices_and_uid_dedup(tmp_path):
    old = root(tmp_path, 'old', ['a', 'b'])
    new = root(tmp_path, 'new', ['a', 'c', 'unselected'])
    population = build_population([old], dict(total=2, sources=[
        dict(root=new, count=2, indices=[0, 1], family='DockGen')]))
    assert population['selected_n'] == 3
    assert [row['sample_uid'] for row in population['train']] == ['a', 'b', 'c']
    assert len(population['duplicate_uid_rows']) == 1
    path = tmp_path/'population.json'
    path.write_text(json.dumps(population))
    assert load_subset(path, [old, new], 'train') == [0, 1, 3]
    with pytest.raises(ValueError, match='ROOT_ORDER'):
        load_subset(path, [new, old], 'train')


def test_bad_selection_count_rejected(tmp_path):
    old = root(tmp_path, 'old', ['a'])
    with pytest.raises(ValueError, match='PT_COUNT'):
        build_population([], dict(total=2, sources=[dict(root=old, count=2, indices=[0])]))


def expanded_source(tmp_path):
    old = root(tmp_path, 'original', ['a'])
    new = root(tmp_path, 'received', ['b', 'unselected'])
    incoming = dict(total=1,sources=[dict(root=new,family='RNP',count=1,indices=[0])])
    population = build_population([old],incoming)
    subset = tmp_path/'population.json'
    subset.write_text(json.dumps(population))
    contract = dict(pt_roots=[old,new],subset_file=str(subset),
                    training_sample_indices=[0,1],dataset_sample_n=2)
    return contract,incoming


def test_reexpand_keeps_selection_and_only_adds_uid(tmp_path):
    contract,incoming=expanded_source(tmp_path)
    delta=root(tmp_path,'delta',['c'])
    incoming['sources'].append(dict(root=delta,family='RNP',count=1))
    incoming['total']=2
    result=population_from_source(contract,incoming)
    assert result['selected_n']==3 and result['added_uid_n']==1
    assert [row['sample_uid'] for row in result['train']]==['a','b','c']
    assert not result['duplicate_uid_rows']


def test_reexpand_rejects_missing_old_uid(tmp_path):
    contract,_=expanded_source(tmp_path)
    with pytest.raises(ValueError,match='REMOVES_SOURCE_UIDS'):
        population_from_source(contract,dict(total=0,sources=[]))


def test_reexpand_rejects_changed_saved_indices(tmp_path):
    contract,incoming=expanded_source(tmp_path)
    contract['training_sample_indices']=[0,2]
    with pytest.raises(ValueError,match='SOURCE_SELECTION_CHANGED'):
        population_from_source(contract,incoming)


@pytest.mark.parametrize('already_expanded', [False, True])
def test_prepare_actual_checkpoint_and_weights_only_load(tmp_path, monkeypatch, already_expanded):
    import torch
    from dataclasses import asdict
    from multiflowdock.dynamic_v2.contracts import DynamicV2Config
    from multiflowdock.dynamic_v2.recovery import DYNAMIC_V2_RECOVERY_FORMAT
    from scripts.train_dynamic_v2 import _load_initial_weights, PINNED_EQUIFORMER_V3_COMMIT
    from scripts import schedule_dynamic_all_pt_gpu_switch as scheduler
    from tools import prepare_a100_dynamic_expansion as prep

    base = tmp_path/'base'
    source = base/'outputs/old_run'
    (source/'recovery').mkdir(parents=True)
    roots = tmp_path/'roots'
    roots.mkdir()
    original = root(roots, 'old', ['original'])
    model = torch.nn.Linear(2, 3)
    contract = dict(architecture_id=DynamicV2Config().architecture_id,
                    dynamic_config=asdict(DynamicV2Config()),
                    equiformer_v3_upstream_commit=PINNED_EQUIFORMER_V3_COMMIT,
                    protein_source_policy='apo_near_v1',
                    ligand_endpoint_target_policy='best_legal_reachable_v1',
                    time_sampling_policy='startup_mixture_v1',
                    pt_roots=[original], dataset_sample_n=1)
    torch.save(dict(checkpoint_format=DYNAMIC_V2_RECOVERY_FORMAT, training_contract=contract,
                    model=model.state_dict(), optimizer={'sentinel': 'must_not_copy'},
                    global_step=183000, quarantined_sample_uids=['old-q']),
               source/'recovery/training_state_latest.pt')
    (source/'oom_quarantine_sample_uids.txt').write_text('old-q\n')
    (source/'activation_cpu_offload_sample_uids.txt').write_text('old-o\n')
    sources = [dict(root=root(roots, family, [family]), family=family, count=1)
               for family in ('CryptoBench', 'DockGen', 'RNP')]
    new = tmp_path/'new.json'
    new.write_text(json.dumps(dict(total=3, sources=sources)))
    task = base/'datasets/cache/new_population'
    if already_expanded:
        old_population = build_population([original], dict(total=3,sources=sources))
        old_subset = base/'datasets/cache/old_population.json'
        old_subset.parent.mkdir(parents=True)
        old_subset.write_text(json.dumps(old_population))
        old_roots = [item['path'] for item in old_population['roots']]
        contract.update(pt_roots=old_roots,subset_file=str(old_subset),
                        training_sample_indices=load_subset(old_subset,old_roots,'train'),dataset_sample_n=4)
        saved = torch.load(source/'recovery/training_state_latest.pt',weights_only=False)
        saved['training_contract']=contract
        torch.save(saved,source/'recovery/training_state_latest.pt')
        sources.append(dict(root=root(roots,'RNP_delta',['new-RNP']),family='RNP',count=1))
        new.write_text(json.dumps(dict(total=4,sources=sources)))
    monkeypatch.setattr(scheduler, 'wrappers', lambda _: [])
    monkeypatch.setattr(sys, 'argv', ['prepare', '--base', str(base), '--source-run', str(source),
                                    '--new-sources', str(new), '--workspace', str(task)])
    prep.main()
    population = json.loads((task/'population.json').read_text())
    checkpoint = torch.load(population['initial_checkpoint'], weights_only=False)
    assert 'optimizer' not in checkpoint
    assert checkpoint['global_step'] == 183000
    restored = torch.nn.Linear(2, 3)
    report = _load_initial_weights(restored, Path(population['initial_checkpoint']))
    assert report['source_global_step'] == 183000
    assert all(torch.equal(value, restored.state_dict()[key]) for key, value in model.state_dict().items())
    assert len(json.loads((task/'smoke_population.json').read_text())['train']) == 4
    if already_expanded:
        assert population['selected_n']==5 and population['added_uid_n']==1
        smoke=json.loads((task/'smoke_population.json').read_text())['train']
        assert 'new-RNP' in {row['sample_uid'] for row in smoke}
    assert (source/'oom_quarantine_sample_uids.txt').read_text() == 'old-q\n'
