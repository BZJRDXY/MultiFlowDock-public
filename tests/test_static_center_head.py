import copy
import os
import pytest
import torch

from multiflowdock.models.static_center import StaticCenterHead, PairResiduePool, center_from_logits
from multiflowdock.train.static_center_loss import static_center_loss
from scripts.check_static_v6c_workspace8_contract import _small_trunk, _fixture
from scripts.train_static_center import epoch_slots


def model_and_inputs():
    kwargs = _fixture()
    kwargs['workspace8_stage'] = 'B'
    legacy = _small_trunk().eval()
    with torch.no_grad():
        legacy(**kwargs)
    model = copy.deepcopy(legacy)
    model.center_head = StaticCenterHead(model.hidden, model.pair_hidden, model.global_distance_bins)
    return legacy, model, kwargs


def targets_for(kwargs):
    positions = kwargs['prot_res_pos'].clone()
    positions[6:] += 50.
    inputs = {'lig_ptr': torch.tensor([0, 6]), 'res_batch': kwargs['res_batch'],
              'prot_res_pos': kwargs['prot_res_pos'], 'lig_batch': kwargs['atom_batch'],
              'prot_atom_batch': kwargs['res_batch'], 'prot_atom_res_index': torch.arange(12)}
    targets = {'target_lig_atom_pos_holo_apo': torch.zeros(6, 3),
               'target_lig_atom_valid': torch.ones(6, dtype=torch.bool),
               'target_prot_atom_pos_holo_aligned': positions,
               'target_prot_atom_valid': torch.ones(12, dtype=torch.bool)}
    return inputs, targets


def test_capacity_and_default_checkpoint_unchanged():
    head = StaticCenterHead(256, 160, 24)
    n = sum(p.numel() for p in head.parameters())
    assert 500_000 <= n <= 1_500_000
    old, model, kwargs = model_and_inputs()
    assert not any(k.startswith('center_head.') for k in old.state_dict())
    with torch.no_grad():
        a, b = old(**kwargs), model(**kwargs)
    assert a.center_logits_res is None
    assert b.center_logits_res.shape == (12,)
    for key in ('global_distance_logits', 'final_broad_distance_logits', 's_res', 's_lig',
                'z_lr', 'broad_res_mask', 'edge_res_index', 'workspace8_pair_logits'):
        assert torch.equal(getattr(a, key), getattr(b, key)), key


def test_head_update_freezes_trunk_and_joint_gradient_reaches_global():
    old, model, kwargs = model_and_inputs()
    inputs, targets = targets_for(kwargs)
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith('center_head.'))
    snapshot = {k: v.clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.center_head.parameters(), lr=1e-3)
    output = model(**kwargs)
    terms = static_center_loss(output.center_logits_res, inputs, targets)
    (terms['loss_center'] + terms['loss_support']).backward()
    for branch in ('global_pool', 'pf_pool', 'sparse_pool', 'global_single', 'final_single', 'ligand', 'readout'):
        grads = [p.grad for n, p in model.center_head.named_parameters() if n.startswith(branch)]
        assert any(g is not None and g.abs().sum() > 0 for g in grads), branch
    opt.step()
    assert any(not torch.equal(v, snapshot[k]) for k, v in model.state_dict().items() if k.startswith('center_head.'))
    assert all(torch.equal(v, snapshot[k]) for k, v in model.state_dict().items() if not k.startswith('center_head.'))
    model.zero_grad(set_to_none=True)
    model.requires_grad_(True)
    output = model(**kwargs)
    loss = static_center_loss(output.center_logits_res, inputs, targets)
    (loss['loss_center'] + loss['loss_support']).backward()
    for prefix in ('global_pair_mixer.', 'local_pairformer.', 'cross_blocks.'):
        assert any(p.grad is not None and p.grad.abs().sum() > 0
                   for n, p in model.named_parameters() if n.startswith(prefix)), prefix


def test_rigid_transform_and_ligand_independent_transform():
    _, model, kwargs = model_and_inputs()
    model.eval()
    q, _ = torch.linalg.qr(torch.randn(3, 3))
    q[:, 0] *= torch.linalg.det(q)
    shift = torch.tensor([8., -3., 2.])
    moved = dict(kwargs, prot_res_pos=kwargs['prot_res_pos'] @ q.T + shift,
                 lig_atom_pos_seed=kwargs['lig_atom_pos_seed'] @ q + 100.)
    with torch.no_grad():
        a = model(**kwargs).center_logits_res
        b = model(**moved).center_logits_res
    assert torch.allclose(a, b, atol=2e-5, rtol=2e-5)
    ca = center_from_logits(a, kwargs['prot_res_pos'], kwargs['res_batch'], 1)
    cb = center_from_logits(b, moved['prot_res_pos'], kwargs['res_batch'], 1)
    assert torch.allclose(cb, ca @ q.T + shift, atol=2e-5)


def test_pool_normalized_and_empty():
    pool = PairResiduePool(8, 4, 16)
    pair, logits, ri = torch.randn(3, 8), torch.randn(3, 4), torch.tensor([0, 0, 1])
    a, valid = pool(pair, logits, ri, 3)
    b, _ = pool(pair.repeat(2, 1), logits.repeat(2, 1), ri.repeat(2), 3)
    assert torch.allclose(a, b, atol=1e-6)
    assert valid.tolist() == [True, True, False]
    empty, valid = pool(pair[:0], logits[:0], ri[:0], 3)
    assert not valid.any() and not empty.any()


def test_center_batch_separation_and_invalid_values():
    logits = torch.zeros(4)
    pos = torch.tensor([[0., 0, 0], [2., 0, 0], [100., 0, 0], [104., 0, 0]])
    batch = torch.tensor([0, 0, 1, 1])
    assert torch.equal(center_from_logits(logits, pos, batch, 2)[:, 0], torch.tensor([1., 102.]))
    with pytest.raises(ValueError, match='NONFINITE'):
        center_from_logits(logits * float('nan'), pos, batch, 2)


def test_support_ignores_unknown_negatives_and_reference_is_apo():
    kwargs = _fixture()
    inputs, targets = targets_for(kwargs)
    targets['target_prot_atom_valid'][11] = False
    logits = torch.zeros(12, requires_grad=True)
    result = static_center_loss(logits, inputs, targets)
    assert torch.allclose(result['reference_center'][0], kwargs['prot_res_pos'][:6].mean(0))
    result['loss_support'].backward()
    assert logits.grad[11] == 0
    assert result['known_residue_n'] == 11
    targets['target_lig_atom_valid'][0] = False
    with pytest.raises(ValueError, match='INCOMPLETE_LIGAND'):
        static_center_loss(logits, inputs, targets)


def test_dynamic_override_only_moves_ligand_translation():
    from tests.dynamic_v2.test_state_contract import _fixture as dynamic_fixture
    from multiflowdock.dynamic_v2.state import build_inference_state
    batch, _ = dynamic_fixture()
    pocket = torch.ones(2, dtype=torch.bool)
    old = build_inference_state(batch, pocket, generator=torch.Generator().manual_seed(17))
    base = batch['prot_res_pos'].mean(0, keepdim=True)
    delta = torch.tensor([[3., 4., 5.]])
    new = build_inference_state(batch, pocket, generator=torch.Generator().manual_seed(17), initial_center=base+delta)
    assert torch.allclose(new.lig_atom_pos, old.lig_atom_pos + delta, atol=1e-5)
    assert torch.equal(new.prot_atom_pos, old.prot_atom_pos)
    assert torch.equal(new.lig_rotation, old.lig_rotation)
    with pytest.raises(ValueError, match='INITIAL_CENTER'):
        build_inference_state(batch, pocket, initial_center=torch.zeros(3))


def test_each_distributed_epoch_counts_every_sample_once():
    rows = [list(epoch_slots(427, 2, r, 17, 0)) for r in range(2)]
    assert len(rows[0]) == len(rows[1]) == 214
    real = [index for rank in rows for index, valid, _ in rank if valid]
    assert sorted(real) == list(range(427))


def test_strict_migration_and_trained_checkpoint_roundtrip():
    from scripts.train_static_center import load_center_model
    from scripts.static_trunk_v5_audit_utils import checkpoint_static_state
    old, _, kwargs = model_and_inputs()
    cfg = dict(static_trunk_hidden=64, static_trunk_pair_hidden=160, static_trunk_context_hidden=48,
               static_trunk_protein_layers=1, static_trunk_ligand_layers=1, static_trunk_cross_layers=1,
               static_trunk_recycle_steps=1, static_trunk_intra_recycle_steps=1,
               static_trunk_global_recycle_steps=1, static_trunk_sparse_recycle_steps=1,
               static_global_pair_mixer_layers=1, static_pairformer_layers=1,
               static_pairformer_broad_min_res=8, static_pairformer_broad_max_res=16,
               static_trunk_max_refined_edges=32, static_workspace8_enabled=True)
    checkpoint = {'cfg': cfg}
    loaded, new_ckpt = load_center_model(checkpoint, old.state_dict(), kwargs, torch.device('cpu'))
    with torch.no_grad():
        assert torch.equal(loaded(**kwargs).global_distance_logits, old(**kwargs).global_distance_logits)
    clone, _ = load_center_model(new_ckpt, loaded.state_dict(), kwargs, torch.device('cpu'))
    with torch.no_grad():
        assert torch.equal(clone(**kwargs).center_logits_res, loaded(**kwargs).center_logits_res)
    broken = dict(loaded.state_dict())
    del broken['center_head.readout.3.bias']
    with pytest.raises(ValueError, match='STATE_MISMATCH'):
        load_center_model(new_ckpt, broken, kwargs, torch.device('cpu'))
    bad_old = dict(old.state_dict())
    del bad_old['global_bin_bias']
    with pytest.raises(ValueError, match='STATE_MISMATCH'):
        load_center_model(checkpoint, bad_old, kwargs, torch.device('cpu'))


def test_loss_rotation_invariance_and_no_target_feedback():
    _, model, kwargs = model_and_inputs()
    inputs, targets = targets_for(kwargs)
    logits = model(**kwargs).center_logits_res
    before = logits.detach().clone()
    a = static_center_loss(logits, inputs, targets)
    q, _ = torch.linalg.qr(torch.randn(3, 3))
    shift = torch.tensor([17., 3., -2.])
    moved = dict(inputs, prot_res_pos=inputs['prot_res_pos'] @ q.T + shift)
    moved_targets = dict(targets,
        target_lig_atom_pos_holo_apo=targets['target_lig_atom_pos_holo_apo'] @ q.T + shift,
        target_prot_atom_pos_holo_aligned=targets['target_prot_atom_pos_holo_aligned'] @ q.T + shift)
    b = static_center_loss(logits, moved, moved_targets)
    assert torch.allclose(a['loss_center'], b['loss_center'], atol=1e-5)
    assert torch.equal(before, model(**kwargs).center_logits_res)


def _ddp_worker(rank, port):
    from datetime import timedelta
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    torch.set_num_threads(1)
    import os
    os.environ['USE_LIBUV'] = '0'
    dist.init_process_group('gloo', init_method=f'tcp://127.0.0.1:{port}?use_libuv=0', rank=rank, world_size=2,
                            timeout=timedelta(seconds=40))
    _, model, kwargs = model_and_inputs()
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith('center_head.'))
    wrapped = DDP(model, find_unused_parameters=True)
    opt = torch.optim.AdamW(model.center_head.parameters(), lr=1e-3)
    inputs, targets = targets_for(kwargs)
    # 3 real samples -> 2 updates, one rank contributes zero on the last update.
    for _, real, real_n in epoch_slots(3, 2, rank, 17, 0):
        opt.zero_grad(set_to_none=True)
        out = wrapped(**kwargs)
        terms = static_center_loss(out.center_logits_res, inputs, targets)
        ((terms['loss_center'] + terms['loss_support']) * (2 / real_n if real else 0.)).backward()
        opt.step()
    p = next(model.center_head.parameters()).detach().clone()
    reference = p.clone()
    dist.broadcast(reference, 0)
    assert torch.equal(p, reference)
    dist.destroy_process_group()


@pytest.mark.skipif(os.name == 'nt' and os.environ.get('RUN_GLOO_TEST') != '1',
                    reason='Local Windows Gloo connection failed with 10049; run on Linux or opt in RUN_GLOO_TEST=1')
def test_two_process_head_ddp(tmp_path):
    import torch.multiprocessing as mp
    import socket
    import time
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    context = mp.spawn(_ddp_worker, args=(port,), nprocs=2, join=False)
    deadline = time.monotonic() + 55
    try:
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail('DDP subprocess timeout (55s)')
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)


def test_joint_objective_reuses_production_reduction(monkeypatch):
    import scripts.train_static_center as train
    from types import SimpleNamespace
    x = torch.tensor(2., requires_grad=True)
    result = {'loss_distance': x, 'stats': {'static_labels_available': 1., 'static_pocket_loss_warmup_scale': .5},
              'loss_global_distance_numerator': x * 3, 'loss_global_distance_denominator': torch.tensor(3.)}
    monkeypatch.setattr(train, 'compute_static_trunk_losses', lambda **kw: result)
    captured = []
    def reduce(value, **kw):
        captured.append(value)
        return {name: value['loss_distance'] for name in train.LEGACY_LOSSES.values()}
    monkeypatch.setattr(train, '_ddp_static_loss_terms', reduce)
    monkeypatch.setattr(train, '_static_uses_global_ddp_weighting', lambda cfg: True)
    cfg = SimpleNamespace(w_static_distance=.5, w_static_pocket_retrieval=.2)
    loss = train.legacy_objective(None, None, cfg, 100)
    assert float(loss.detach()) == pytest.approx(1.2)
    train.legacy_objective(None, None, cfg, 100, real=False)
    assert captured[1]['loss_global_distance_denominator'] == 0
    assert captured[1]['loss_global_distance_numerator'] == 0


def test_joint_objective_can_skip_ineligible_static_labels(monkeypatch):
    import scripts.train_static_center as train
    from types import SimpleNamespace
    x = torch.tensor(2., requires_grad=True)
    result = {
        'loss_distance': x,
        'loss_global_distance_numerator': x * 3,
        'loss_global_distance_denominator': torch.tensor(3.),
        'stats': {
            'static_labels_available': 0.,
            'static_pocket_loss_warmup_scale': 1.,
            'static_mapping_mode': 'partial',
            'static_complex_eligible_n': 0.,
            'static_holo_res_valid_frac_mean_by_complex': .34,
            'static_valid_pair_n_sum': 34104.,
        },
    }
    monkeypatch.setattr(train, 'compute_static_trunk_losses', lambda **kw: result)
    monkeypatch.setattr(train, '_static_uses_global_ddp_weighting', lambda cfg: True)
    reduced = []
    def reduce(value, **kw):
        reduced.append(value)
        return {name: value['loss_distance'] for name in train.LEGACY_LOSSES.values()}
    monkeypatch.setattr(train, '_ddp_static_loss_terms', reduce)
    cfg = SimpleNamespace(w_static_distance=1.)
    loss, info = train.legacy_objective(
        None, None, cfg, 100, skip_ineligible=True, return_info=True)
    assert loss.item() == 0.
    loss.backward()
    assert x.grad.item() == 0.
    assert len(reduced) == 1
    assert reduced[0]['loss_global_distance_numerator'].item() == 0.
    assert reduced[0]['loss_global_distance_denominator'].item() == 0.
    assert info['status'] == 'static_ineligible'
    assert info['static_holo_res_valid_frac_mean_by_complex'] == .34


def test_bfloat16_head_forward_backward():
    _, model, kwargs = model_and_inputs()
    inputs, targets = targets_for(kwargs)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        output = model(**kwargs)
        terms = static_center_loss(output.center_logits_res, inputs, targets)
        loss = terms['loss_center'] + terms['loss_support']
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
