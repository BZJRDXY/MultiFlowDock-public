from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from multiflowdock.dynamic_v2.recovery import (
    DYNAMIC_V2_RECOVERY_FORMAT,
    capture_rng_state,
    normalize_resume_position,
    restore_rng_state,
    validate_recovery_payload,
    atomic_torch_save,
    convert_resume_batches,
)


def test_adam_rng_and_sampler_resume_matches_continuous_training(tmp_path):
    from torch.utils.data import DistributedSampler
    device = torch.device("cpu")
    torch.manual_seed(27)
    model = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Dropout(.2), torch.nn.Linear(5, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    sampler = DistributedSampler(range(12), num_replicas=2, rank=0, seed=42)
    sampler.set_epoch(2)
    order = list(sampler)

    def update(net, opt, index):
        noise = torch.randn(4, 3)
        opt.zero_grad(set_to_none=True)
        loss = (net(noise + index / 10) - .3).square().mean()
        loss.backward()
        opt.step()
        return noise.clone(), loss.detach().clone()

    for index in order[:3]:
        update(model, optimizer, index)
    path = tmp_path / "state.pt"
    atomic_torch_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                       "rng": capture_rng_state(device), "offset": 3}, path)
    expected = [update(model, optimizer, index) for index in order[3:]]
    restored = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Dropout(.2), torch.nn.Linear(5, 1))
    opt = torch.optim.AdamW(restored.parameters(), lr=.003)
    saved = torch.load(path, weights_only=False)
    restored.load_state_dict(saved["model"])
    opt.load_state_dict(saved["optimizer"])
    restore_rng_state(saved["rng"], device)
    actual = [update(restored, opt, index) for index in list(sampler)[saved["offset"]:]]
    for left, right in zip(expected, actual):
        assert all(torch.equal(a, b) for a, b in zip(left, right))
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), restored.parameters()))
    for key, state in optimizer.state_dict()["state"].items():
        for name, value in state.items():
            assert torch.equal(value, opt.state_dict()["state"][key][name])


def test_rng_state_roundtrip_cpu() -> None:
    device = torch.device("cpu")
    random.seed(11)
    np.random.seed(12)
    torch.manual_seed(13)
    state = capture_rng_state(device)
    expected = (random.random(), float(np.random.rand()), float(torch.rand(())))
    restore_rng_state(state, device)
    actual = (random.random(), float(np.random.rand()), float(torch.rand(())))
    assert actual == expected


def test_resume_position_normalizes_completed_epoch() -> None:
    assert normalize_resume_position(3, 17, 17) == (4, 0)
    assert normalize_resume_position(3, 9, 17) == (3, 9)
    with pytest.raises(ValueError, match="POSITION_EXCEEDS_EPOCH"):
        normalize_resume_position(3, 18, 17)


def test_recovery_contract_is_fail_closed() -> None:
    contract = {"world_size": 2, "target_policy": "best"}
    payload = {
        "checkpoint_format": DYNAMIC_V2_RECOVERY_FORMAT,
        "training_contract": contract,
        "model": {},
        "optimizer": {},
        "global_step": 100,
        "epoch": 0,
        "completed_batches_in_epoch": 100,
        "rng_states_by_rank": [{}, {}],
    }
    validate_recovery_payload(payload, contract, world_size=2)
    with pytest.raises(ValueError, match="CONTRACT_MISMATCH"):
        validate_recovery_payload(
            payload,
            {**contract, "target_policy": "measured"},
            world_size=2,
        )
    with pytest.raises(ValueError, match="WORLD_SIZE_MISMATCH"):
        validate_recovery_payload(payload, contract, world_size=1)


def test_old_dynamic_only_config_accepts_missing_unused_static_dims() -> None:
    saved_config = {"use_static_context": False, "static_dim": 160}
    saved = {"world_size": 2, "dynamic_config": saved_config}
    payload = {
        "checkpoint_format": DYNAMIC_V2_RECOVERY_FORMAT,
        "training_contract": saved,
        "model": {}, "optimizer": {}, "global_step": 15906,
        "epoch": 1, "completed_batches_in_epoch": 14186,
        "rng_states_by_rank": [{}, {}],
    }
    current_config = {**saved_config, "static_token_dim": None, "static_pair_dim": None}
    validate_recovery_payload(payload, {**saved, "dynamic_config": current_config}, 2)
    assert payload["training_contract"]["dynamic_config"] == saved_config

    for incompatible in (
        {**current_config, "static_token_dim": 256},
        {**current_config, "use_static_context": True},
        {**current_config, "static_dim": 192},
    ):
        with pytest.raises(ValueError, match="CONTRACT_MISMATCH"):
            validate_recovery_payload(payload, {**saved, "dynamic_config": incompatible}, 2)


def transition_payload():
    saved = {"world_size": 4, "grad_accum_steps": 1, "batch_size_per_rank": 1,
             "dataset_sample_n": 1000, "seed": 42}
    payload = dict(checkpoint_format=DYNAMIC_V2_RECOVERY_FORMAT,
                   training_contract=saved, model={}, optimizer={}, global_step=27,
                   epoch=2, completed_batches_in_epoch=27, rng_states_by_rank=[{}] * 4)
    return payload, {**saved, "world_size": 2, "grad_accum_steps": 2}


def test_world_transition_preserves_entire_sampler_prefix_and_future_groups():
    from torch.utils.data import DistributedSampler
    payload, current = transition_payload()
    validate_recovery_payload(payload, current, 2, allow_world_size_transition=True)
    offset = convert_resume_batches(payload, current)
    assert offset == 54
    def orders(world):
        result = []
        for rank in range(world):
            sampler = DistributedSampler(range(1000), num_replicas=world, rank=rank, seed=42)
            sampler.set_epoch(2)
            result.append(list(sampler))
        return result
    before, after = orders(4), orders(2)
    consumed = [before[r][i] for i in range(27) for r in range(4)]
    remaining = [after[r][i] for i in range(offset, 500) for r in range(2)]
    old_remaining = [before[r][i] for i in range(27, 250) for r in range(4)]
    assert remaining == old_remaining
    assert len(set(consumed + remaining)) == 1000


def test_extend_epochs_with_reverse_world_transition():
    payload, two_rank = transition_payload()
    payload["training_contract"] = {**two_rank, "epochs": 50}
    payload["rng_states_by_rank"] = [{}, {}]
    payload["completed_batches_in_epoch"] = 54
    current = {**two_rank, "epochs": 100, "world_size": 4, "grad_accum_steps": 1}
    validate_recovery_payload(payload, current, 4, True)
    assert convert_resume_batches(payload, current) == 27
    validate_recovery_payload(payload, {**two_rank, "epochs": 100}, 2)
    assert payload["training_contract"]["epochs"] == 50
    for changes in ({"epochs": 40}, {"epochs": 100, "seed": 99}):
        with pytest.raises(ValueError, match="CONTRACT_MISMATCH"):
            validate_recovery_payload(payload, {**two_rank, **changes}, 2)


@pytest.mark.parametrize("change", [dict(grad_accum_steps=1), dict(seed=3), dict(batch_size_per_rank=2)])
def test_transition_rejects_other_changes(change):
    payload, current = transition_payload()
    with pytest.raises(ValueError):
        validate_recovery_payload(payload, {**current, **change}, 2, True)


def test_transition_rejects_padding_and_requires_permission():
    payload, current = transition_payload()
    with pytest.raises(ValueError):
        validate_recovery_payload(payload, current, 2)
    payload["training_contract"]["dataset_sample_n"] = 1001
    with pytest.raises(ValueError):
        convert_resume_batches(payload, current)


@pytest.mark.parametrize('old_world,new_world,completed', [(2, 4, 160), (4, 2, 80)])
def test_427_transition_preserves_padded_sampler_sequence(old_world, new_world, completed):
    from torch.utils.data import DistributedSampler
    payload, _ = transition_payload()
    saved = dict(payload['training_contract'], dataset_sample_n=427,
                 world_size=old_world, grad_accum_steps=4 // old_world)
    payload.update(training_contract=saved, completed_batches_in_epoch=completed)
    current = dict(saved, world_size=new_world, grad_accum_steps=4 // new_world)
    offset = convert_resume_batches(payload, current)
    def order(world):
        ranks = [list(DistributedSampler(range(427), num_replicas=world, rank=r, seed=42))
                 for r in range(world)]
        return [ranks[r][i] for i in range(len(ranks[0])) for r in range(world)]
    assert order(old_world)[completed * old_world:] == order(new_world)[offset * new_world:]
    assert len(order(new_world)) == 428


def test_two_rank_accumulated_gradient_matches_four_rank_update():
    import copy
    torch.manual_seed(9)
    base = torch.nn.Linear(3, 2)
    x, y = torch.randn(4, 3), torch.randn(4, 2)
    results = []
    for world, accum in [(4, 1), (2, 2)]:
        models = [copy.deepcopy(base) for _ in range(world)]
        for rank, net in enumerate(models):
            for micro in range(accum):
                index = rank + micro * world
                ((net(x[index]) - y[index]).square().mean() / accum).backward()
        merged = copy.deepcopy(base)
        for p, others in zip(merged.parameters(), zip(*(net.parameters() for net in models))):
            p.grad = torch.stack([other.grad for other in others]).mean(0)
        optimizer = torch.optim.AdamW(merged.parameters(), lr=1e-4)
        torch.nn.utils.clip_grad_norm_(merged.parameters(), 1.0)
        optimizer.step()
        results.append(list(merged.parameters()))
    for left, right in zip(*results):
        torch.testing.assert_close(left, right)


def test_step65206_three_rank_transition_replays_two_rows_without_skips():
    from torch.utils.data import DistributedSampler
    payload, _ = transition_payload()
    saved = dict(payload["training_contract"], dataset_sample_n=35252,
                 world_size=2, grad_accum_steps=2, epochs=100)
    payload.update(training_contract=saved, global_step=65206, epoch=7,
                   completed_batches_in_epoch=7030, rng_states_by_rank=[{}, {}])
    current = dict(saved, world_size=3, grad_accum_steps=1)
    with pytest.raises(ValueError):
        validate_recovery_payload(payload, current, 3, True)
    with pytest.raises(ValueError):
        validate_recovery_payload(payload, current, 3, False, True)
    validate_recovery_payload(payload, current, 3, True, True)
    offset = convert_resume_batches(payload, current, True)
    assert offset == 4686
    def order(world):
        samplers = [DistributedSampler(range(35252), num_replicas=world,
                                      rank=r, seed=42) for r in range(world)]
        for sampler in samplers:
            sampler.set_epoch(7)
        ranks = [list(sampler) for sampler in samplers]
        return [ranks[r][i] for i in range(len(ranks[0])) for r in range(world)]
    before, after = order(2), order(3)
    assert after[:35252] == before
    remaining = after[offset * 3:]
    assert remaining[:2] == before[14058:14060]
    assert remaining[2:-1] == before[14060:]
    assert after[-1] == before[0]  # one standard sampler padding row
    assert len(set(before[:14060] + remaining)) == 35252
    assert payload["global_step"] == 65206
    assert payload["training_contract"] == saved
    with pytest.raises(ValueError, match="CONTRACT_MISMATCH"):
        validate_recovery_payload(payload, dict(current, seed=99), 3, True, True)


def test_three_rank_transition_epoch_end_and_reverse_rounding():
    payload, _ = transition_payload()
    saved = dict(payload["training_contract"], dataset_sample_n=35252,
                 world_size=3, grad_accum_steps=1)
    payload.update(training_contract=saved, completed_batches_in_epoch=4687,
                   rng_states_by_rank=[{}, {}, {}])
    current = dict(saved, world_size=2, grad_accum_steps=2)
    assert convert_resume_batches(payload, current, True) == 7030
    payload["completed_batches_in_epoch"] = 11751
    offset = convert_resume_batches(payload, current, True)
    assert normalize_resume_position(7, offset, 17626) == (8, 0)
    for invalid in (-1, 11752):
        payload["completed_batches_in_epoch"] = invalid
        with pytest.raises(ValueError):
            convert_resume_batches(payload, current, True)
