import copy

import pytest
import torch

from scripts.train_static_dp53 import configure_precision, sample_with_oom_retry


def test_fp32_disables_reduced_precision():
    previous=(torch.get_float32_matmul_precision(),torch.backends.cuda.matmul.allow_tf32,
              torch.backends.cudnn.allow_tf32)
    try:
        policy=configure_precision('fp32')
        assert policy['matmul_precision']=='highest'
        assert not policy['matmul_allow_tf32'] and not policy['cudnn_allow_tf32']
        with pytest.raises(ValueError):configure_precision('fp16')
    finally:
        torch.set_float32_matmul_precision(previous[0])
        torch.backends.cuda.matmul.allow_tf32=previous[1]
        torch.backends.cudnn.allow_tf32=previous[2]


def test_oom_retry_discards_partial_gradient_and_restores_rng():
    torch.manual_seed(57)
    model=torch.nn.Sequential(torch.nn.Linear(4,4),torch.nn.Dropout(.3),torch.nn.Linear(4,1))
    control=copy.deepcopy(model)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
    expected_optimizer=torch.optim.AdamW(control.parameters(),lr=1e-4)
    x=torch.arange(12,dtype=torch.float32).reshape(3,4)
    rng=torch.get_rng_state()
    expected=control(x).square().mean();expected.backward();expected_optimizer.step()
    torch.set_rng_state(rng)
    calls=[]
    def attempt(offload):
        calls.append(offload)
        loss=model(x).square().mean();loss.backward()
        if not offload:raise torch.OutOfMemoryError('injected after partial backward')
        return float(loss.detach())
    def cleanup():
        optimizer.zero_grad(set_to_none=True)
        torch.set_rng_state(rng)
    result,offload,errors=sample_with_oom_retry(attempt,cleanup)
    assert calls==[False,True] and offload and len(errors)==1
    assert result==float(expected.detach())
    assert not optimizer.state  # helper never commits an Adam step
    optimizer.step()
    assert all(torch.equal(a,b) for a,b in zip(model.parameters(),control.parameters()))
    for actual,reference in zip(optimizer.state.values(),expected_optimizer.state.values()):
        assert all(torch.equal(actual[k],reference[k]) for k in actual)


def test_second_oom_skips_without_optimizer_update_or_permanent_list():
    calls=[];cleanups=[]
    def attempt(offload):
        calls.append(offload);raise torch.OutOfMemoryError('injected')
    result,offload,errors=sample_with_oom_retry(attempt,lambda:cleanups.append(True))
    assert result is None and offload and calls==[False,True] and len(errors)==len(cleanups)==2
    # A subsequent sample (or next epoch) starts on the fast path again.
    result,offload,errors=sample_with_oom_retry(lambda used:42,lambda:None)
    assert result==42 and not offload and not errors


def test_non_oom_is_not_silently_skipped():
    with pytest.raises(ValueError,match='bad target'):
        sample_with_oom_retry(lambda _:(_ for _ in ()).throw(ValueError('bad target')),lambda:None)
