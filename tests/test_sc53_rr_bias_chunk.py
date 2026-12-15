import copy
import pytest
import torch
from multiflowdock.models.static_local_pairformer import _HeteroTriangleAttention


@pytest.mark.parametrize('train',[False,True])
def test_rr_bias_chunk_preserves_attention_and_backward(train):
    torch.manual_seed(38)
    old=_HeteroTriangleAttention(16,4,chunk_size=3).train(train)
    new=copy.deepcopy(old);new.bias_pair_chunk_size=11
    new.residue_query_chunk_size=4
    x=[torch.randn(5,13,16),torch.randn(5,5,16),torch.randn(13,13,16)]
    y=[t.detach().clone().requires_grad_() for t in x]
    x=[t.requires_grad_() for t in x]
    a,b=old(*x),new(*y)
    assert all(torch.allclose(u,v,atol=1e-6,rtol=1e-6) for u,v in zip(a,b))
    sum(t.square().mean() for t in a).backward();sum(t.square().mean() for t in b).backward()
    for u,v in zip(x,y):assert torch.allclose(u.grad,v.grad,atol=1e-7,rtol=1e-5)
    for u,v in zip(old.parameters(),new.parameters()):
        if u.grad is None:assert v.grad is None
        else:assert torch.allclose(u.grad,v.grad,atol=1e-6,rtol=1e-5)
