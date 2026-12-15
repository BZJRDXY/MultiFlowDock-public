import torch

from multiflowdock.dynamic_v2 import equiformer_v3 as equiformer


def test_sample_tiling_retains_edge_order_and_gradients(monkeypatch):
    monkeypatch.setattr(equiformer, 'S2_EDGE_CHUNK', 3)
    values = torch.arange(7., requires_grad=True)
    scalars = torch.arange(7., requires_grad=True)
    chunks = []

    def activation(x, s):
        chunks.append(len(x))
        return x.square() * s.sigmoid()

    route = False
    apply = equiformer._sample_edge_activation(activation, lambda: route)
    normal = apply(values, scalars)
    normal_grads = torch.autograd.grad(normal.sum(), (values, scalars))
    assert chunks == [7]
    chunks.clear()
    route = True
    tiled = apply(values, scalars)
    tiled_grads = torch.autograd.grad(tiled.sum(), (values, scalars))
    assert chunks[:3] == [3, 3, 1]
    torch.testing.assert_close(normal, tiled, rtol=0, atol=0)
    for original, result in zip(normal_grads, tiled_grads, strict=True):
        torch.testing.assert_close(original, result, rtol=0, atol=0)
