from types import SimpleNamespace
import torch
from multiflowdock.dynamic_v2.recovery import quarantine_batches


def packed(uid):
    return SimpleNamespace(inputs={"sample_uid": [uid]})


def test_excluded_slot_preserves_healthy_sample_and_normalization():
    rows = list(quarantine_batches(iter(map(packed, ["bad", "good", "next", "last"])),
                                   0, 2, {"bad"}))
    assert [r[0] for r in rows] == [0, 1, 2, 3]
    assert [r[2] for r in rows] == [0, 1, .5, .5]
    assert rows[0][1].inputs["sample_uid"] == ["good"]
    assert rows[0][3:] == (["good"], ["bad"])


def test_all_excluded_group_advances_original_offset():
    rows = list(quarantine_batches(iter(map(packed, ["a", "b", "c"])), 4, 2, {"a", "b"}))
    assert rows[0][:3] == (5, None, 0)
    assert rows[1][0] == 6 and rows[1][2] == 1


def test_two_rank_masking_gives_mean_of_only_healthy_gradients(monkeypatch):
    import torch.distributed as dist
    ids = [["bad", "a"], ["b", "c"]]
    def gather(output, local):
        output[:] = ids
    monkeypatch.setattr(dist, "all_gather_object", gather)
    monkeypatch.setattr(dist, "broadcast_object_list", lambda data, src: data.__setitem__(0, packed("a")))
    grads = []
    for rank in range(2):
        weight = torch.tensor(1., requires_grad=True)
        rows = quarantine_batches(iter(map(packed, ids[rank])), 0, 2, {"bad"}, rank, 2)
        for _, p, scale, active, excluded in rows:
            value = {"a": 2., "b": 3., "c": 5.}[p.inputs["sample_uid"][0]]
            (weight * value * scale).backward()
        grads.append(weight.grad)
    torch.testing.assert_close(sum(grads) / 2, torch.tensor(10 / 3))
