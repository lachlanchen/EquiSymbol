import torch
import pytest
from radial.stream_language import StreamLM, LanguageConfig
from radial.stream_bound_context import BoundedFactors, fill, continuations, BoundedContext
from radial.stream_contextual import Context


def test_proposal_order_bound():
    han = list(range(8))
    z = torch.arange(8, dtype=torch.float)
    selected, other = fill(han, z, torch.zeros(3), [0] * 8, [1, 0, 3, 1], 5)
    assert selected == (1, 0, 3, 7, 6)
    assert abs(other - (5 - 0.75 * torch.log(torch.tensor(3.0)).item())) < 1e-6
    selected, other = fill(han, z * 0, torch.zeros(3), [0] * 8, [2], 3)
    assert selected == (2, 0, 1)
    with pytest.raises(ValueError):
        fill(han, z, torch.zeros(3), [0] * 8, [8], 5)


def test_strict_bound_does_not_break_ties():
    for v in (-0.1, 0, 0.1):
        f = BoundedFactors(("书",), (v,), (0.0,), (0.0,), "书", 0.0)
        assert f.certificate()["strict"] == (v > 0)


@pytest.mark.parametrize("n_kv", [2, 4])
@torch.inference_mode()
def test_rectangular_branch(n_kv):
    torch.manual_seed(50)
    m = StreamLM(
        LanguageConfig(
            width=32, heads=4, depth=4, kv=n_kv, context=16, hidden=40, vocabulary=120, repeat=1
        )
    ).eval()
    obj = BoundedContext.__new__(BoundedContext)
    obj.language = m
    keys = obj.keys = m.dic().detach()
    obj.device = keys.device
    hist = {}
    q = torch.tensor([[12, 3, 7, 2, 6]])
    z = m.states(q, keys=keys, cache=hist)
    initial = z[0, -1] @ keys.T
    ids = torch.tensor([[9, 11, 12], [13, 14, 15], [9, 48, 40]])
    joined = torch.cat([q.expand(3, -1), ids], dim=1)
    result = continuations(m, hist, keys, ids)
    torch.testing.assert_close(result, m.states(joined, keys)[:, -3:])
    assert all(row[0].shape[2] == 5 for row in hist.values())
    for tail in [(), (1, 2, 3)]:
        words = [(6,), (7, 8), (1, 3, 4)]
        for target in (words, words[:1]):
            args = hist, initial, target, tail
            observed = torch.tensor(obj._terms(*args))
            torch.testing.assert_close(observed, torch.tensor(Context._terms(obj, *args)))
