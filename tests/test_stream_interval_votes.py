import math
import pytest
import torch
from torch.nn import functional as F
from radial.stream_glance import Selector
from radial.stream_image_pointer import Page, marginal
from radial.stream_interval_votes import Votes, fields, evidence, auxiliary, W


def literal(u, w, labels, sizes):
    law, aux = [], []
    for row, sites, (q, p) in zip(u, labels.tolist(), sizes.tolist(), strict=True):
        e, a = [], []
        for s in range(q, q + p):
            for d in range(min(w, q + p - s)):
                points = []
                cost = []
                for k in range(d + 1):
                    v = row[s + k]
                    left = v[1 : w + 1].softmax(0)[k]
                    r = v[w + 1 :].softmax(0)[d - k]
                    points.append(v[0] + torch.log(w * left) + torch.log(w * r))
                    cost.append(-F.logsigmoid(v[0]) - 0.5 * torch.log(left * r))
                e.append(sum(points) / len(points))
                if s * w + d in sites:
                    a.append(sum(cost) / len(cost))
        law.append(torch.stack(e))
        aux.append(sum(a) / len(a) - F.logsigmoid(-row[q : q + p, 0]).mean())
    return torch.cat(law), torch.stack(aux)


@pytest.mark.parametrize("w", [1, 3, 7, 96])
def test_ragged_value_and_gradient(w):
    torch.manual_seed(109)
    z = torch.randn(3, 15, 1 + 2 * w, requires_grad=True, dtype=torch.float64)
    labels = torch.tensor(
        [[2 * w + min(w - 1, 5), 6 * w, -1], [5 * w, -1, -1], [w, 3 * w + min(w - 1, 1), 7 * w]]
    )
    sizes = torch.tensor([[2, 8], [5, 1], [1, 11]])
    x = fields(z, w)
    all_scores = evidence(*x).view(3, -1, w)
    expected, extra = literal(z, w, labels, sizes)
    valid = torch.zeros_like(all_scores, dtype=torch.bool)
    for j, (q, n) in enumerate(sizes.tolist()):
        for s in range(q, q + n):
            valid[j, s, : q + n - s] = True
    y = all_scores[valid]
    costs = auxiliary(*x, sizes, labels)
    torch.testing.assert_close(y, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(costs, extra, rtol=1e-12, atol=1e-12)
    u = torch.randn_like(y)
    v = torch.randn_like(costs)
    g = torch.autograd.grad((y * u).sum() + (costs * v).sum(), z)[0]
    other = torch.autograd.grad((expected * u).sum() + (extra * v).sum(), z)[0]
    torch.testing.assert_close(g, other, rtol=1e-12, atol=1e-12)
    for i, (q, n) in enumerate(sizes):
        assert not g[i, :q].any() and not g[i, q + n :].any()


def test_uniform_membership_and_longest_print():
    b = torch.zeros(2, 101, 1 + 2 * W, dtype=torch.bfloat16)
    x = fields(b)
    assert evidence(*x).abs().max() < 2e-6
    s = torch.tensor([[5, 96], [2, 99]])
    labels = torch.tensor([[6 * W - 1], [100 * W]])
    y = auxiliary(*x, s, labels)
    assert y.dtype == torch.float32
    torch.testing.assert_close(y, torch.full_like(y, math.log(4 * W)))


@pytest.mark.parametrize("d", [[-2], [-1], [0], [W + 5], [7 * W]])
def test_bad_ends(d):
    with pytest.raises(RuntimeError):
        auxiliary(*fields(torch.zeros(1, 8, 193)), torch.tensor([[1, 5]]), torch.tensor([d]))


def test_training_reduces_to_old_reader_and_restores_without_labels():
    torch.manual_seed(53)
    parent = Selector("shift")
    rng = torch.random.get_rng_state()
    layer = Votes(parent)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert sum(p.numel() for p in layer.parameters()) == 394211
    assert sum(p.numel() for p in layer.vote.parameters()) == 12545
    assert math.isclose(layer.vote.weight.std().item(), 0.02, rel_tol=0.04)
    assert layer.vote.bias.count_nonzero() == 0
    assert torch.equal(layer.vote.weight, Votes(Selector("shift")).vote.weight)
    q = torch.tensor([[2, 13], [3, 18]])
    source = Page(
        torch.randint(1, 9, (2, 22)), torch.randint(0, 256, (2, 22, 18), dtype=torch.uint8), None, q
    )
    bank = torch.rand(9, 256)
    labels = torch.tensor([[2 * W + 1, -1], [5 * W, 7 * W + 10]])
    state = torch.random.get_rng_state()
    previous = parent(source, bank)
    torch.random.set_rng_state(state)
    y, c = layer.supervise(source, bank, labels, "teach")
    assert torch.equal(previous, y)
    torch.random.set_rng_state(state)
    z, d = layer.supervise(source, bank, labels, "vote")
    assert torch.equal(d, c) and not torch.equal(y, z)
    assert torch.equal(y.isfinite(), z.isfinite())
    (marginal(z, labels) + d).sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in layer.parameters())
    assert layer.vote.weight.grad.norm() > 0
    layer.eval()
    off, on = layer.predict_both(source, bank)
    assert torch.equal(layer(source, bank), on) and torch.equal(parent(source, bank), off)
