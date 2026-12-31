"""Dense reference, gradients and patch checks for variable-length quotations."""

import pytest
import torch
from torch import nn

from equisymbol.long_quotes import LowRank, across, score


def given(lengths, width, seed=3):
    torch.manual_seed(seed)
    n = max(lengths)
    shape = (len(lengths), n)

    def x(*size):
        return torch.randn(*size, dtype=torch.float64, requires_grad=True)

    return (
        x(*shape),
        x(*shape),
        x(*shape, 3),
        x(*shape, 3),
        x(width),
        x(*shape),
        x(*shape).exp(),
        torch.tensor(lengths),
    )


def dense(a, b, q, k, bias, g, r, n, targets):
    totals = []
    scores = []
    modes = []
    w = len(bias)
    for row, size in enumerate(n.tolist()):
        table = {}
        for i in range(size):
            for j in range(i, size):
                link = (
                    q[row, i].dot(k[row, j]) * q.size(-1) ** -0.5 + bias[j - i]
                    if j - i < w
                    else g[row, i] - r[row, i + w : j].sum()
                )
                table[i, j + 1] = a[row, i] + b[row, j] + link
        totals.append(torch.stack(list(table.values())).logsumexp(0))
        mass = [table[t] for t in targets[row]]
        scores.append(torch.stack(mass).logsumexp(0))
        modes.append(max(table, key=table.get))
    return torch.stack(totals), torch.stack(scores), modes


@pytest.mark.parametrize(
    "width,lengths",
    [(7, [1, 6, 7]), (7, [1, 2, 7, 8]), (3, [1, 5, 6, 11]), (1, [1, 4, 13])],
)
def test_dense(width, lengths):
    params = given(lengths, width)
    law = score(*params)
    sets = [sorted(set([(0, size), (size - 1, size), (0, 1)])) for size in lengths]
    targets = torch.tensor([z + [(-1, -1)] * (3 - len(z)) for z in sets])
    total, value, best = dense(*params, sets)
    losses = law.loss(targets)
    torch.testing.assert_close(losses.double(), total - value, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(law.log_total().double(), total, atol=2e-6, rtol=2e-6)
    got = law.best()
    assert best == list(zip(got.start.tolist(), got.stop.tolist()))
    ref = torch.autograd.grad((total - value).sum(), params[:-1], allow_unused=True)
    actual = torch.autograd.grad(losses.sum(), params[:-1], allow_unused=True)
    for grad, check in zip(actual, ref, strict=True):
        if check is not None:
            assert torch.isfinite(grad).all()
            torch.testing.assert_close(grad, check, atol=2e-6, rtol=2e-6)


def test_inclusive_edge_and_tail_ties():
    band = torch.ones((1, 260, 96))
    v = torch.zeros((1, 260))
    a, b, c, d = [v.clone() for _ in range(4)]
    c[0, [5, 6]] = 3.0
    b[0, [242, 245]] = 2.0
    law = across(band, a, b, c, d, torch.tensor([260]))
    x = law.best()
    assert (int(x.start), int(x.stop)) == (5, 243)
    limited = law.best(limited=True)
    assert not limited.start.item() and limited.stop.item() == 1
    law.band[0, 2, 95] = 5.0
    assert int(law.best().stop) == 98


def test_interval_counts_and_crossing_cost():
    n = 4096
    z = torch.zeros(1, n)
    band = z[:, :, None].expand(-1, -1, 96).clone()
    end = torch.arange(n)[:, None] + torch.arange(96)
    band[0, end >= n] = -torch.inf
    mask = torch.tensor([n])
    law = across(band, z, z, z, z, mask)
    assert law.log_total().exp().item() == pytest.approx(n * (n + 1) / 2, rel=1e-6)
    t = torch.tensor([[[0, n]]])
    cost = across(band, z, z, z, z + 0.03, mask)
    assert (cost.loss(t) - cost.log_total()).item() == pytest.approx(
        (n - 97) * 0.03, abs=1e-5
    )


def test_rank_update_merges_without_extra_layers():
    torch.manual_seed(8)
    layer = nn.Linear(22, 36).requires_grad_(False)
    sample = torch.randn(2, 31, 22)
    base = layer(sample)
    block = LowRank(layer)
    assert torch.equal(block(sample), base)
    with torch.no_grad():
        block.up.weight.normal_(std=0.01)
    forecast = block(sample)
    assert not torch.equal(forecast, base)
    anew = block.merge()
    assert isinstance(anew, nn.Linear)
    torch.testing.assert_close(anew(sample), forecast)
