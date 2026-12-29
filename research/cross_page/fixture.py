"""Exhaust positions, ties, caps and all alternatives of a small useful question."""

from itertools import product
import math
import numpy as np
import torch
from equisymbol import cross_page as page
from equisymbol.ink_span import interval


def local():
    lengths = [1, 5, 7, 128, 129, 211]
    q = [2, 4, 3, 7, 9, 5]
    n = [j + k + 3 for j, k in zip(q, lengths)]
    seq = max(n)
    rng = torch.Generator().manual_seed(205)
    z = torch.randn(len(n), seq, page.D, generator=rng)
    ends = torch.randint(-6, 5, (len(n), seq, 2), generator=rng).float()
    ends[1].zero_()
    ends[4, 11, 0] = 1000
    ends[4, 11 + 128, 1] = 1000
    result = page.proposals(
        z, ends, torch.tensor(n), torch.tensor(q), max(lengths), torch.ones(len(n))
    )
    drift = 0.0
    for k, m in enumerate(lengths):
        a = q[k] + 2
        x, y = ends[k, a : a + m].double().numpy().T
        first, last, score = interval.interval(x, y)
        addresses = [
            (x[i] + y[j], i, j + 1) for i in range(m) for j in range(i, min(i + 128, m))
        ]
        winner, low, high = max(addresses, key=lambda trip: trip[0])
        assert first == low == int(result.start[k]) and last == high == int(
            result.stop[k]
        )
        assert winner == score == float(result.score[k])
        norm = math.log(math.fsum(math.exp(s - winner) for s, _, _ in addresses))
        drift = max(drift, abs(norm + float(result.log_p[k])))
        torch.testing.assert_close(result.summary[k, 0 : page.D], z[k, 0])
        torch.testing.assert_close(
            result.summary[k, page.D : 2 * page.D], z[k, a + low]
        )
        torch.testing.assert_close(
            result.summary[k, 2 * page.D : 3 * page.D], z[k, a + high - 1]
        )
        torch.testing.assert_close(
            result.summary[k, 3 * page.D : 4 * page.D], z[k, a + low : a + high].mean(0)
        )
    assert torch.isfinite(result.summary).all() and drift < 1e-10
    assert (
        result.start[1] == 0
        and result.stop[1] == 1
        and result.stop[4] - result.start[4] <= 128
    )
    return dict(lengths=lengths, found=len(n), log_error=drift)


def exact():
    rng = torch.Generator().manual_seed(712)
    targets = torch.rand(3, 4, 3, dtype=torch.float64, generator=rng)
    logits = torch.randn(
        3, 4, 3, dtype=torch.float64, generator=rng, requires_grad=True
    )
    valid = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 0]], dtype=torch.bool)
    targets[:, :, 0] = torch.tensor([[1, 0, 1, 0], [0, 1, 1, 1], [0, 0, 0, 1]])
    cost, _, _ = page.loss(logits, targets, valid)
    grad = torch.autograd.grad(cost, logits)[0]
    reference = 0.0
    pull = np.zeros(logits.shape)
    raw = logits.detach().numpy()
    y = targets.numpy()
    for u in range(len(y)):
        hits = [j for j in range(4) if y[u, j, 0] and valid[u, j]]
        legal = [j for j in range(4) if valid[u, j]]
        normal = math.fsum(math.exp(raw[u, j, 0]) for j in legal)
        good = math.fsum(math.exp(raw[u, j, 0]) for j in hits)
        if hits:
            reference -= math.log(good / normal) / 2
            for j in legal:
                pull[u, j, 0] += (
                    math.exp(raw[u, j, 0]) / normal
                    - (math.exp(raw[u, j, 0]) / good if j in hits else 0)
                ) / 2
        for j, k in product(legal, range(3)):
            w = [1, 0.25, 0.25][k] / int(valid.sum())
            p = 1 / (1 + math.exp(-raw[u, j, k]))
            v = y[u, j, k]
            reference += w * (-v * math.log(p) - (1 - v) * math.log(1 - p))
            pull[u, j, k] += w * (p - v)
    diff = abs(cost.item() - reference)
    error = float(np.max(np.abs(grad.numpy() - pull)))
    assert max(diff, error) < 2e-14
    absent = targets.clone()
    absent[:, :, 0] = 0
    total, _, group = page.loss(logits, absent, valid)
    assert (
        float(group.detach()) == 0.0
        and torch.isfinite(torch.autograd.grad(total, logits)[0]).all()
    )
    assert page.decide(torch.tensor([[0.0, 1.0, -3.0], [0.0, 3.0, 0.0]])) == 0
    return dict(cost=reference, objective_error=diff, gradient_error=error)


def all_checks():
    return dict(interval=local(), loss=exact())
