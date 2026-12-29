"""Small exact laws for uncertain placement of adjacent marks."""

from itertools import product
from math import fsum

import torch
from torch.nn import functional as F
from research.reading_reflow import objective as r


def labels(xs, n, arm="region"):
    pts = torch.tensor([[[2 * i + 1.0, 6.0] for i in xs]])
    return r.regions(pts, n, arm)


def test_disjoint_closest_bin():
    for count in range(1, 11):
        for mask in range(1, 1 << count):
            xs = [i for i in range(count) if mask >> i & 1]
            ix, m = labels(xs, count)
            for t in range(count):
                nearest = min(abs(t - i) for i in xs)
                winners = [j for j, left in enumerate(xs) if abs(t - left) == nearest]
                got = torch.nonzero((ix == t) & m)
                if nearest <= 1 and len(winners) == 1:
                    assert got.size(0) == 1 and got[0, 1] == winners[0]
                else:
                    assert len(got) == 0


def test_sum_over_exclusive_placements_and_score_gradient():
    probs = torch.tensor([[0.3, 0.45, 0.6, 0.8, 0.4, 0.1, 0.35]], dtype=torch.double)
    odds = torch.logit(probs).requires_grad_()
    b, m = labels([1, 5], 7)
    given = torch.tensor([[[0.5, 0.8, 0.7], [0.95, 0.3, 0.6]]], dtype=torch.double)
    loc = odds[:, b[0]]
    cost = r.collect(odds, loc, given.log(), m)
    paths = []
    posterior = torch.zeros_like(odds)
    # Each hit either passes or fails the required mark and geometry.
    for word in product((0, 1), repeat=7):
        if sum(word) != 2 or sum(word[:3]) != 1 or sum(word[4:]) != 1:
            continue
        weight = given[0, 0, word.index(1)] * given[0, 1, word.index(1, 4) - 4]
        for val, p in zip(word, probs[0]):
            weight = weight * (p if val else 1.0 - p)
        posterior += torch.tensor([word]) * weight
        paths.append(weight)
    assert len(paths) == 9
    z = fsum(paths)
    assert abs((-cost).exp().item() - z) < 1e-15
    cost.backward()
    torch.testing.assert_close(odds.grad, probs - posterior / z, rtol=1e-13, atol=1e-15)


def test_softmax_is_conditional_on_an_ink_event():
    g = torch.tensor([[[-840.0, 0.0, 0.125, 28.0, 720.0]]], dtype=torch.double)
    z = torch.tensor([0.4, -0.2, 0.7], dtype=g.dtype).expand(*g.shape, 3)
    log = torch.stack([r.naming(g, z, torch.tensor([[i]])) for i in range(4)])
    assert torch.isfinite(log).all()
    torch.testing.assert_close(log.exp().sum(0), torch.ones_like(g))
    torch.testing.assert_close(log[0].exp(), g.sigmoid())
    torch.testing.assert_close(
        log[1:].exp().movedim(0, -1), (-g).sigmoid()[..., None] * z.softmax(-1)
    )


def test_point_is_exactly_one_binary_label_per_bin():
    y = torch.tensor([[1.0, 0.0, 0.0, 1.0, 0.0, 1.0]])
    centers = torch.nonzero(y[0]).flatten().tolist()
    ix, m = labels(centers, 6, "point")
    odds = torch.tensor([[-42.0, 4.0, 0.11, 25.0, -0.3, 0.36]])
    cost = r.collect(odds, odds[:, ix[0]], torch.zeros_like(ix, dtype=odds.dtype), m)
    torch.testing.assert_close(
        cost[0], F.binary_cross_entropy_with_logits(odds, y, reduction="sum")
    )
