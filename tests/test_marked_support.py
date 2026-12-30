"""Exact action comparisons and gradients of the visual rationale objectives."""

from itertools import product
import math
import numpy as np
import pytest
import torch
from equisymbol import marked_support as model
from research.marked_evidence.train import distributed


def exact(a, limit):
    # Cross multiply in integers. Iterate start first, then length.
    best = -1
    denominator = 1
    for i in range(len(a)):
        for j in range(i + 1, min(i + limit, len(a)) + 1):
            m = sum(a[i:j]) ** 2
            if m * denominator > best * (j - i):
                best, denominator = m, j - i
                winner = i, j
    return winner


def test_decoder():
    checked = 0
    for n in range(1, 7):
        for a in product((0, 1, 2), repeat=n):
            if sum(a) not in [1, 2, 4, 8]:
                continue
            p = np.array(a) / sum(a)
            for limit in {1, 3, n}:
                actual = model.select(p, limit)
                i, j = exact(a, limit)
                assert (actual.start, actual.stop) == (i, j)
                assert actual.mass == sum(p[i:j])
                assert math.isclose(actual.utility, actual.mass / math.sqrt(j - i))
                checked += 1
    assert checked > 640


def test_equal_and_long():
    x = model.select([0.5, 0.0, 0.0, 0.5])
    assert x.gap == 0 and x.start == 0 and x.stop == 1
    for n in (1, 3, 16, 4095, 4096):
        p = np.zeros(n)
        for size in {1, min(255, n), min(256, n)}:
            p.fill(0.0)
            p[-size:] = 1.0 / size
            r = model.select(p)
            assert r.start == n - size and r.stop == n and math.isclose(r.mass, 1)


def test_limits():
    for y in (
        [],
        [0.1],
        [float("nan")],
        [1.1, -0.1],
        [0.0, 0.0],
        [[0.5, 0.5]],
        np.ones(4097) / 4097,
    ):
        with pytest.raises(ValueError):
            model.select(y)
    for limit in (0, 257, False, 2.0):
        with pytest.raises(ValueError):
            model.select([1], limit)


@pytest.mark.parametrize("arm", ["flat", "root"])
def test_rule(arm):
    logits = torch.tensor(
        [[1.0, -2.0, 4.0, -1e9], [2.0, 3.0, 0.0, -1.0], [1.0, 1.0, 0.0, -1e9]],
        dtype=torch.double,
        requires_grad=True,
    )
    labels = torch.tensor([[0, 2, 3, 2], [1, 4, -1, 0], [-1, -1, -1, 2]])
    got = distributed(logits, torch.arange(4), labels, arm)
    factor = torch.tensor(
        [math.sqrt(2) / 8, math.sqrt(3) / 8, 0.0] if arm == "root" else [1.0, 1.0, 0.0],
        dtype=torch.double,
    )
    uniform = torch.tensor(
        [[0.5, 0.5, 0, 0], [0, 1 / 3, 1 / 3, 1 / 3], [0.0, 0.0, 0.0, 0.0]],
        dtype=torch.double,
    )
    ref = -(logits.log_softmax(1) * uniform).sum(1) * factor
    torch.testing.assert_close(ref, got)
    (grad,) = torch.autograd.grad(got.sum(), logits)
    torch.testing.assert_close(grad, (logits.softmax(1) - uniform) * factor[:, None])
    assert torch.isfinite(grad).all()


def test_decision_can_differ():
    # A one-glyph citation or a disjoint sixteen-glyph citation. Long one more likely.
    p = np.zeros(64)
    p[0] = 0.45
    p[-16:] = 0.55 / 16
    assert model.select(p).stop == 1
    p[-16:] *= 4
    root = model.select(p / p.sum())
    assert (root.start, root.stop) == (48, 64)
    assert math.isclose(root.utility * p.sum(), 0.55)
