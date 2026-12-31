import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from equisymbol.ink_overlap import conditional, select, utilities
from equisymbol.review_objective import marginal
from equisymbol.window_reader import Reading, windows
from research.review_reading.study import sites, answers


def test_every_interval_utility():
    rng = np.random.default_rng(221)
    for n in range(1, 14):
        for h in range(1, n + 1):
            addr = [(i, j) for i in range(n) for j in range(i + 1, min(i + h, n) + 1)]
            w = rng.integers(0, 16, size=len(addr))
            w[0] += 1
            denom = int(w.sum())
            x = np.zeros((n, h))
            for (a, b), z in zip(addr, w, strict=True):
                x[a, b - a - 1] = z / denom
            u = utilities(x)
            for a, b in addr:
                expected = sum(
                    Fraction(
                        2 * int(z) * max(0, min(b, j) - max(a, i)),
                        (b - a + j - i) * denom,
                    )
                    for (i, j), z in zip(addr, w, strict=True)
                )
                assert abs(u[a, b - a - 1] - float(expected)) < 4e-15
            best, option = select(x)
            assert (
                abs(best.mass - float(x.max())) < 1e-15
                and option.utility >= best.utility
            )


def test_visual_action_can_have_zero_point_probability():
    # The two halves are equally likely. The entire two-mark reply has higher utility.
    m, u = select([[0.5, 0], [0.5, 0]])
    assert (m.start, m.stop, m.utility) == (0, 1, 0.5)
    assert (u.start, u.stop, u.mass, u.utility) == (0, 2, 0.0, 2 / 3)


def test_failure():
    for bad in ([[1.1]], [[0.9, -0.1], [0.2, 0]], [[0.5, 0.5]], [[0], [np.nan]], []):
        with pytest.raises(ValueError):
            utilities(bad)


def test_pixel_ownership():
    n, q, h = 2264, 34, 96
    parts = windows(n, q)
    views = []
    for w in parts:
        logits = np.full((w.size + q, h), -np.inf)
        for i in range(w.first, w.stop):
            logits[i + q - w.origin, : min(h, n - i)] = 0.0
        views.append((0.83, logits.ravel()))
    x, s = conditional(parts, q, views, h)
    assert abs(s - 0.83) < 1e-14
    for w in parts:
        assert abs(x[w.first : w.stop, :].sum() - (w.stop - w.first) / n) < 5e-15


def test_conditional_sums_and_owner_offsets():
    r = windows(2, 1)
    raw = [-np.inf, -np.inf, 0, math.log(3), math.log(6), -np.inf]
    p, s = conditional(r, 1, [(4.0, raw)], 2)
    np.testing.assert_allclose(p, [[0.1, 0.3], [0.6, 0]])
    assert s == 4.0
    with pytest.raises(ArithmeticError):
        conditional(r, 1, [(4.0, [0] * 6)], 2)


@pytest.mark.parametrize("kind", ["negative", "answer", "weak"])
def test_weak_gradient(kind):
    logits = torch.tensor(
        [[0.0, math.log(2.0)], [math.log(2.0), math.log(4.0)]],
        requires_grad=True,
        dtype=torch.double,
    )
    odds = torch.tensor(
        [math.log(4.0), math.log(1.0)], requires_grad=True, dtype=torch.double
    )
    language = logits * 0.0
    labels = (
        torch.tensor([[0, -1], [1, -1]]) if kind == "answer" else torch.full((2, 2), -1)
    )
    prior = torch.log(torch.tensor([0.5, 0.5], dtype=torch.double))
    out, _ = marginal(
        Reading(logits, odds, language),
        prior,
        torch.tensor([[0, 1]]),
        labels,
        torch.tensor([0]),
        torch.tensor([kind != "negative"]),
    )
    support = (odds + prior).exp()
    total = 1 + support.sum()
    probability = {
        "negative": 1 / total,
        "answer": (support * torch.softmax(logits, dim=1).diag()).sum() / total,
        "weak": support.sum() / total,
    }[kind]
    loss = -probability.log()
    assert abs(float(loss - out)) < 1e-14
    estimated = torch.autograd.grad(out.sum(), (logits, odds), retain_graph=True)
    direct = torch.autograd.grad(loss + 0 * logits.sum(), (logits, odds))
    for a, b in zip(estimated, direct):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-14)


def test_each_address_once():
    row = dict(
        context="ABaba ABaba",
        answers=dict(text=["AB", "AB", "ba", " "], answer_start=[0, 0, 1, 5]),
    )
    assert len(answers(row)) == 3 and sites(row) == [(0, 2), (3, 5), (9, 11)]
