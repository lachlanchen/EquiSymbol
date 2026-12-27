"""The update, padding, visibility, and paired supervision in the actual model."""

import numpy as np
import pytest
import torch

from equisymbol.branches import network as original
from equisymbol.candidate_feedback.network import (
    edges,
    erase,
    read,
    predictive_loss,
    Reading,
)
from equisymbol.ink_span.context import Reader
from research.candidate_feedback.fit import partners


def model(depth=3):
    torch.manual_seed(256)
    r = Reader(9, depth=depth).eval()
    r.marker.normal_()
    return r


def test_exact_support():
    schedule = original.plan([[4, 1, 2, 3], [1, 1, 1, 1, 2]])
    rows, _ = schedule.tensors("cpu")
    mask = edges(rows, "relay")
    weights = mask.softmax(-1)
    for i, page in enumerate(rows):
        n = page[:, 3] == 0
        names = (page[:, 3] > 0) & (page[:, 0] == -3)
        torch.testing.assert_close(
            weights[i, 0, n][:, names].sum(1), torch.full((int(n.sum()),), 1 / 9)
        )
        assert not weights[i, 0, n][:, ~(n | names)].any()
        for j in (1, 2, 3):
            owned = page[:, 3] == j
            assert not weights[i, 0, owned][:, ~(n | owned)].any()
        assert torch.isfinite(weights[i]).all()
    values = edges(rows, "open")
    assert values[0, 0, 0, :].all()
    assert not values[0, 0, 8, 12:].any()
    cut = edges(rows, "relay", hide="question").softmax(-1)
    assert cut[0, 0, :, 1].sum().item() == 0
    assert abs(cut[0, 0, 0, 8:].sum().item() - 1 / 9) < 1e-6


@pytest.mark.parametrize("kind", ["shared", "full"])
def test_controls(kind):
    r = model(1)
    plan = original.plan([[4, 1, 2, 3], [2, 3, 1, 2, 1]], kind)
    x = torch.randn(plan.cells, 768)
    for hide in ("none", "passage", "question"):
        prev = original.score(r, x, plan, hide)
        current = read(r, x, plan, kind, hide=hide)
        assert torch.equal(prev, current.scores)


@torch.no_grad()
def test_reversal_and_replication():
    r = model()
    a, b, c = torch.randn(6, 768), torch.randn(3, 768), torch.randn(4, 768)

    def choose(*options):
        s = original.plan([[4, 2, *map(len, options)]])
        return read(r, torch.cat([a, *options]), s, "relay").scores[0]

    y = choose(b, c)
    assert y[0] != y[1]
    torch.testing.assert_close(y.flip(0), choose(c, b), atol=3e-6, rtol=1e-5)
    torch.testing.assert_close(y.repeat(2), choose(b, c, b, c), atol=3e-6, rtol=1e-5)


def test_gradient_latency():
    for step, expected in [(1, False), (2, False), (3, True)]:
        r = model(step)
        s = original.plan([[3, 3, 3, 3]])
        x = torch.randn(12, 768, requires_grad=True)
        score = read(r, x, s, "relay").scores[0, 0]
        grad = torch.autograd.grad(score, x)[0]
        assert bool(grad[-3:].any()) == expected
        assert grad[-6:-3].any()


def test_mask():
    r = model()
    s = original.plan([[11, 1, 3, 2], [1, 1, 1, 1], [2, 2, 1, 1]])
    z = erase(s, np.random.default_rng(253))
    assert z.sum(1).tolist() == [3, 1, 1] and np.all(s.rows[:, :, 4][z] == 1)
    assert np.ptp(np.flatnonzero(z[0])) == 2
    x = torch.randn(s.cells, 768, requires_grad=True)
    masked = read(r, x, s, "relay", erased=z)
    grad = torch.autograd.grad(masked.scores.sum(), x)[0]
    assert not grad[s.rows[:, :, 0][z]].any()
    assert grad.any()
    with pytest.raises(ValueError):
        read(r, x, s, "relay", hide="question", erased=z)


def test_contrast():
    valid = torch.tensor([[True, True, False]])

    def inp(vals):
        scores = torch.tensor([vals + [-torch.inf]], requires_grad=True)
        return Reading(scores, torch.ones(1, 3, 7, requires_grad=True), valid)

    teacher, good, bad = inp([8.0, 4.0]), inp([-1.0, -5.0]), inp([-2.0, -4.0])
    assert predictive_loss(good, teacher)[1].item() == 0
    h, p = predictive_loss(bad, teacher)
    assert p.item() == 1 and h.item() == 0
    (p + h).sum().backward()
    assert torch.isfinite(bad.scores.grad).all() and bad.scores.grad[0, 2] == 0
    assert teacher.scores.grad is None and teacher.states.grad is None


def test_other_paper():
    rows = [
        dict(
            id="a",
            doc="b",
            choice=1,
            genre="d",
            face=i,
            source=str(i),
            widths=[2 + i, 1, 1, 2],
            offset=i * 40,
        )
        for i in (0, 1)
    ]
    table = partners(rows)
    assert table[40] is rows[0] and table[0] is rows[1]
    with pytest.raises(AssertionError):
        partners([rows[0], dict(rows[1], doc="c")])
