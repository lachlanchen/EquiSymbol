"""Check the paired loss without source text, training cases or images."""

import itertools
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from equisymbol.visual_dialogue.question_contrast import (
    CONTENT,
    STOPS,
    Branches,
    Fork,
    credit,
    margin,
    positions,
    score,
    select,
    validate,
)


def tree():
    # Common initial stroke. The first and second leaf have the
    # same inner edge. The third, shorter, leaf ends at this node.
    paths = [[4, 5, 0], [4, 5, 6, 0], [4, 0], [5, 0], [5, 6, 0], [2], [3]]
    return Branches.compile(
        NS(
            joint=NS(static=5),
            stops=(7, 9),
            path=np.array(list(itertools.chain(*paths)), dtype=np.uint16),
            offset=np.cumsum([0] + list(map(len, paths[:-1]))),
        )
    )


def test_boundaries():
    b = tree()
    assert b.pair(((0, 7), (2, 7))) == Fork(0, 1, (0, 1), (2,))
    assert b.pair(((1, 7), (1, 0, 9))) == Fork(1, 0, (7,), (2, 0, 1))
    assert b.pair(((0, 1, 7), (0, 0, 9))) == Fork(1, 2, (1,), (0,))
    assert b.pair(((7,), (9,))) == Fork(0, 0, (7,), (9,))
    assert b.pair(((0, 1, 7), (0, 1, 7))) is None
    assert b.pair(((0, 1, 7),)) is None
    with pytest.raises(ValueError):
        b.pair(((1, 2), (1, 2, 7)))
    with pytest.raises(ValueError):
        Branches({0: b"\0\0", 1: b"\0\0\0\1"}.items())


def test_sums_and_analytic_pullback():
    state = torch.tensor(
        [[4.0, 1.0, 2.0, 3.0, 2.0], [1.0, 20.0, 10.0, 2.0, 3.0]], dtype=torch.double
    )
    z = state.log().requires_grad_()
    p = Fork(0, 0, (0, 1), (3, 4))
    u = sum(float(state[0, i] * state[1, j]) for i in p.x for j in p.y)
    v = sum(float(state[1, i] * state[0, j]) for i in p.x for j in p.y)
    r = u / (u + v)
    assert r < 0.5 and score(z, p.index([[0], [3]])).item() < 0.25
    assert math.isclose(score(z, p).item(), (1 - r) ** 2)
    x = z + torch.tensor([[7.0], [-21.0]], dtype=z.dtype)
    x = x + torch.tensor([45.0, 45.0, 213.0, -17.0, -17.0], dtype=z.dtype)
    assert torch.allclose(margin(x, p), margin(z, p))
    assert score(torch.cat([z[:1], z[:1]]), p).item() == 0.25
    score(z, p).backward()
    exact = torch.zeros_like(z)
    for row in (0, 1):
        for branch, sign in ((p.x, 1), (p.y, -1)):
            w = state[row, list(branch)]
            exact[row, list(branch)] = (
                (-2 * r * (1 - r) ** 2) * (-1) ** row * sign * (w / w.sum())
            )
    torch.testing.assert_close(z.grad, exact, atol=2e-15, rtol=2e-15)
    assert z.grad[:, 2].count_nonzero() == 0
    assert torch.autograd.gradcheck(lambda w: score(w, p), z)


def test_causality_and_weighting():
    replies = ((99, 0, STOPS[1]), (99, STOPS[0]))
    positions0 = [1, 2, 3, 8, 9]
    assert positions([2, 4], replies, 5) == positions0
    states = torch.arange(10).view(2, 5, 1)
    assert select(states, [2, 4], replies).flatten().tolist() == positions0
    with pytest.raises(ValueError):
        positions([5, 1], replies, 5)
    raw = torch.zeros((5, 151936), dtype=torch.float64)
    raw[:, STOPS[0] + 1] = 4000.0
    raw[:, STOPS[1] + 1 :] = 5000.0
    raw.requires_grad_()
    p = Fork(1, 0, (0, 1), (STOPS[0],))
    base, measured = credit(raw, replies, p, "answer")
    assert math.isclose(float(base.detach()), 2 * math.log(CONTENT + 2))
    assert measured[1] == 0
    cost, index = credit(raw, replies, p, "index")
    assert math.isclose(float(cost.detach() - base.detach()), 0.5)
    assert index[1] == 0.5
    value, paint = credit(raw, replies, p, "paint")
    assert paint[1] == 0.5
    grad = torch.autograd.grad(value - base, raw)[0]
    assert grad.nonzero().tolist() == [[i, j] for i in [1, 4] for j in (0, 1, STOPS[0])]
    assert grad[1, 0] < 0 and grad[4, 0] > 0
    assert credit(raw[:3], replies[:1], None, "paint")[1][1] == 0


@pytest.mark.parametrize(
    "ids",
    [
        (),
        (1,),
        tuple([7] * 48 + [STOPS[0]]),
        (151644, STOPS[1]),
        (-1, STOPS[1]),
        (STOPS[1], STOPS[1]),
    ],
)
def test_malformed(ids):
    with pytest.raises(ValueError):
        validate((ids,))
