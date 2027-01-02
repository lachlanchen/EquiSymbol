"""Check all four possible choices, legitimate ambiguity and optimizer parity."""

import inspect
import math
import pytest
import torch
from research.reading_transfer import interaction
from research.visual_phrases import learning
from research.row_choices import loss


def test_all_four():
    z = torch.tensor(
        [[9.0, -7.0], [1.0, 1.0], [0.0, 0.0], [-1500.0, 1600.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    v = loss.competition(z)
    x, y = z.unbind(1)
    actual = torch.stack([x + y, x, y, torch.zeros_like(x)], 1)
    oracle = torch.logsumexp(actual, 1) - x - y
    torch.testing.assert_close(v, oracle)
    assert v[0] > 7 and v[1] < math.log(2) and v[3] == 1500.0
    assert torch.isfinite(v).all()
    old = torch.nn.functional.softplus(-z.sum(1))
    assert old[0] == old[1] and old[0] < 0.13
    g = torch.autograd.grad(v.sum(), z)[0]
    original = torch.autograd.grad(old.sum(), z)[0]
    assert torch.equal(g[2], original[2])
    assert g[0, 0] > -0.001 and g[0, 1] < -0.999


def test_aliases_with_shift():
    size = torch.tensor([[2, 6], [1, 6], [3, 4]])
    gold = torch.tensor([[0, 96], [192, -1], [1, -1]])
    scores = torch.zeros(3, 8 * 96, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        scores[0, 4 * 96] = math.log(5.0)
        scores[1, 3 * 96] = math.log(7.0)
    nll, aux, d = loss.losses(scores, size, gold, 1)
    earlier = interaction.losses(scores, size, gold, 1)
    assert torch.equal(d, earlier[2]) and torch.equal(nll, earlier[0])
    assert aux.item() == pytest.approx(math.log(7 / 2) + math.log(9 / 7))
    aux.backward()
    assert scores.grad[0, 2 * 96] == scores.grad[0, 3 * 96] < 0
    assert scores.grad[0, 4 * 96] > 0 and scores.grad[1, 3 * 96] < 0
    assert scores.grad[2].count_nonzero() == 0
    assert scores.grad[0, :192].count_nonzero() == 0


def test_unpaired_and_bad_geometry():
    args = (
        torch.randn(2, 6 * 96),
        torch.tensor([[1, 4], [2, 3]]),
        torch.tensor([[2], [1]]),
    )
    for a, b in zip(loss.losses(*args, 0), interaction.losses(*args, 0), strict=True):
        assert torch.equal(a, b)
    with pytest.raises(RuntimeError):
        loss.losses(*args, 1)
    with pytest.raises(ValueError):
        loss.losses(*args, 2)


def test_only_one_training_change():
    import ast

    before = inspect.getsource(learning.train).replace("interaction.losses", "losses")
    assert ast.dump(ast.parse(before)) == ast.dump(
        ast.parse(inspect.getsource(loss.train))
    )
