"""Numerical checks using artificial runs, without a released language checkpoint."""

import math
import numpy as np
import torch
import pytest
from equisymbol.phrase_reader import Reader, Field, distribute
from research.reading_transfer.interaction import losses
from .initialize import quantize, order


def fixture():
    # Two different groups cover the same four source cells.
    return Field(
        torch.tensor([[0, 6, 2, 2, 8, 10, 2, 1], [0, 5, 11, 2, 2, 7, 9, 2]]),
        torch.tensor([[1, 1, 1, 4, 4, 4, 5, 0], [1, 2, 5, 5, 6, 6, 0, 0]]),
        torch.randn(2, 8, 384),
        torch.rand(2, 8, 18),
        torch.tensor([[3, 4], [2, 4]]),
    )


def test_normalize_gradients():
    field = fixture()
    owner = field.marks
    valid = owner > 0
    score = torch.randn(2, 8, 2, requires_grad=True)
    cell = torch.randn(2, 8, 2, requires_grad=True)
    logits = distribute(score, cell, owner, valid)
    assert logits[~valid].isneginf().all()
    oracle = torch.full_like(logits, -torch.inf)
    for i in range(2):
        for k in owner[i, valid[i]].unique():
            active = owner[i] == k
            oracle[i, active] = score[i, k] + cell[i, active].log_softmax(0)
            torch.testing.assert_close(logits[i, active].logsumexp(0), score[i, k], rtol=0, atol=5e-7)
    weight = torch.randn_like(logits[valid])
    a = torch.autograd.grad((logits[valid] * weight).sum(), (score, cell))
    b = torch.autograd.grad((oracle[valid] * weight).sum(), (score, cell))
    for x, y in zip(a, b, strict=True):
        assert (x.isfinite()).all()
        torch.testing.assert_close(x, y, atol=2e-6, rtol=1e-6)


def test_full_precision_selector():
    torch.manual_seed(17)
    model = Reader(16)
    f = fixture()
    out = model(f)
    assert out.shape == (2, 8 * 96) and torch.isfinite(out).sum(1).tolist() == [10, 10]
    q, r, n = losses(out, f.sizes, torch.tensor([[0], [96]]), 1)
    assert torch.isfinite(n).all()
    (q.mean() + r.mean()).backward()
    for p in model.parameters():
        assert p.grad is not None and p.grad.isfinite().all()
    assert model.fuse.weight.grad.abs().max() > 0
    assert model.book.centers.grad.norm() > 0


def test_centers():
    torch.manual_seed(123)
    x = torch.randn(277, 384)
    centers, code, history = quantize(x, steps=3, chunk=24)
    m = Reader(282)
    m.book.centers.data.copy_(centers)
    m.book.codes[5:] = code
    out = m.book(torch.arange(5, 282))
    assert math.isclose(float((x - out.detach()).square().sum()), history[-1], rel_tol=1e-6)
    assert (np.diff(history) <= 1e-6).all()
    assert torch.equal(order(282, "bound"), torch.arange(282))
    changed = order(282, "permuted")
    assert torch.equal(changed.sort().values, torch.arange(282))
    assert changed[:5].tolist() == list(range(5)) and (changed[5:] != torch.arange(5, 282)).sum() > 265


def test_remove_training_layers():
    model = Reader(16, twelve=True).eval()
    field = fixture()
    with torch.no_grad():
        assert model(field, 1.0).isfinite().sum() == 20
        expected = model(field)
        with pytest.raises(ValueError):
            model.inventory()
        model.extra = torch.nn.ModuleList()
        assert torch.equal(model(field), expected)
        assert model.inventory()["assignments"] == 16 * 96
        with pytest.raises(ValueError):
            model(field, 0.5)
