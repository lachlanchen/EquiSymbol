"""All checks use constructed ink, including the nonuniform-weight rotation identity."""

from itertools import product
import numpy as np
import torch
import pytest

from research.line_context import objective as o, train as t
from research.line_eye import objective as old


def sample():
    cells = torch.randint(256, (3, 32, 116), dtype=torch.uint8)
    labels = torch.tensor([[1, 2, 8, 2, 0], [4, 5, 28534, 0, 0], [4, 2, 4, 5, 0]])
    x = torch.tensor([11, 39, 63, 90, 0]).expand_as(labels)
    sites = torch.stack([x, torch.full_like(x, 13)], dim=-1).float() * (labels != 0)[..., None]
    return cells, labels, sites


def test_rotation():
    v = np.array([[2, 3, 1, 2], [3, 4, 2, 0]], dtype="i4")
    w = np.array([0.3, 0, 0, 0.11, 0.33, 0.53, 0.22, 0])
    roll = o.Rotation(v)
    rng = np.random.default_rng(812)
    x, y = rng.normal(size=(2, v.size, 9))
    x = x / np.linalg.norm(x, axis=1)[:, None]
    y = y / np.linalg.norm(y, axis=1)[:, None]

    def cosine(t):
        return (w * (1 - (x * t).sum(axis=1))).sum()

    runs = []
    for a, b in product(range(3), range(2)):
        order = roll.map(np.array([0, 0, a, b, 0])).ravel()
        assert sorted(order) == list(range(v.size))
        assert np.array_equal(v.ravel()[order], v.ravel())
        assert order[2] == 2 and order[5] == 5 and order[7] == 7
        runs.append(cosine(y[order]))
    z = np.array([y[v.ravel() == i].mean(axis=0) for i in v.ravel()])
    diff = (w[:, None] * x * (y - z)).sum()
    assert np.mean(runs) - cosine(y) == pytest.approx(diff, abs=1e-13)
    assert roll.epoch(812)[1] == roll.epoch(812)[1]
    with pytest.raises(ValueError):
        roll.map(np.array([0, 0, 3, 0, 0]))


def test_balanced_schedule():
    r = np.arange(t.N)
    masks = np.stack([o.alternate(r, j) for j in range(t.EPOCHS)])
    assert (masks.sum(0) == 12).all()
    assert (masks.sum(1) == t.N * 3 // 4).all()
    n = t.EPOCHS * t.N // t.BATCH
    rates = [t.rate(k, n) for k in range(n)]
    assert n == 13200 and max(rates) == pytest.approx(9e-4) and rates[-1] == pytest.approx(9e-6)


def test_gradient():
    torch.manual_seed(2)
    pic = sample()
    book = old.targets("cpu")
    basic = old.Student("symbol").train()
    model = o.Matched(basic.reader)
    counts = set()
    for j in range(10):
        a, p = basic(*pic, torch.Generator().manual_seed(j), book)
        b, q = model(*pic, torch.Generator().manual_seed(j), book)
        counts.add(int(q[9]))
        assert torch.equal(p, q) and torch.equal(a, b)
        ordinary = torch.autograd.grad(a, tuple(basic.parameters()))
        matched = torch.autograd.grad(b, tuple(model.parameters()))
        assert all(torch.equal(x, y) for x, y in zip(ordinary, matched, strict=True))
    assert 0 in counts and max(counts) > 0


def test_context():
    torch.manual_seed(2)
    pic = sample()
    parent = old.Student("symbol").reader.eval().requires_grad_(False)
    original = t.state(parent)
    y, meta = t.directions(parent, pic, size=3)
    assert meta["sites"] == 10 and not y.requires_grad
    direct = parent(pic[0].float().mul_(1 / 255.0))[1]
    for a, j in torch.nonzero(pic[1] > 1):
        assert torch.equal(y[a, j], direct[a, int(pic[2][a, j, 0] / 2)])
    net = o.Matched(parent)
    book = old.targets("cpu")
    for j in range(32):
        err, q = net(*pic, torch.Generator().manual_seed(j), book, y)
        if q[9] > 0:
            assert q[6] > 0 and q[7] > 0
            assert q[5] == 0.25 * (q[6] + q[7])
            err.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
            break
    else:
        assert False
    assert all(p.grad is None for p in parent.parameters())
    assert t.state(parent) == original
