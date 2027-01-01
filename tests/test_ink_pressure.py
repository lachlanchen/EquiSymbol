"""Pressure acts within a cell. Signed stroke changes share a writing direction."""

from itertools import product
import numpy as np
import torch
from research.ink_pressure import learn as a, pens


def scalar(tile, weight, axis):
    d = tile.shape[axis]
    tmp = tile.clone()
    for i in range(d):
        local = tile.narrow(axis, max(i - 1, 0), 1 + int(i > 0) + int(i + 1 < d))
        near = (local.amax if weight >= 0 else local.amin)(dim=axis)
        v = tile.select(axis, i)
        tmp.select(axis, i).copy_(v + (near - v) * abs(weight))
    return tmp


def test_pen_support_and_values():
    planes = torch.randint(
        256, (9, 3, 5, 4), generator=torch.Generator().manual_seed(1203)
    ).float()
    planes[:, 0] = 0
    weights = torch.tensor(list(product([-1.0, 0, 0.75], repeat=2)))
    result = a.pen(planes, *weights.unbind(1))
    assert not result[:, 0].any()
    for v, src, (x, y) in zip(result, planes, weights.tolist(), strict=True):
        torch.testing.assert_close(v, scalar(scalar(src, x, -1), y, -2), atol=0, rtol=0)
        assert (v >= src.amin((-2, -1), keepdim=True)).all()
        assert (v <= src.amax((-2, -1), keepdim=True)).all()


def test_monotone():
    u = torch.arange(2 * 6 * 7 * 8).float().reshape(2, 6, 7, 8) % 37
    v = u + 1 + u % 3
    x, y = torch.tensor([-0.20, 0.87]), torch.tensor([0.66, -0.25])
    p, q = a.pen(u, x, y), a.pen(v, x, y)
    assert (p < q).all()
    assert (q - p).abs().max() <= 3.00001
    torch.testing.assert_close(a.pen(u * 3 + 11, x, y), 3 * p + 11)


def test_overhang():
    n = pens.SIDE
    for x, y in product([-36, -6, 0, 3, 21, 28], repeat=2):
        v = pens.arrange(13, 17, x, y)
        raw = np.arange(13 * 17).reshape(13, 17) + 1
        real = np.zeros((n, n))
        naive = real.copy()
        if v:
            src, dst = v
            real[dst] = raw[src]
        for (i, j), k in np.ndenumerate(raw):
            if 0 <= y + i < n and 0 <= x + j < n:
                naive[y + i, x + j] = k
        assert np.array_equal(real, naive)


def test_same_course_and_original_quarter():
    g = torch.Generator().manual_seed(516)
    bank = torch.randint(256, (17, 28, 28), dtype=torch.uint8, generator=g)
    plain, styles = torch.randint(17, (2, 48, 24), generator=g)
    faces = torch.randint(256, (pens.FACES, 17, 28, 28), dtype=torch.uint8, generator=g)
    choices = torch.arange(24) % 6
    fixture = (plain, styles, bank, faces, choices, 1234)
    base = a.previous.compose(plain, styles, bank, 1234)
    new = a.draw(*fixture)
    again = a.draw(*fixture)
    for v, old, same in zip(new, base, again, strict=True):
        assert torch.equal(v, same) and torch.equal(v[:12], old[:12])
        assert not torch.equal(v[12:], old[12:])
    assert new[2].any(1).all() and not new[2].all(1).any()
    assert new[0].shape == new[1].shape == (48, 32, 768)
    assert (new[1].amax((1, 2)) > 0).all()


def test_blank_is_white():
    p = torch.zeros(12, 24, pens.SIDE, pens.SIDE, dtype=torch.uint8)
    left, right, m = a.compose(p, p, 32)
    assert not left.any() and not right.any() and m.any(1).all()
