"""Numerical and geometric tests for drawing addresses and exterior whitespace."""

from collections import defaultdict
from itertools import product
import numpy as np
import torch

from equisymbol import visual_boundaries as b, drawing_stream as ds
from research.visual_boundaries import train as t


def test_pool_versus_path():
    live = np.array([1, 1, 0, 0, 1], bool)
    logits = np.log([0.35, 0.20, 0.19, 0.18, 0.08])
    assert b.cut(logits, live, 0, 1, "single") == 0
    assert b.cut(logits, live, 0, 1, "pooled") == 1


def test_all_rectangle_classes():
    rng = np.random.default_rng(119)
    for pattern in product((False, True), repeat=6):
        p = np.array(pattern)
        for center in range(6):
            left, right = rng.normal(size=(2, 6))
            mass = defaultdict(float)
            for i in range(center + 1):
                for j in range(6 - center):
                    key = tuple(k for k in range(center - i, center + j + 1) if p[k])
                    mass[key] += np.exp(left[i] + right[j])
            x = center - b.cut(left, p, center, -1, "pooled")
            r = center + 1 + b.cut(right, p, center, 1, "pooled")
            chosen = tuple(k for k in range(x, r) if p[k])
            assert mass[chosen] == max(mass.values())


def test_exact_censor():
    y = torch.tensor([[[4, 8, 2, 10], [-1] * 4], [[-1] * 4, [-1] * 4]])
    z = torch.randn((2, 1 + b.BINS * 2, 14), requires_grad=True)
    focal, borders = t.loss(lambda x: z, None, y)
    v = []
    for pos in range(4, 9):
        a = z[0, 1 : 1 + b.BINS, pos].softmax(-1)
        u = z[0, 1 + b.BINS :, pos].softmax(-1)
        v.append(-torch.log(a[pos - 4 : pos - 2 + 1].sum() * u[8 - pos : 10 - pos + 1].sum()))
    torch.testing.assert_close(torch.stack(v).mean(), borders)
    (focal + borders).backward()
    assert torch.isfinite(z.grad).all() and (z.grad[1, 1:] == 0).all()
    assert torch.all(z.grad[1, 0] > 0)


def test_plain():
    net = b.Boundaries()
    total = sum(p.numel() for p in net.parameters())
    assert total == 406339
    x = torch.randint(0, 256, (2, 32, 143), dtype=torch.uint8)
    y = torch.full((2, 4, 4), -1)
    a, c = t.loss(net, x, y)
    assert not c.item() and a.item() > 0
    a.backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())
    assert t.threshold([0.31, 0.85, 0.1]) == 0.32 and t.threshold([1.0, 1.0]) == 1.01


def test_insertions():
    bands = np.array([[12, 6, 95, 26, 110, 144], [5, 35, 96, 55, 93, 120]])
    boxes = np.array(
        [[12, 6, 16, 26], [17, 6, 24, 26], [25, 6, 37, 26], [50, 6, 95, 26], [5, 35, 22, 55]]
    )
    iv = ds.insertions(
        bands, boxes, [b.Drawing(25, 0.73, (17, 2, 38, 29)), b.Drawing(37, 0.68, (25, 30, 55, 60))]
    )
    assert iv.ordinary.tolist() == [0, -1, 3, 4, -2]
    assert iv.additions.tolist() == [1, 4]
    assert iv.regions[1].tolist() == [17, 2, 38, 29]
