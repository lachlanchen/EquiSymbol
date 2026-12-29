"""Physical footprints, visual controls, and the one-use suffix boundary."""

import numpy as np
import pytest
import torch
from torch import nn

from equisymbol.document_eye import mark_transfer as m, glance as g
from equisymbol.visual_dialogue import prompt as p


def naive(frames, probability, plan, shape):
    h, w = shape
    counts = np.zeros(shape, np.float64)
    mass = counts.copy()
    for (a, b, c, d), pr in zip(frames, probability, strict=True):
        for (x, y, u, v), (left_edge, t, r, z) in plan.placements():
            for i, j in np.ndindex(h, w):
                x0 = max(left_edge, j * g.WIDTH / w)
                x1 = min(r, (j + 1) * g.WIDTH / w)
                y0 = max(t, i * g.SLOTS * g.ROW / h)
                y1 = min(z, (i + 1) * g.SLOTS * g.ROW / h)
                if x1 <= x0 or y1 <= y0:
                    continue
                dx = (r - left_edge) / (u - x)
                dy = (z - t) / (v - y)
                left = max((a - x) * dx + left_edge, x0)
                top = max((b - y) * dy + t, y0)
                width = max(0, min((c - x) * dx + left_edge, x1) - left)
                height = max(0, min((d - y) * dy + t, y1) - top)
                part = width * height / (dx * dy * (c - a) * (d - b))
                counts[i, j] += part
                mass[i, j] += part * pr
    return m.Field(counts, mass)


def test_mass_conservation():
    plan = g.Plan((1000, 1400), (g.Band(-28, -26, 32, 3, 1), g.Band(12, 912, 64, 4, 1)))
    frames = np.array(
        [
            [0, 0, 488, 150],
            [4, 170, 260, 1000],
            [410, 1398, 990, 1400],
            [455, 100, 502, 136],
            [65, 2, 210, 202],
        ]
    )
    probs = np.array([0, 1, 0.08, 0.8, 0.4])
    for shape in ((28, 32), (16, 23)):
        fast = m.transport(frames, probs, plan, shape)
        dense = naive(frames, probs, plan, shape)
        assert np.max(abs(fast.counts - dense.counts)) < 1e-12
        assert np.max(abs(fast.foreground - dense.foreground)) < 1e-12
        assert np.array_equal(fast.signal(), dense.signal())
        assert np.all(abs(fast.signal()) < 1)
        assert abs(fast.signal() @ (1 + fast.counts.ravel())) < 1.0e-7
        assert 2 < fast.counts.sum() < 5
        for const in (0, 0.3, 1):
            blank = m.transport(frames, np.full(len(probs), const), plan, shape)
            assert not blank.signal().any()


def test_whole_and_guard():
    plan = g.Plan((40, 20), ())
    frames = np.array([[0, 0, 10, 20], [10, 0, 30, 20]])
    f = m.transport(frames, [1, 0], plan, (1, 2))
    assert f.counts.tolist() == [[1.5, 0.5]] and f.foreground.tolist() == [[1, 0]]
    assert f.mean == 0.5
    assert np.allclose(f.signal(), [0.1, -1 / 6])
    assert m.identity(f.signal()) != m.identity(m.signal_version(f.signal(), "moved"))
    empty = m.transport(frames[:0], [], plan, (1, 2))
    assert empty.mean == 0 and not empty.signal().any()
    for invalid in ([np.nan, 1], [1, 1.1], [], [1]):
        with pytest.raises(ValueError):
            m.transport(frames, invalid, plan, (1, 1))


def test_only_the_source():
    z = p.IMAGE_ID
    target = p.Prompt(
        (5, z, z, 6, z, 5), (p.Plane(None, (1, 2, 4)), p.Plane(None, (1, 2, 2)))
    )
    w = m.align(target, np.array([0.5, -0.5]), 8)
    assert list(w) == [0, 0.5, -0.5, 0, 0, 0, 0, 0]
    x = torch.arange(1, 33).reshape(1, 8, 4).float()
    wt = torch.tensor(w[None])
    u = torch.zeros(4, requires_grad=True)
    y = m.transfer(x, wt, u)
    assert torch.equal(x, y)
    y.sum().backward()
    expected = 0.5 * (x[0, 1].norm() - x[0, 2].norm()) / 2
    assert torch.allclose(u.grad, expected.expand_as(u))
    mod = m.transfer(x, wt, torch.tensor([1.0, 2.0, 3.0, 4.0]))
    assert torch.equal(x[:, wt[0] == 0], mod[:, wt[0] == 0])
    assert (x[:, 1:3] != mod[:, 1:3]).all()
    assert torch.allclose(
        2 * mod, m.transfer(2 * x, wt, torch.tensor([1.0, 2.0, 3.0, 4.0]))
    )
    with pytest.raises(ValueError):
        m.align(target, [1.01, 0])


class Trunk(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = nn.Module()
        self.language_model.layers = nn.ModuleList(
            nn.Identity() for _ in range(m.BLOCKS)
        )
        for layer in self.language_model.layers:
            layer.self_attn = nn.Module()
            layer.mlp = nn.Module()
            for key in m.n.PROJECTIONS:
                a, b = key.split(".")
                setattr(getattr(layer, a), b, nn.Linear(4, 5))


def test_one_use_and_removal():
    core = Trunk()
    change = m.Change(core, "field")
    first = core.language_model.layers[0]
    source = torch.ones(1, 2, m.WIDTH)
    signal = torch.tensor([[0.125, 0.0]])
    with torch.no_grad():
        change.vector.fill_(1)
        with change.receive(core, signal):
            assert first(source)[0, :, 0].tolist() == [1.125, 1]
            assert torch.equal(first(source[:, :1]), source[:, :1])
        with pytest.raises(RuntimeError, match="Second prompt"):
            with change.receive(core, signal):
                first(source)
                first(source)
        with pytest.raises(RuntimeError, match="No visual"):
            with change.receive(core, signal):
                pass
        assert torch.equal(first(source), source)
        assert not change.branch.in_use
        assert not any(
            m0._forward_hooks or m0._forward_pre_hooks for m0 in core.modules()
        )
