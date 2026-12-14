import torch
from torch import nn
import pytest
from radial.stream_print_feedback import Renderer, ProjectedPaint
from radial.stream_scalar import RADIX, split


def bank():
    x = torch.zeros(4, 256, dtype=torch.uint8)
    x[1:3] = 255
    x[3] = 240
    return x


class Spell(nn.Module):
    def forward(self, x):
        values = torch.zeros(len(x), sum(RADIX))
        cols = values.split(RADIX, 1)
        for i, k in enumerate(split(ord("春"))):
            cols[i][:, k] = 5.0
        cols[2][:, split(ord("春"))[-1]] = 4.0
        cols[2][:, (split(ord("春"))[-1] + 1) % 64] = 6.0
        return values


def test_print_integer():
    b = bank()
    t = Renderer(b).pick(b)
    assert t.row.tolist() == [0, 1, 1, 3] and t.ties.tolist() == [1, 2, 2, 1]
    assert torch.equal(t.mark, b)
    p = torch.randint(256, (100, 256), dtype=torch.uint8)
    dist = ((p.long()[:, None] - b.long()) ** 2).sum(-1)
    t = Renderer(b).pick(p)
    assert torch.equal(t.row, dist.argmin(1))


def test_restrict():
    t = Renderer(bank(), "甲春ab", Spell().eval()).pick(bank())
    assert t.row.tolist() == [1] * 4
    t = Renderer(bank(), "甲春ab", nn.Linear(256, sum(RADIX), bias=False).eval().requires_grad_(False))
    t.reader.weight.zero_()
    out = t.pick(bank())
    assert out.row.tolist() == [0] * 4 and out.ties.tolist() == [4] * 4


def test_interface():
    b = bank()
    m = ProjectedPaint(nn.Identity().eval(), Renderer(b), keep=True)
    u = torch.tensor([0.01, 0.844, 0.99]).view(3, 1, 1).expand(-1, -1, 256)
    y = m(u)
    assert torch.equal(y[:, 0] * 255, b[[0, 3, 1]])
    assert torch.equal(m.ledger[0][0], (u[:, 0] * 255).round().byte())
    with pytest.raises((RuntimeError, AssertionError)):
        m(1.2 + u)
    with pytest.raises(ValueError):
        m.train()(u)


def test_invalid():
    with pytest.raises(ValueError):
        Renderer(bank(), "xxyz", Spell().eval())
    with pytest.raises(ValueError):
        Renderer(bank(), "abcd")
    with pytest.raises(ValueError):
        Renderer(bank()).pick(bank().float())
    with pytest.raises(ValueError):
        Renderer(bank(), "abcd", Spell())
