"""A single optical reader predicts every gap from both sides in two sweeps.

A causal state at i sees at most i-1 observed characters from its own
direction. The two directions meet only just before the categorical head.
The network has no learned table or identity input for glyphs.
"""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Shape:
    width: int = 384
    heads: int = 6
    hidden: int = 1024
    blocks: int = 8
    classes: int = 8192
    steps: int = 64
    side: int = 20

    def __post_init__(self):
        if self.width % (2 * self.heads) or self.steps < 2 or self.blocks < 1:
            raise ValueError("Incompatible attention dimensions")


class Unit(nn.Module):
    """Keep the working precision of optical and attention states."""

    def __init__(self, d):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), eps=1e-5) * self.scale.to(x.dtype)


def rotation(shape):
    size = shape.width // shape.heads
    inv = torch.pow(10000.0, -torch.arange(0, size, 2).float() / size)
    angles = torch.outer(torch.arange(shape.steps), inv)
    return torch.stack((angles.cos(), angles.sin()), 0)


def turn(x, cs):
    # Split into equal halves to read/write contiguous components.
    a, b = x.chunk(2, -1)
    c, s = cs.unbind()
    return torch.cat((a * c - b * s, b * c + a * s), -1)


class Sweep(nn.Module):
    def __init__(self, s):
        super().__init__()
        self.heads = s.heads
        self.in_att = Unit(s.width)
        self.qkv = nn.Linear(s.width, 3 * s.width, bias=False)
        self.project = nn.Linear(s.width, s.width, bias=False)
        self.in_ff = Unit(s.width)
        self.pair = nn.Linear(s.width, 2 * s.hidden, bias=False)
        self.out = nn.Linear(s.hidden, s.width, bias=False)

    def forward(self, x, cs):
        b, n, d = x.shape
        q, k, v = (
            self.qkv(self.in_att(x))
            .view(b, n, 3, self.heads, d // self.heads)
            .unbind(2)
        )
        z = F.scaled_dot_product_attention(
            turn(q.transpose(1, 2), cs),
            turn(k.transpose(1, 2), cs),
            v.transpose(1, 2),
            is_causal=True,
        )
        x = x + self.project(z.transpose(1, 2).reshape(b, n, d))
        a, b = self.pair(self.in_ff(x)).chunk(2, -1)
        return x + self.out(F.silu(a) * b)


class GapReader(nn.Module):
    def __init__(self, shape=Shape()):
        super().__init__()
        self.shape = shape
        d = shape.width
        self.eyes = nn.Sequential(
            nn.Linear(shape.side**2, d), nn.SiLU(), nn.Linear(d, d), Unit(d)
        )
        self.edge = nn.Parameter(torch.empty(d))
        self.register_buffer("turns", rotation(shape), persistent=False)
        self.sweeps = nn.ModuleList(Sweep(shape) for _ in range(shape.blocks))
        self.condition = Unit(d)
        self.bind = nn.Linear(2 * d, d)
        self.out_norm = Unit(d)
        self.output = nn.Linear(d, shape.classes)
        self.apply(self._init)
        nn.init.normal_(self.edge, std=1.0)
        for block in self.sweeps:
            for proj in [block.project, block.out]:
                nn.init.normal_(proj.weight, std=0.02 / math.sqrt(2 * shape.blocks))

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def look(self, pictures):
        side = self.shape.side
        if pictures.shape[-2:] != (side, side):
            raise ValueError("Ink dimensions")
        return self.eyes(pictures.flatten(-2).float() * (1.0 / 255))

    def directions(self, marks, padding):
        b, n, d = marks.shape
        if n > self.shape.steps or not n or padding.shape != (b, n):
            raise ValueError("A padding mask and one picture per cell are required")
        edge = self.edge.to(marks.dtype).view(1, 1, d)
        x = torch.where(padding.unsqueeze(-1), edge, marks)
        # At i, the most recent input is cell i-1 or cell i+1, respectively.
        x = torch.cat(
            (edge.expand(2 * b, 1, d), torch.cat((x[:, :-1], x[:, 1:].flip(1)), 0)), 1
        )
        cs = self.turns[:, :n].to(x.dtype)
        for layer in self.sweeps:
            x = layer(x, cs)
        left, right = self.condition(x).chunk(2, 0)
        return left, right.flip(1)

    def given(self, marks, padding, at=None):
        left, right = self.directions(marks, padding)
        if at is not None:
            pos = at.unsqueeze(-1).expand(-1, -1, self.shape.width)
            left = left.gather(1, pos)
            right = right.gather(1, pos)
        x = self.bind(torch.cat((left, right), -1))
        return self.output(self.out_norm(F.silu(x)))

    def forward(self, pictures, padding, at=None):
        return self.given(self.look(pictures), padding, at)
