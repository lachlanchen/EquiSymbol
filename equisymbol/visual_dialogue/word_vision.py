"""One multiscale view of a page and a shared metric on pairs of strips."""

from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F

STRIDE = 4
SLOTS = 16
CLASSES = 38  # case-folded alphanumerics, other and end
DEPTH = 256
WIDTH = 32
DIM = 256 + SLOTS * 32


def conv(a, b, k=3, stride=1, act=True):
    return nn.Sequential(
        nn.Conv2d(a, b, k, stride=stride, padding=k // 2, bias=False),
        nn.BatchNorm2d(b),
        nn.SiLU(inplace=True) if act else nn.Identity(),
    )


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.layers = nn.Sequential(conv(d, d), conv(d, d, act=False))

    def forward(self, x):
        return F.silu(self.layers(x) + x)


def level(a, b, n, stride=2):
    return nn.Sequential(conv(a, b, stride=stride), *(Block(b) for _ in range(n)))


def center(p):
    """Cell-relative displacement and full span in grid units."""
    xy = p[..., :2].sigmoid()
    span = (
        (
            p[..., 2:4]
            + torch.stack(
                (torch.full_like(p[..., 2], 2.0), torch.full_like(p[..., 3], 1.25)), -1
            )
        )
        .clamp(-3, 7)
        .exp()
    )
    return xy, span


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.tower = nn.ModuleList(
            [
                nn.Sequential(conv(1, 32, k=5, stride=2), level(32, 64, 2)),
                level(64, 128, 2),
                level(128, 192, 3),
                level(192, 320, 2),
            ]
        )
        self.lateral = nn.ModuleList([conv(c, 96, k=1) for c in (64, 128, 192, 320)])
        self.merge = nn.ModuleList([conv(96, 96) for _ in range(3)])
        self.finish = nn.Sequential(Block(96), conv(96, 64), nn.Conv2d(64, 5, 1))
        nn.init.constant_(self.finish[-1].bias[0], -4.0)

    def forward(self, x):
        # x is grayscale in units of the original bytes.
        x = ((x.float() - 127.5) / 64.0).contiguous(memory_format=torch.channels_last)
        u = []
        for block, proj in zip(self.tower, self.lateral):
            x = block(x)
            u.append(proj(x))
        y = u.pop()
        for merge in self.merge:
            y = merge(F.interpolate(y, scale_factor=2, mode="nearest") + u.pop())
        return self.finish(y).permute(0, 2, 3, 1).float()


class Mixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.before = nn.LayerNorm(DEPTH)
        self.qkv = nn.Linear(DEPTH, DEPTH * 3)
        self.out = nn.Linear(DEPTH, DEPTH)
        self.mlp = nn.Sequential(
            nn.LayerNorm(DEPTH),
            nn.Linear(DEPTH, 2 * DEPTH),
            nn.GELU(),
            nn.Linear(2 * DEPTH, DEPTH),
        )

    def forward(self, x):
        q, k, v = (
            self.qkv(self.before(x))
            .view(x.size(0), WIDTH, 3, 4, DEPTH // 4)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(x.shape)
        x = x + self.out(y)
        return x + self.mlp(x)


def simplex(classes=CLASSES):
    """Unit regular simplex in R^(classes - 1), in Helmert coordinates."""
    if classes < 2:
        raise ValueError("Need more than one class")
    n = torch.arange(classes, dtype=torch.float64)[:, None]
    j = torch.arange(1, classes, dtype=torch.float64)[None, :]
    return (
        torch.where(n < j, 1.0, torch.where(n == j, -j, 0.0))
        * torch.rsqrt(j * (j + 1))
        * math.sqrt(classes / (classes - 1))
    ).float()


def expose(x):
    x = x.float()
    var, avg = torch.var_mean(x, dim=(2, 3), unbiased=False, keepdim=True)
    return torch.cat(
        ((x - avg) * torch.rsqrt(var + 64.0), (x - 127.5) / 96.0), 1
    ).contiguous(memory_format=torch.channels_last)


class Matcher(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(
            conv(2, 48, k=5, stride=2),
            level(48, 80, 2),
            level(80, 128, 2, (2, 1)),
            level(128, 192, 2, (2, 1)),
            level(192, DEPTH, 1, (2, 1)),
        )
        self.columns = nn.Parameter(torch.randn(1, WIDTH, DEPTH) * 0.05)
        self.read = nn.Sequential(Mixer(), Mixer(), nn.LayerNorm(DEPTH))
        self.all = nn.Linear(DEPTH, 256, bias=False)
        self.parts = nn.Linear(DEPTH, 32, bias=False)
        self.study = nn.Linear(DEPTH, CLASSES - 1)
        self.register_buffer("frame", simplex())

    def forward(self, x, aux=False):
        u = self.visual(expose(x)).squeeze(2).transpose(1, 2)
        y = self.read(u + self.columns)
        cells = y.reshape(y.size(0), SLOTS, 2, DEPTH).mean(2)
        whole = F.normalize(self.all(y.mean(1)).float(), dim=-1)
        local = F.normalize(self.parts(cells).flatten(1).float(), dim=-1)
        code = torch.cat((whole, local), 1) * (1 / math.sqrt(2.0))
        if not aux:
            return code
        z = self.study(cells)
        return code, F.linear(z, self.frame).float()


def build(tag):
    return {"detector": Detector, "matcher": Matcher}[tag]()
