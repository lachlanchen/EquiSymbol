"""Retinal contrast, full-sheet detection and steerable visual receptive fields.

Coordinates are fractions of the unpadded image. The last coordinate of a
proposal is dy/dx in those units. Each proposal indexes a physical print
occurrence. Candidate recognition never takes its assigned role as an input.
"""

from __future__ import annotations
import math
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn


NAMES = ("subtotal", "tax", "total", "cash", "change")
D = len(NAMES)
ALPHABET = "0123456789.,+-"
SITES = 24
HIGH = (1536, 1024)
ROWS, COLS = 96, 64
FEATURES = D + 2
STRIP = (32, 160)
BAND = (48, 320)


def surround(x):
    """Keep absolute brightness and a local background-subtracted channel."""
    field = F.avg_pool2d(x, 8, 8)
    field = F.avg_pool2d(field, 3, 1, 1, count_include_pad=False)
    delta = (
        F.interpolate(field, size=x.shape[2:], mode="bilinear", align_corners=False) - x
    )
    return torch.cat([(0.72 - x) * 2, (delta * 4).clamp(-1, 2)], dim=1).contiguous(
        memory_format=torch.channels_last
    )


def conv(a, b, stride=1, k=3):
    return nn.Sequential(
        nn.Conv2d(a, b, k, stride, k // 2, bias=False), nn.BatchNorm2d(b), nn.SiLU()
    )


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.layers = nn.Sequential(
            conv(c, c), nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)
        )

    def forward(self, x):
        return F.silu(x + self.layers(x))


class Retina(nn.Module):
    """One interest map, local geometry and coarse class evidence."""

    def __init__(self):
        super().__init__()
        self.front = nn.Sequential(conv(2, 24, 2, 5), conv(24, 40, 2), Block(40))
        self.near = nn.Sequential(conv(40, 64, 2), Block(64), Block(64))
        self.mid = nn.Sequential(conv(64, 96, 2), Block(96), Block(96))
        self.far = nn.Sequential(conv(96, 160, 2), Block(160), Block(160))
        self.top = conv(160, 96, 1, 1)
        self.middle = nn.Sequential(conv(192, 96), conv(96, 64, 1, 1))
        self.output = nn.Sequential(
            conv(128, 96), Block(96), nn.Conv2d(96, 1 + 5 + 1 + D, 1)
        )
        with torch.no_grad():
            self.output[-1].bias.zero_()
            self.output[-1].bias[0] = -4.2

    def forward(self, sheet):
        if sheet.shape[1:] != (1, 8 * ROWS, 8 * COLS):
            raise ValueError("Expected the half-resolution luminance field")
        a = self.near(self.front(surround(sheet)))
        b = self.mid(a)
        c = self.top(self.far(b))
        middle = self.middle(torch.cat((b, F.interpolate(c, scale_factor=2)), 1))
        result = self.output(torch.cat((a, F.interpolate(middle, scale_factor=2)), 1))
        return result.permute(0, 2, 3, 1).float()


def pick(field, k=SITES):
    """Local maxima followed by stable ordering. No annotation-time threshold."""
    n = field.shape[0]
    z = field[..., 0]
    peaks = z == F.max_pool2d(z[:, None], 3, 1, 1)[:, 0]
    score = z.masked_fill(~peaks, -torch.inf).flatten(1)
    index = torch.argsort(score, stable=True, descending=True)[:, :k]
    cells = field.flatten(1, 2).gather(
        1, index[:, :, None].expand(-1, -1, field.shape[-1])
    )
    count = cells[..., 0].sigmoid() * peaks.flatten(1).gather(1, index)
    cx = (index % COLS + 0.5 + cells[..., 1].clamp(-0.75, 0.75)) / COLS
    cy = (index // COLS + 0.5 + cells[..., 2].clamp(-0.75, 0.75)) / ROWS
    width = (cells[..., 3].clamp(-3, 2).exp() * 0.10).clamp(0.007, 0.72)
    height = (cells[..., 4].clamp(-2, 2).exp() * 0.025).clamp(0.006, 0.14)
    angle = (cells[..., 5] * 0.10).clamp(-0.22, 0.22)
    geo = torch.stack((cx, cy, width, height, angle), dim=-1)
    attr = torch.cat((count[..., None], cells[..., 6:].softmax(-1)), dim=2)
    assert attr.shape == (n, k, FEATURES)
    return geo, attr


@lru_cache(maxsize=48)
def axes(h, w, device):
    # In unit-width coordinates implicit sampling centres are at (i+1/2)/w.
    j = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w - 0.5
    i = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h - 0.5
    return j[None, None, None, :], i[None, None, :, None]


def boxes(g):
    cx, cy, w, h, a = g.unbind(-1)
    dy = (h + w * a.abs()) / 2
    return torch.stack((cx - w / 2, cy - dy, cx + w / 2, cy + dy), dim=-1).clamp(0, 1)


def window(g, band=False):
    """The two views use the same origin and inclination."""
    cx, cy, w, h, angle = g[..., None, None, :].unbind(-1)
    if band:
        dx, dy = axes(*BAND, g.device)
        u = dx * 0.94 - 0.26
        v = dy * (h * 3.15).clamp(0.049, 0.19)
        # Dampen angular estimation error at a distance from the occurrence.
        angle = angle.clamp(-0.07, 0.07) * 0.68
    else:
        dx, dy = axes(*STRIP, g.device)
        u = dx * torch.maximum(w * 1.09 + 0.64 * h, h * 3.2)
        v = dy * h * 1.55
    x = cx + u
    y = cy + v + angle * u
    return torch.stack((x.expand_as(y), y), -1)


def sample(images, grid):
    """Read multiple small rectangles without replicating a high resolution page."""
    n, k, h, w, _ = grid.shape
    q = grid.reshape(n, k * h, w, 2)
    x = F.grid_sample(
        images, q * 2 - 1, mode="bilinear", padding_mode="border", align_corners=False
    )
    return x.reshape(n * k, 1, h, w)


def simplex(n):
    """Householder rotation of the centred coordinate axes, without a free mean."""
    if n < 2:
        raise ValueError("Need two or more events")
    v = torch.ones(n, dtype=torch.float64) / math.sqrt(n)
    v[-1] -= 1.0
    H = torch.eye(n, dtype=v.dtype) - 2 * torch.outer(v, v) / v.dot(v)
    return H[:-1].float()


class Pen(nn.Module):
    """Per-column emission over 14 printed symbols and a separate CTC blank."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            conv(2, 32),
            conv(32, 48, 2),
            Block(48),
            conv(48, 64, 2),
            Block(64),
            conv(64, 96, (2, 1)),
            Block(96),
            Block(96),
            conv(96, 128, (2, 1)),
            Block(128),
            conv(128, 160, (2, 1)),
            Block(160),
        )
        self.trace = nn.Sequential(
            nn.Conv1d(160, 192, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(192, len(ALPHABET), 1),
        )
        self.register_buffer("code", simplex(len(ALPHABET) + 1))

    def forward(self, strips):
        features = self.encoder(surround(strips))
        head = self.trace(features.squeeze(2))
        with torch.autocast(device_type=strips.device.type, enabled=False):
            return head.float().transpose(1, 2) @ self.code.float()


def decode(path):
    """Collapse repeats before erasing blanks. No numerical repair."""
    result = []
    previous = 0
    for v in path:
        if not 0 <= v <= len(ALPHABET):
            raise ValueError("Unknown glyph event")
        if v and v != previous:
            result.append(ALPHABET[v - 1])
        previous = v
    return "".join(result)


class Allocation(nn.Module):
    """Propose five roles from neighbourhoods, spatial relations and vacancies."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            conv(2, 24, 2, 5),
            conv(24, 40, 2),
            Block(40),
            conv(40, 64, 2),
            Block(64),
            Block(64),
            conv(64, 96, (2, 1)),
            Block(96),
            conv(96, 128, (2, 2)),
            Block(128),
            nn.AdaptiveAvgPool2d((1, 5)),
            nn.Flatten(),
            nn.Linear(640, 160),
            nn.LayerNorm(160),
        )
        self.position = nn.Sequential(
            nn.Linear(FEATURES + 5, 64), nn.SiLU(), nn.Linear(64, 64)
        )
        self.context = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    224,
                    7,
                    512,
                    dropout=0.05,
                    batch_first=True,
                    activation="gelu",
                    norm_first=True,
                )
                for _ in range(3)
            ]
        )
        self.empty = nn.Parameter(torch.zeros(1, 1, 224))
        self.local = nn.Linear(160, D + 1)
        self.decide = nn.Sequential(nn.LayerNorm(224), nn.Linear(224, D))

    def forward(self, bands, geo, attr):
        n, k, _ = geo.shape
        local = self.encoder(surround(bands)).reshape(n, k, -1)
        cx, cy, w, h, r = geo.unbind(-1)
        geom = torch.stack(
            ((cx - 0.5) * 3, (cy - 0.5) * 3, w * 6, h * 32, r * 12), dim=2
        )
        position = self.position(torch.cat((geom, attr), dim=2))
        keys = torch.cat((local, position), dim=2)
        received = torch.cat((self.empty.expand(n, -1, -1), keys), dim=1)
        x = self.context(received)
        return self.decide(x).transpose(1, 2).float(), self.local(local).float()
