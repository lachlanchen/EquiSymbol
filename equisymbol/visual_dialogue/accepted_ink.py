"""Region value from the printed-question field, independent of its spelling."""

from __future__ import annotations

import math
from pathlib import Path
import torch
from torch import nn
import numpy as np

GRID = 80
SITES = GRID * GRID
CHANNELS = 24
COUNT = 19329
NAMES = ("reference", "normalised", "binary")
ROOT = Path("models/glyph-stream/accepted-ink")


def features(size, paper, ids, boxes, blank, ask):
    """An 80 x 80 tensor of local observations and shared competition statistics."""
    ids, boxes = np.asarray(ids), np.asarray(boxes)
    blank, ask = (np.asarray(t, dtype=np.float64) for t in (blank, ask))
    paper = np.asarray(paper, dtype=np.float64)
    n = len(ids)
    if (
        not 2 <= n <= SITES
        or ids.shape != (n,)
        or ids.dtype.kind not in "iu"
        or not (ids[1:] > ids[:-1]).all()
        or ids[0] < 0
        or ids[-1] >= SITES
        or boxes.shape != (n, 4)
        or boxes.dtype.kind not in "iu"
        or not (boxes[:, 2:] > boxes[:, :2]).all()
        or boxes.min() < 0
        or paper.shape != (4,)
        or not (paper[2:] > paper[:2]).all()
        or blank.shape != (n,)
        or ask.shape != (n,)
    ):
        raise ValueError("Invalid visual field")
    width, height = map(int, size)
    if width < 1 or height < 1 or (boxes[:, 2:] > np.array([width, height])).any():
        raise ValueError("Outside the photograph")
    col, row = ids % GRID + 0.5, ids // GRID + 0.5
    gx = 2 * col / GRID - 1
    gy = 2 * row / GRID - 1
    lft, top, right, bottom = boxes.astype(np.float64).T
    cx = (lft + right) / (2 * width)
    cy = (top + bottom) / (2 * height)
    w, h = (right - lft) / width, (bottom - top) / height
    x = (8 * col - paper[0]) / (paper[2] - paper[0])
    y = (8 * row - paper[1]) / (paper[3] - paper[1])
    f = blank + ask
    high = f.max()
    delta = f - high
    a = np.exp(delta)
    logp = delta - np.log(a.sum())
    p = a / a.sum()
    ent = -float(p @ logp)
    gap = high - float(np.partition(f, -2)[-2])
    raw = np.stack(
        [
            np.ones(n),
            gx,
            gy,
            cx * 2 - 1,
            cy * 2 - 1,
            w,
            h,
            np.log(w) / 6,
            np.log(h) / 6,
            np.log((right - lft) / (bottom - top)) / 6,
            (cx - x) / w,
            (cy - y) / h,
            blank / 10,
            ask / 10,
            f / 10,
            delta / 10,
            logp / 10,
            p,
            np.sqrt(p),
            np.full(n, ent / 10),
            np.full(n, high / 10),
            np.full(n, p.max()),
            np.full(n, gap / 10),
            (blank - blank.max()) / 10,
        ],
        axis=1,
    )
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite spatial observations")
    packed = np.zeros((SITES, CHANNELS), np.float16)
    packed[ids] = np.clip(raw, -6, 6)
    return packed.reshape(GRID, GRID, CHANNELS)


class Head(nn.Module):
    """Shared local field with one fixed reference for the whole photograph."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(CHANNELS, 32, 1),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 1, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        if sum(p.numel() for p in self.parameters()) != COUNT:
            raise RuntimeError("Unexpected prediction head")

    def forward(self, packed):
        if packed.ndim != 4 or packed.shape[1:] != (GRID, GRID, CHANNELS):
            raise ValueError("Expected one full field per question")
        x = packed.float()
        value = self.net(x.permute(0, 3, 1, 2))[:, 0] + (x[..., 15] * 10 - 0.5)
        return value.flatten(1)


def estimate(name, z):
    """Success estimate for a physical return. Do not interpret as answer truth."""
    if name not in NAMES or not math.isfinite(z):
        raise ValueError("Invalid activation")
    if name == "binary":
        return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))
    return 1.0 if z >= math.log(2) else 0.5 * math.exp(z)


def action(name, values, ids):
    vector = np.asarray(values)[ids]
    if not np.isfinite(vector).all():
        raise ArithmeticError("Invalid reader output")
    j = int(np.argmax(vector))
    z = float(vector[j])
    return dict(
        choice=j, site=int(ids[j]), forecast=estimate(name, z), offer=z > 0, logit=z
    )


def load(path, sha, device="cpu"):
    from hashlib import sha256
    from safetensors.torch import load as decode

    raw = Path(path).read_bytes()
    if not sha or sha256(raw).hexdigest() != sha:
        raise ValueError("Changed head")
    values = decode(raw)
    if not all(
        t.dtype == torch.float32 and torch.isfinite(t).all() for t in values.values()
    ):
        raise ArithmeticError("Expected finite binary32 parameters")
    head = Head()
    head.load_state_dict(values, strict=True)
    return (
        head.eval().requires_grad_(False).to(device, memory_format=torch.channels_last)
    )
