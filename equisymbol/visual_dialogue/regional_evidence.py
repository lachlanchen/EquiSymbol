"""Recover a source region from one final reading, with no annotations at inference."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from . import answer_region as r

MODES = ("relative_cost", "relative_area", "pooled_cost", "pooled_area")
PRIMARY = MODES[0]
NEW = MODES + ("relative_ratio", "pooled_ratio")
VARIANTS = NEW + ("after_ratio", "after", "paired")
DIR = Path("models/glyph-stream/regional-evidence")


def geometry(size, hw):
    """Mass of each cell under the measure on original pixel centres."""
    y, x = r.axes(size, hw)
    h, w = hw
    m = np.outer(np.bincount(y, minlength=h), np.bincount(x, minlength=w))
    if np.any(m == 0) or m.sum() != math.prod(size):
        raise ValueError("Unsupported grid geometry")
    return m


def estimated(a, prob):
    """Largest optimal set of a ratio of two estimated masses."""
    m = np.asarray(a, dtype=np.float64)
    p = np.asarray(prob, dtype=np.float64)
    if (
        m.shape != p.shape
        or m.ndim != 2
        or not m.size
        or not np.all((p >= 0) & (p <= 1))
        or not np.all(np.isfinite(m) & (m > 0))
    ):
        raise ValueError("Invalid site law")
    y = m * p
    z = m * (1 - p)
    total = float(y.sum())
    if total == 0:
        return np.zeros_like(p, dtype=bool)
    q = 0.0
    choice = np.ones(p.shape, dtype=bool)
    for _ in range(p.size + 1):
        nxt = float(y[choice].sum()) / (total + float(z[choice].sum()))
        # On a floating plateau, include every tie at the achieved price.
        if nxt <= q:
            break
        q = nxt
        revised = p >= q * (1 - p)
        if np.array_equal(choice, revised):
            break
        choice = revised
    return choice


def neighbours(hw, slots):
    h, w = hw
    n = h * w
    if not 0 < n <= slots or h < 1:
        raise ValueError("Bad adjacency")
    y, x = np.indices(hw).reshape(2, n)
    matrix = np.zeros((slots, slots), np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            keep = np.flatnonzero(
                (y + dy >= 0) & (y + dy < h) & (x + dx >= 0) & (x + dx < w)
            )
            matrix[keep, keep + dy * w + dx] = 1.0
    matrix[:n] /= matrix[:n].sum(1, keepdims=True)
    return matrix


class Field(nn.Module):
    """Two rounds of short- and long-range spatial contrast."""

    def __init__(self, relative: bool):
        super().__init__()
        self.relative = bool(relative)
        self.input = nn.Sequential(
            nn.Linear(r.HEADS + 5, 64), nn.LayerNorm(64), nn.GELU()
        )
        self.layers = nn.ModuleList(
            nn.Sequential(
                nn.Linear(192, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 64)
            )
            for _ in range(2)
        )
        self.finish = nn.Linear(64, 1)
        if not self.relative:
            self.register_buffer("mean", torch.zeros(r.HEADS))
            self.register_buffer("scale", torch.ones(r.HEADS))

    def forward(self, last, position, valid, local):
        # Valid is B x N x 1. Mask before centring and at every reduction.
        count = valid.sum(1, keepdim=True)
        obs = last.float()
        if self.relative:
            delta = (obs - (obs * valid).sum(1, keepdim=True) / count) * valid
            inv = (delta.square().sum(1, keepdim=True) / count).clamp_min(1e-6).rsqrt()
            z = delta * inv
        else:
            z = (obs - self.mean) / self.scale
        v = self.input(torch.cat((z.clamp(-8, 8), position), -1))
        for layer in self.layers:
            u = v * valid
            v = v + layer(
                torch.cat(
                    (v, v - torch.bmm(local, u), v - u.sum(1, keepdim=True) / count), -1
                )
            )
        return self.finish(v).squeeze(-1)


def restore(file, mode):
    from safetensors.torch import load_file

    if mode not in MODES:
        raise ValueError("Unknown reading rule")
    net = Field(mode.startswith("relative"))
    obj = load_file(str(file), device="cpu")
    if not all(
        v.dtype == torch.float32 and torch.isfinite(v).all() for v in obj.values()
    ):
        raise ValueError("Invalid parameters")
    net.load_state_dict(obj, strict=True)
    if not net.relative and torch.any(net.scale < 1e-3):
        raise ValueError("Bad scale")
    return net.eval().requires_grad_(False)


def prepare(observation, hw):
    h, w = hw
    n = h * w
    obs = np.asarray(observation)
    if (
        obs.shape != (2, n, r.HEADS)
        or not 0 < n <= r.BUDGET
        or obs.dtype != np.float16
        or not np.isfinite(obs[1]).all()
    ):
        raise ValueError("Bad attention recording")
    return (
        torch.tensor(obs[1]).unsqueeze(0),
        torch.from_numpy(r.position(hw).astype(np.float32)).reshape(1, n, 5),
        torch.ones(1, n, 1),
        torch.from_numpy(neighbours(hw, n)).unsqueeze(0),
    )


@torch.inference_mode()
def logit(net, prepared, hw):
    values = net(*prepared).reshape(hw).numpy()
    if not np.isfinite(values).all():
        raise ArithmeticError("Nonfinite logits")
    return values


def decide(logits, mode, size):
    v = np.asarray(logits)
    if not np.isfinite(v).all() or v.ndim != 2 or not v.size or mode not in NEW:
        raise ValueError("Invalid mask request")
    if mode.endswith("_ratio"):
        return estimated(geometry(size, v.shape), r.sigmoid(v.astype(np.float64)))
    return v >= 0
