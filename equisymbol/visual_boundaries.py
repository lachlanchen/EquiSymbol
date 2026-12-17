"""Detect addressable ink in a printed line without a class inventory.

The network sees the whole row. Only center columns and left/right distances
are predicted. Pooling uses original nonzero column support, never resized ink.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file

from .drawing_bands import HEIGHT, scope

RADIUS = 40
BINS = RADIUS + 1
MODES = ("single", "pooled")


def _block(source, n, k=3):
    return nn.Sequential(
        nn.Conv2d(source, n, k, (2, 1), k // 2, bias=False), nn.BatchNorm2d(n), nn.SiLU()
    )


class Strip(nn.Module):
    """Preserve horizontal step size through the full context encoder."""

    def __init__(self, n, d):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv1d(n, n, 5, padding=2 * d, dilation=d, bias=False),
            nn.BatchNorm1d(n),
            nn.SiLU(),
            nn.Conv1d(n, n, 1, bias=False),
            nn.BatchNorm1d(n),
        )

    def forward(self, h):
        return F.silu(h + self.layer(h))


class Boundaries(nn.Module):
    def __init__(self):
        super().__init__()
        self.eye = nn.Sequential(
            _block(1, 16, 5), _block(16, 32, 5), _block(32, 48), _block(48, 64), _block(64, 96)
        )
        self.line = nn.Sequential(*(Strip(96, d) for d in (1, 2, 4, 2, 1)))
        self.read = nn.Sequential(
            nn.Conv1d(96, 96, 1, bias=False),
            nn.BatchNorm1d(96),
            nn.SiLU(),
            nn.Conv1d(96, 1 + 2 * BINS, 1),
        )
        with torch.no_grad():
            self.read[-1].bias[0].fill_(-3.0)

    def forward(self, pixels):
        if pixels.ndim != 3 or pixels.shape[1] != HEIGHT:
            raise ValueError("Use measured 32-row lines")
        z = pixels[:, None].to(self.eye[0][0].weight.dtype, memory_format=torch.channels_last) * (
            1 / 255.0
        )
        return self.read(self.line(self.eye(z).squeeze(2))).float()

    @classmethod
    def restore(cls, path, digest, device="cpu"):
        if sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError("Wrong drawing detector")
        net = cls()
        net.load_state_dict(load_file(str(path)), strict=True)
        return net.eval().requires_grad_(False).to(device)


def peaks(logits):
    p = logits[:, 0].sigmoid()
    return torch.where(p == F.max_pool1d(p[:, None], 7, 1, 3).squeeze(1), p, 0)


def cut(logit, live, center, sign, mode):
    """Distances are inclusive. A tie uses the nearer boundary.

    For fixed center, displacements sweep nested prefixes of a ray.
    Two such prefixes contain identical ink iff they contain the same
    number of nonempty columns. The centers themselves stay fixed.
    """
    if mode not in MODES or sign not in (-1, 1) or live.ndim != 1 or not 0 <= center < len(live):
        raise ValueError("Expected one direction of a measured row")
    n = min(len(logit), 1 + (center if sign == -1 else len(live) - 1 - center))
    if n < 1:
        raise ValueError("No cut is available")
    logits = logit[:n]
    if mode == "single":
        return int(np.argmax(logits))
    order = live[center::-1] if sign == -1 else live[center:]
    classes = np.cumsum(order[:n], dtype=np.int64)
    profile = np.asarray(logits, dtype=np.float64)
    mass = np.bincount(classes, weights=np.exp(profile - profile.max()))
    return int(classes.searchsorted(mass.argmax()))


@dataclass(frozen=True)
class Drawing:
    column: int
    score: float
    rect: tuple[int, int, int, int]


def choose(values, cols, scores, origin, ink, mode):
    """Choose cuts before suppressing overlaps. Empty regions carry no glyph."""
    if not len(cols):
        return []
    live = ink.any(0)
    proposed = []
    for j in np.lexsort((cols, -scores)):
        m = int(cols[j])
        left = m - cut(values[j, :BINS], live, m, -1, mode)
        end = m + 1 + cut(values[j, BINS:], live, m, 1, mode)
        # Moving across white columns does not change any returned ink.
        hits = np.flatnonzero(live[left:end])
        if not hits.size:
            continue
        lo = left + int(hits[0])
        hi = left + int(hits[-1]) + 1
        if any(max(lo, g.rect[0]) < min(hi, g.rect[2]) for g in proposed):
            continue
        rect = (lo, origin, hi, origin + ink.shape[0])
        proposed.append(Drawing(m, float(scores[j]), rect))
    return sorted(proposed, key=lambda g: g.rect[0])


def decode(values, columns, scores, views, mode):
    batches = []
    start = 0
    for i, (origin, ink) in enumerate(views):
        top = int(np.searchsorted(columns[:, 0], i, side="right"))
        batches.append(
            choose(values[start:top], columns[start:top, 1], scores[start:top], origin, ink, mode)
        )
        start = top
    return batches


@torch.inference_mode()
def detect(net, ink, boxes, level, mode="pooled"):
    """From an unmarked native plane and camera line measurements to raw rectangles."""
    if mode not in MODES or not 0 <= level <= 1.01 or ink.ndim != 2 or ink.dtype != np.uint8:
        raise ValueError("Use an unmodified input and a supported boundary decision")
    if not np.isfinite(level):
        raise ValueError("Invalid threshold")
    width = ink.shape[1]
    if not (1 <= len(boxes) <= 512 and 1 <= width <= 32768):
        raise ValueError("Unsupported line budget")
    destination = next(net.parameters()).device
    cap = max(1, min(64, 32768 // width))
    all_rows = []
    for i in range(0, len(boxes), cap):
        views = []
        samples = []
        for j in range(i, min(i + cap, len(boxes))):
            y, t, z = scope(ink, boxes, j)
            views.append((y, ink[y:t]))
            samples.append(z)
        logits = net(torch.from_numpy(np.stack(samples)).to(destination))
        centers = peaks(logits)
        # Transfer only scores first. The threshold is chosen on disjoint plain text.
        scores = centers.cpu().numpy()
        where = np.argwhere(scores >= level)
        if not len(where):
            continue
        if len(where) > 4096:
            raise ValueError("Too many proposed marks")
        ids = torch.as_tensor(where, dtype=torch.long, device=destination)
        sides = logits[ids[:, 0], 1:, ids[:, 1]].cpu().numpy()
        all_rows.extend(
            g for row in decode(sides, where, scores[tuple(where.T)], views, mode) for g in row
        )
    return all_rows
