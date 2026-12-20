"""Keep a spatial scaffold and the marks its neighbours fail to predict.

All indices address the original raster in reading order. Prediction is over
the merged encoder directions. The teacher and language decoder stay frozen.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import math
import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 2048
SMALL = 64


def unit(features):
    return F.normalize(features.float(), dim=-1)


class Predictor(nn.Module):
    def __init__(self, width=WIDTH, neck=96, hidden=256):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(width, neck), nn.LayerNorm(neck), nn.SiLU()
        )
        self.correct = nn.Sequential(
            nn.Linear(neck * 4 + 4, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, width),
        )
        nn.init.zeros_(self.correct[-1].weight)
        nn.init.zeros_(self.correct[-1].bias)

    def forward(self, neighbours, flags):
        """Four visible unit vectors in raster order, plus parity and edge flags."""
        projected = self.project(neighbours)
        source = torch.cat((projected.flatten(1), flags.to(projected.dtype)), dim=-1)
        return neighbours.mean(dim=1) + self.correct(source).float()


def size(grid):
    t, h, w = grid
    if t != 1 or h % 2 or w % 2 or min(h, w) < 2 or h * w > 4 * 3072:
        raise ValueError("Expected one rectangular image with 2×2 merges")
    return h // 2, w // 2


def count(height, width):
    n = height * width
    return n if n <= SMALL else (n + 1) // 2


@lru_cache(maxsize=512)
def smaller(height, width):
    """Nearest allowed grid to an isotropic resize in log scale."""
    if height < 1 or width < 1:
        raise ValueError("Positive image required")
    n = height * width
    if n <= SMALL:
        return height, width
    k = count(height, width)

    def ratio(v, total):
        return math.log(v * math.sqrt(2) / total) ** 2

    best = None
    for h in range(1, min(k, height) + 1):
        # Once h is fixed, the closest w is a neighbour of w0 or a boundary.
        upper = min(width, k // h)
        low = int(width / math.sqrt(2))
        for w in (max(1, min(upper, low)), max(1, min(upper, low + 1))):
            pair = (ratio(h, height) + ratio(w, width), h, w)
            if best is None or pair < best:
                best = pair
    return best[1], best[2]


@dataclass(frozen=True)
class Stencil:
    n: int
    anchors: torch.Tensor
    hidden: torch.Tensor
    corners: torch.Tensor
    flags: torch.Tensor
    checker: torch.Tensor

    def examples(self, targets):
        if targets.ndim != 2 or targets.shape[0] != self.n:
            raise ValueError("Grid length mismatch")
        return targets[self.corners], self.flags, targets[self.hidden]

    def residuals(self, targets, net=None):
        neighbours, flags, hidden = self.examples(targets)
        guess = net(neighbours, flags) if net is not None else neighbours.mean(dim=1)
        return (guess - hidden).square().sum(dim=-1)

    def indices(self, loss, budget):
        if (
            tuple(loss.shape) != (len(self.hidden),)
            or not len(self.anchors) <= budget <= self.n
        ):
            raise ValueError("Incorrect number of predictions or budget")
        # Preserve reading order at exact ties, including the last retained one.
        top = loss.argsort(descending=True, stable=True)[: budget - len(self.anchors)]
        return torch.cat((self.anchors, self.hidden[top])).sort().values


@lru_cache(maxsize=256)
def stencil(height, width, device="cpu"):
    if min(height, width) < 1 or height * width > 3072:
        raise ValueError("Out-of-range picture")
    pos = torch.arange(height * width)
    i, j = pos // width, pos % width
    anchor = ((i % 2) == 0) & ((j % 2) == 0)
    hidden = pos[~anchor]
    ri, ci = i[hidden], j[hidden]
    r0 = ri - ri % 2
    c0 = ci - ci % 2
    bottom = (ri % 2 == 1) & (ri == height - 1)
    right = (ci % 2 == 1) & (ci == width - 1)
    r1 = torch.where(bottom, r0, ri + ri % 2)
    c1 = torch.where(right, c0, ci + ci % 2)
    addresses = torch.stack([r * width + c for r in (r0, r1) for c in (c0, c1)], dim=1)
    bits = torch.stack((ri % 2, ci % 2, bottom, right), dim=1).float()
    even = pos[(i + j) % 2 == 0]
    return Stencil(
        len(pos), *(x.to(device) for x in (pos[anchor], hidden, addresses, bits, even))
    )


def positions(features, grid, method, net=None):
    """Return indices on the device. The small-grid condition is resized upstream."""
    if method not in ("full", "small", "linear", "predict", "grid", "displaced"):
        raise ValueError("Unknown spatial method")
    h, w = size(grid)
    n = h * w
    if features.ndim != 2 or len(features) != n:
        raise ValueError("Mismatched features")
    if method in ("full", "small") or n <= SMALL:
        return torch.arange(n, device=features.device)
    g = stencil(h, w, features.device)
    if method == "grid":
        return g.checker
    if method != "linear" and net is None:
        raise ValueError("Missing learned predictor")
    residual = g.residuals(unit(features), None if method == "linear" else net)
    return g.indices(residual, count(h, w))
