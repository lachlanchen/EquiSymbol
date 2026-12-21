"""Two distributions from a projected page, before the reader sees the question."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, log, sqrt, prod
import numpy as np
from PIL import Image
import torch
from torch import nn
from . import site_budget

DEPTH = 4096
WIDTH = 64
BUDGET = 768
LARGE = 2560
THIN = ("response", "mass", "contrast", "grid")
DENSE = dict(small=768, intermediate=1280, full=LARGE)
MODES = (*THIN, *DENSE)


class Estimator(nn.Module):
    """Ragged by construction. Two complete categorical laws per physical page."""

    def __init__(self, depth=DEPTH, width=WIDTH):
        super().__init__()
        self.input = nn.Sequential(
            nn.LayerNorm(depth), nn.Linear(depth, width), nn.GELU()
        )
        self.spatial = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.channel = nn.Sequential(nn.GELU(), nn.Linear(width, width))
        self.read = nn.Linear(width, 2)
        self.remainder = nn.Parameter(torch.zeros(1, 2))

    def forward(self, sites, shape):
        h, w = shape
        if min(h, w) < 1 or sites.ndim != 2 or h * w != sites.size(0):
            raise ValueError("Page layout and activations disagree")
        x = self.input(sites.float())
        kernel = self.spatial(x.t().reshape(1, -1, h, w))
        residual = self.channel(kernel.flatten(2).squeeze(0).t())
        values = self.read(x + residual)
        return torch.cat((values, self.remainder + log(h * w)), 0)

    def objective(self, sites, shape, teacher):
        logp = self(sites, shape).log_softmax(0)
        if logp.shape != teacher.shape:
            raise ValueError(
                "Two full measures with one remainder per column are required"
            )
        return -(teacher * logp).sum(0).mean()

    @torch.no_grad()
    def estimate(self, sites, shape):
        if self.training:
            raise ValueError("Set evaluation mode")
        a = self(sites, shape).softmax(0).cpu().numpy()
        if not np.isfinite(a).all() or np.any(a[-1] <= 0):
            raise ArithmeticError("Unusable remainder")
        return a


def load(weights, sha256, device):
    import hashlib
    from pathlib import Path
    from safetensors.torch import load as read

    b = Path(weights).read_bytes()
    if hashlib.sha256(b).hexdigest() != sha256:
        raise ValueError("Changed site estimator")
    est = Estimator()
    est.load_state_dict(read(b), strict=True)
    return est.eval().requires_grad_(False).to(device)


def raster(shape, budget):
    h, w = shape
    if not (min(h, w) > 0 and 1 <= budget <= h * w):
        raise ValueError("Invalid spatial budget")
    bands = max(ceil(budget / w), min(budget, h, round(sqrt(budget * h / w))))
    ids = []
    for i in range(bands):
        y = (2 * i + 1) * h // (2 * bands)
        n = (i + 1) * budget // bands - i * budget // bands
        ids.extend(y * w + (2 * j + 1) * w // (2 * n) for j in range(n))
    return tuple(ids)


def details(image, shape):
    """Measure second differences at the original large view's pixel pitch."""
    h, w = shape
    view = image.convert("RGB").resize((w * 32, h * 32), Image.Resampling.BICUBIC)
    data = np.asarray(view.convert("L"), dtype=np.int16)
    x = np.pad(data, ((0, 0), (1, 1)), mode="edge")
    y = np.pad(data, ((1, 1), (0, 0)), mode="edge")
    edge = np.abs(x[:, :-2] + x[:, 2:] - 2 * data) + np.abs(y[:-2] + y[2:] - 2 * data)
    return edge.reshape(h, 32, w, 32).sum(axis=(1, 3), dtype=np.int64).ravel()


def largest(values, k):
    return tuple(sorted(np.argsort(-values, kind="stable")[:k].tolist()))


@dataclass(frozen=True)
class Plan:
    mode: str
    shape: tuple[int, int]
    keep: tuple[int, ...]
    prediction: np.ndarray | None = None
    choice: site_budget.Removal | None = None

    def __post_init__(self):
        if (
            self.mode not in MODES
            or len(self.shape) != 2
            or min(self.shape) <= 0
            or not self.keep
            or self.keep[0] < 0
            or self.keep[-1] >= prod(self.shape)
            or any(i >= j for i, j in zip(self.keep, self.keep[1:]))
        ):
            raise ValueError("Selection is not a valid ordered set of sites")

    def record(self):
        out = dict(mode=self.mode, shape=list(self.shape), keep=list(self.keep))
        if self.prediction is not None:
            out["prediction"] = self.prediction.tolist()
        if self.choice is not None:
            out["certificate"] = self.choice.record()
        return out


def choose(mode, shape, *, image=None, prediction=None, budget=BUDGET):
    n = prod(shape)
    k = min(n, budget)
    if mode in DENSE:
        return Plan(mode, shape, tuple(range(n)))
    if mode == "contrast":
        return Plan(mode, shape, largest(details(image, shape), k))
    if mode == "grid":
        return Plan(mode, shape, raster(shape, k))
    if prediction is None or prediction.shape != (n + 1, 2):
        raise ValueError("Expected two site measures")
    b, m = prediction.T
    if mode == "response":
        result = site_budget.minimum(b, m, k)
        site_budget.certificate(b, m, result)
        return Plan(mode, shape, result.keep, prediction, result)
    if mode == "mass":
        return Plan(mode, shape, largest(m[:-1], k), prediction)
    raise ValueError("Unknown site choice")
