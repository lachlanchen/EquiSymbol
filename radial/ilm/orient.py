"""Predict a visual contrast, then orient two protected addresses.

The scalar agreement is a cosine, separate from the original address posterior.
Only the relative order can change. Neither an outside vocabulary nor OCR is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import math

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load
from . import point

WIDTH = 64
RIDGE = 0.01


class Filter(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.op = nn.Conv1d(WIDTH, WIDTH, 3, padding=dilation, dilation=dilation)

    def forward(self, x, visible):
        # Apply the boundary *after* the affine map, including its learned bias.
        u = (self.norm(x) * visible).transpose(1, 2)
        y = self.op(u).transpose(1, 2)
        return (x + F.silu(y)) * visible


class Compass(nn.Module):
    """Read physical mark features in order and emit one signed direction."""

    def __init__(self):
        super().__init__()
        self.mix = nn.Linear(WIDTH + 3, WIDTH)
        self.layers = nn.ModuleList(Filter(d) for d in (1, 2, 4, 8))
        self.norm = nn.LayerNorm(WIDTH)
        self.pool = nn.Linear(WIDTH, 1)
        self.read = nn.Sequential(
            nn.Linear(2 * WIDTH, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, WIDTH)
        )
        self.register_buffer("scale", torch.eye(WIDTH, dtype=torch.float64))

    def forward(self, local, lengths):
        i = torch.arange(local.shape[1], device=local.device)[None, :]
        length = lengths[:, None]
        mask = i < length
        pos = (2 * i + 1 - length).float() / length
        coords = torch.stack((pos, (i == 0).expand_as(pos), i == length - 1), dim=-1)
        h = self.mix(torch.cat((local, coords), -1)) * mask[..., None]
        for layer in self.layers:
            h = layer(h, mask[..., None])
        h = self.norm(h)
        weight = self.pool(h).squeeze(-1).masked_fill(~mask, -torch.inf).softmax(-1)
        first = (h * weight[..., None]).sum(1)
        peak = h.masked_fill(~mask[..., None], -torch.inf).amax(1)
        return F.normalize(self.read(torch.cat((first, peak), -1)), dim=-1, eps=1.0e-8)


def transform(delta):
    """Training-only regularized second moment. Preserve zero and odd symmetry."""
    x = torch.as_tensor(delta, dtype=torch.float64)
    if x.ndim != 2 or x.size(-1) != WIDTH or not len(x) or not x.isfinite().all():
        raise ValueError("Expected finite signed visual differences")
    cov = x.T @ x / len(x)
    vals, basis = torch.linalg.eigh(cov)
    ridge = cov.diag().mean() * RIDGE
    if ridge <= 0 or vals[0] + ridge <= 0:
        raise ValueError("Empty target subspace")
    return (basis * (vals + ridge).rsqrt()) @ basis.T


def target(delta, scale):
    """Constant whitening. A truly zero contrast has no directional gradient."""
    return F.normalize(delta.double() @ scale.double(), dim=-1, eps=1.0e-12)


def local_features(visual, samples):
    return visual(samples[..., :256].float() / 255.0)[0]


def features(visual, samples):
    local = local_features(visual, samples)
    visible = samples[..., :256].amax(-1) > 0
    return local * visible[..., None], visible


def mean_at(local, visible, site):
    if site < 0:
        raise ValueError("Expected a positive location")
    start, length = point.decode(site)
    if start + length > len(local):
        raise ValueError("Mark outside the source")
    sl = slice(start, start + length)
    return local[sl].double().sum(0) / visible[sl].sum().clamp_min(1)


@dataclass(frozen=True)
class Order:
    original: tuple[int, int]
    agreement: float | None

    def __post_init__(self):
        if len(self.original) != 2 or any(
            not isinstance(x, int) or x < 0 and x != -2 for x in self.original
        ):
            raise ValueError("Expected two complete span addresses or refusals")
        if (self.agreement is None) != (-2 in self.original):
            raise ValueError("Requires two available addresses for a comparison")
        if self.agreement is not None and (
            not math.isfinite(self.agreement) or abs(self.agreement) > 1.00001
        ):
            raise ArithmeticError("Invalid directional score")

    @property
    def flip(self):
        return self.agreement is not None and self.agreement < 0

    @property
    def positions(self):
        return self.original[::-1] if self.flip else self.original


class Orient:
    """A frozen physical encoder shared with a paired reader and a small separate predictor."""

    def __init__(self, visual, compass):
        self.visual = visual
        self.compass = compass.eval()
        self.device = next(self.visual.parameters()).device
        self.compass.to(self.device)

    @classmethod
    def load(cls, reader, path, pin):
        with Path(path).open("rb") as source:
            blob = source.read(2**20 + 1)
        if len(blob) > 2**20 or sha256(blob).hexdigest() != pin:
            raise ValueError("Unknown directional checkpoint")
        model = Compass()
        model.load_state_dict(load(blob), strict=True)
        if any(not v.isfinite().all() for v in model.state_dict().values()):
            raise ValueError("Nonfinite component")
        return cls(reader.model.visual, model)

    @torch.inference_mode()
    def predict(self, image):
        x = torch.as_tensor(image, device=self.device)
        if x.ndim != 2 or not len(x) or x.shape[1] < 256 or x.dtype != torch.uint8:
            raise ValueError("Use nonempty uint8 optical rows")
        h = local_features(self.visual, x)
        return self.compass(h[None], torch.tensor([len(h)], device=self.device))[0]

    @torch.inference_mode()
    def choose(self, prediction, positions, collect):
        positions = tuple(positions)
        if -2 in positions:
            return Order(positions, None)
        i, j = positions
        d = collect(i) - collect(j)
        p = target(d, self.compass.scale)
        return Order(positions, float(prediction.double().dot(p)))

    @torch.inference_mode()
    def apply(self, question, page, positions):
        """Use the same measured arrays as the paired visual reader."""
        x = torch.as_tensor(page, device=self.device)
        if x.ndim != 2 or x.shape[1] < 256 or x.dtype != torch.uint8:
            raise ValueError("Use a measured page")
        local, visible = features(self.visual, x)
        return self.choose(self.predict(question), positions, lambda i: mean_at(local, visible, i))
