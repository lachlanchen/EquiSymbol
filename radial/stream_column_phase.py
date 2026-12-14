"""One turn of phase for every printing block. No alphabet or transcription head."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


H = 32
CHANNELS = 32
DILATIONS = (1, 1, 2, 4, 8, 16, 8, 4, 2, 1, 1)
RADIUS = sum(DILATIONS)
SCALE = 14
PACK = 4


class Phase(nn.Module):
    """Read columns of normalised ink. Output real, imaginary, rate and coverage."""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(
                    H if i == 0 else CHANNELS,
                    CHANNELS,
                    (1, 3),
                    padding=(0, d),
                    dilation=(1, d),
                    bias=False,
                ),
                nn.BatchNorm2d(CHANNELS),
            )
            for i, d in enumerate(DILATIONS)
        )
        self.out = nn.Conv2d(CHANNELS, PACK, 1)

    def forward(self, x):
        # x is B × 32 × T, black is 1. A vertical strip is transposed.
        x = x.unsqueeze(2).contiguous(memory_format=torch.channels_last)
        for i, cell in enumerate(self.layers):
            v = cell(x)
            x = F.relu(v if not i else x + v)
        return self.out(x).squeeze(2).float()

    @torch.no_grad()
    def filters(self):
        """Bake batch statistics and the residual paths into one affine per tap."""
        if self.training:
            raise ValueError("freeze statistics before export")
        filters = []
        for i, (conv, bn) in enumerate(self.layers):
            gain = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            w = conv.weight.squeeze(2) * gain[:, None, None]
            if i:
                w[:, :, 1] += torch.eye(CHANNELS, device=w.device)
            b = bn.bias - bn.running_mean * gain
            filters += [b, w.permute(2, 1, 0)]
        filters += [self.out.bias, self.out.weight[:, :, 0, 0].T]
        flat = torch.cat([v.flatten() for v in filters]).cpu().numpy().astype("<f4")
        if not np.isfinite(flat).all():
            raise ValueError("nonfinite filters")
        return flat


def observed(raw):
    """Point estimates of direction, density and fraction of a column in print."""
    a, b, v, f = raw.unbind(1)
    return a, b, F.softplus(v) / SCALE, torch.sigmoid(f)


def lift(turns):
    """Principal lift of directions in *turns*, including neutral endpoint samples."""
    turns = np.asarray(turns, dtype=np.float64)
    if turns.ndim != 1 or not np.isfinite(turns).all():
        raise ValueError("finite angle trace expected")
    delta = np.diff(turns)
    return (
        np.cumsum(np.concatenate(([turns[0]], delta - np.floor(delta + 0.5)))) if turns.size else turns
    )


def intervals(xx, track, length):
    """Interpolate first passages on a piecewise linear path. Correct residual fractional mass globally."""
    xx = np.asarray(xx, dtype=float)
    track = np.asarray(track, dtype=float)
    if (
        track.ndim != 1
        or len(track) < 2
        or xx.shape != track.shape
        or np.any(np.diff(xx) <= 0)
        or not np.isfinite(xx).all()
        or not np.isfinite(track).all()
    ):
        raise ValueError("ordered finite samples required")
    n = min(length, math.floor(track[-1] + 0.5))
    if n <= 0:
        return []
    scale = track[-1] / n
    levels = np.r_[0.125, 0.375, np.arange(1, n), n - 0.375, n - 0.125] * scale
    k = np.searchsorted(np.maximum.accumulate(track), levels).clip(1, len(track) - 1)
    x = xx[k - 1] + (xx[k] - xx[k - 1]) * (
        (levels - track[k - 1]) / (track[k] - track[k - 1]).clip(1e-8)
    )
    # Use two inner crossings to recover the start and end, even with white padding.
    edges = np.r_[1.5 * x[0] - 0.5 * x[1], x[2:-2], 1.5 * x[-1] - 0.5 * x[-2]]
    return edges.clip(0, length).tolist()


def locate(profile, mode):
    """Profile is 4 × T after conversion by observed(). Continuous boundaries are in [0,T]."""
    a, b, r, _ = np.array(profile, dtype=np.float64)
    width = len(a)
    if not np.isfinite(profile).all() or (r < 0).any() or width == 0:
        raise ValueError("invalid line")
    if mode == "phase":
        track = lift(np.r_[0, np.arctan2(b, a) / math.tau, 0])
        xx = np.r_[0, np.arange(width) + 0.5, width]
    elif mode == "rate":
        track = np.r_[0, r.cumsum()]
        xx = np.arange(width + 1)
    else:
        raise ValueError("mode must be phase or rate")
    return intervals(xx, track, width)
