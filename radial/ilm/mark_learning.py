"""Cross-impression auxiliary learning with a detached and a displaced control."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from math import cos, pi
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .mark_encoder import Encoder, HIDDEN, code_scores, conv

ARMS = ("detached", "predict", "moved")
SEEDS = (604223, 604224, 604225)
STEPS = 12288
BATCH = 256
DECAY = 0.996
PEAK = 0.0015
WARM = 512
MIN_RATE = 0.05


def schedule(sizes, seed, *, steps=STEPS, batch=BATCH):
    """Pair distinct visual identities. Column zero is always the reference."""
    rng = np.random.Generator(np.random.PCG64(seed))
    count = np.asarray(sizes)
    if (
        count.ndim != 1
        or count.dtype.kind not in "iu"
        or not 2 <= batch <= len(count)
        or steps <= 0
        or min(count) < 1
        or max(count) > 128
    ):
        raise ValueError("Use enough identity rows, each with at least one impression")
    ids = np.empty((steps, batch), dtype=np.int32)
    for group in ids:
        group[:] = rng.choice(len(count), batch, replace=False)
    widths = count[ids].astype(np.int64)
    views = rng.integers((widths > 1).astype(np.int64), widths, dtype=np.int32)
    if not ((views < widths).all() and ((views > 0) == (widths > 1)).all()):
        raise ArithmeticError("Invalid view")
    pin = sha256(ids.tobytes() + views.tobytes()).hexdigest()
    return ids, views, pin


def rate(step):
    if step <= WARM:
        return PEAK * step / WARM
    y = (step - WARM) / (STEPS - WARM)
    return PEAK * (MIN_RATE + (1 - MIN_RATE) * (0.5 + 0.5 * cos(pi * y)))


def perturb(ink, rng):
    """Single bounded resampling of the observation and mild stroke variation."""
    n, h, w = ink.shape
    data = torch.rand((n, 10), device=ink.device, generator=rng) * 2 - 1
    angle = 0.17 * data[:, 0]
    a, b = angle.cos(), angle.sin()
    sx = 1 + 0.15 * data[:, 1]
    sy = 1 + 0.15 * data[:, 2]
    matrix = torch.stack(
        (
            a * sx,
            0.14 * data[:, 3] - b,
            0.105 * data[:, 4],
            b + 0.055 * data[:, 5],
            a * sy,
            0.105 * data[:, 6],
        ),
        dim=1,
    ).reshape(n, 2, 3)
    view = ink[:, None]
    grid = F.affine_grid(matrix, view.shape, align_corners=False)
    view = F.grid_sample(view, grid, align_corners=False)
    dark = F.max_pool2d(view, 3, stride=1, padding=1)
    thin = -F.max_pool2d(-view, 3, stride=1, padding=1)
    weight = data[:, 7, None, None, None]
    view = view + 0.32 * weight.relu() * (dark - view) + 0.18 * (-weight).relu() * (thin - view)
    noise = torch.randn((n, h, w), device=ink.device, generator=rng)
    return (
        view[:, 0] * (1 + 0.2 * data[:, 8, None, None])
        + noise * (0.015 + 0.015 * data[:, 9, None, None])
    ).clamp_(0, 1)


def square(top, left):
    """Cover four complete sites with all corresponding input pixels removed."""
    if top.shape != left.shape or top.ndim != 1:
        raise ValueError("One top and left coordinate per sample")
    x = torch.arange(4, device=top.device)
    rows = (x[None, :] - top[:, None] - 0.5).abs() <= 0.5
    cols = (x[None, :] - left[:, None] - 0.5).abs() <= 0.5
    sites = rows[:, :, None] & cols[:, None, :]
    holes = sites.repeat_interleave(8, dim=1).repeat_interleave(8, dim=2)
    return sites, holes


def sample(a, j, v, rng):
    reference = a[j, 0].float() * (1 / 255.0)
    gray = perturb(a[j, v].float() * (1 / 255.0), rng)
    prior = torch.randint(3, (2, len(j)), device=a.device, generator=rng)
    sites, holes = square(*prior)
    return reference, gray, sites, holes


def auxiliary(arm, head, latent, target, sites):
    if arm not in ARMS:
        raise ValueError("Undeclared auxiliary branch")
    source = latent.detach() if arm == "detached" else latent
    proposed = head(source).float()
    # Roll the reference field before gathering matching spatial positions.
    offered = target.detach().float()
    if arm == "moved":
        offered = torch.roll(offered, shifts=1, dims=0)
    cosine = (F.normalize(proposed, dim=1) * F.normalize(offered, dim=1)).sum(dim=1)
    return ((1 - cosine) * sites).sum() / (4 * len(latent))


class Course(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = Encoder()
        self.head = nn.Sequential(conv(HIDDEN, HIDDEN), nn.Conv2d(HIDDEN, HIDDEN, 1))
        self.teacher = deepcopy(self.net.stem).eval().requires_grad_(False)

    @torch.no_grad()
    def follow(self):
        torch._foreach_lerp_(
            list(self.teacher.parameters()), list(self.net.stem.parameters()), 1.0 - DECAY
        )

    def forward(self, arm, ref, image, sites, hole):
        n = len(ref)
        logits = self.net(torch.cat([image, ref]))
        q, k = logits[:n], logits[n:]
        pair = code_scores(q, k)
        j = torch.arange(n, device=q.device)
        alignment = 0.5 * (F.cross_entropy(pair, j) + F.cross_entropy(pair.T, j))
        hidden = self.net.field(image, hole)
        with torch.no_grad():
            data = torch.stack((ref, torch.zeros_like(ref)), dim=1)
            reference = self.teacher(data.contiguous(memory_format=torch.channels_last))
        loss = auxiliary(arm, self.head, hidden, reference, sites)
        with torch.no_grad():
            metrics = torch.stack(
                (
                    alignment.detach(),
                    loss.detach(),
                    (pair.argmax(1) == j).float().mean(),
                    (q * k).sum(1).mean(),
                    q.mean(0).square().sum(),
                )
            )
        return alignment + loss, metrics
