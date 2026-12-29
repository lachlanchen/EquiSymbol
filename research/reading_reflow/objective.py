"""Probability of one named event in each disjoint region and none elsewhere."""

import math

import torch
from torch.nn import functional as F

SEED = 30270101
TOTAL = 16384
BATCH = 32
STEPS = 4
WARM = 512
ARMS = ("point", "region")


def rate(j):
    if not 1 <= j <= TOTAL:
        raise ValueError("Step outside training run")
    if j <= WARM:
        return 0.0003 * j / WARM
    return 0.00002 + 0.00014 * (1.0 + math.cos(math.pi * (j - WARM) / (TOTAL - WARM)))


def regions(points, n, mode):
    """The caller guarantees strictly increasing, interior center bins."""
    if mode not in ARMS:
        raise ValueError("Choose point or region")
    center = (points[..., 0] * 0.5).floor().long()
    if mode == "point":
        return center.unsqueeze(-1), torch.ones_like(
            center, dtype=torch.bool
        ).unsqueeze(-1)
    distance = center[:, 1:] - center[:, :-1]
    left = F.pad(distance, (1, 0), value=n + 3)
    right = F.pad(distance, (0, 1), value=n + 3)
    bins = torch.stack(
        [(center - 1).clamp_min(0), center, (center + 1).clamp_max(n - 1)], -1
    )
    mask = torch.stack(
        [
            (left > 2) & (center > 0),
            torch.ones_like(center, dtype=torch.bool),
            (right > 2) & (center < n - 1),
        ],
        -1,
    )
    return bins, mask


def collect(loc, selected, log_name, valid):
    """The empty band supplies a common product of no-hit probabilities."""
    values = torch.logsumexp((selected + log_name).masked_fill(~valid, -torch.inf), -1)
    return F.softplus(loc).sum(-1) - values.sum(-1)


def naming(gaplog, logits, labels):
    """Return the log probability for a spacing event or one nonblank class."""
    labels = labels.unsqueeze(-1).expand_as(gaplog)
    target = (labels - 1).clamp_min(0)
    ce = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none"
    ).reshape_as(labels)
    return torch.where(labels == 0, F.logsigmoid(gaplog), F.logsigmoid(-gaplog) - ce)


def penalty(dx, dw, bins, points):
    v = points[..., 0, None] * 0.5 - bins - 0.5
    w = torch.log(points[..., 1, None] / 16.0).expand_as(dw)
    return F.smooth_l1_loss(dx, v, beta=0.15, reduction="none") + 2 * F.smooth_l1_loss(
        dw, w, beta=0.15, reduction="none"
    )


def objective(camera, raw, points, labels, directions, mode):
    loc, fields = camera(raw)
    n = loc.shape[1]
    loc = loc.float()
    bins, valid = regions(points, n, mode)
    row = torch.arange(len(raw), device=loc.device)[:, None, None]
    selected, dx, dw, gap = loc[row, bins].unbind(-1)
    geometric = penalty(dx, dw, bins, points)
    key = camera.key(fields[row, bins])
    logits = key @ directions[1:].T
    scaled = logits.float() * camera.scale()
    log_name = naming(gap, scaled, labels) - geometric
    loss = collect(loc[..., 0], selected, log_name, valid).sum() / labels.numel()
    with torch.no_grad():
        evidence = (log_name + selected).masked_fill(~valid, -torch.inf)
        resp = evidence.softmax(-1)
        diagnostics = torch.stack(
            [
                loss.detach(),
                (geometric * resp).sum(-1).mean(),
                (-log_name * resp).sum(-1).mean(),
                loc[..., 0].sigmoid().sum() / labels.numel(),
                resp.amax(-1).mean(),
                resp[..., resp.size(-1) // 2].mean(),
                camera.scale(),
            ]
        )
    return loss, diagnostics


def jitter(ink, points, rng):
    b, h, w = ink.shape
    device = ink.device
    dx = torch.randint(2, (b,), device=device, generator=rng)
    dy = torch.randint(3, (b,), device=device, generator=rng) - 1
    i = torch.arange(b, device=device)
    y = (torch.arange(h, device=device)[None, :] - dy[:, None]) % h
    x = (torch.arange(w, device=device)[None, :] - dx[:, None]) % w
    factor = 0.8 + 0.34 * torch.rand((b, 1, 1), device=device, generator=rng)
    plane = (
        ink[i[:, None, None], y[:, :, None], x[:, None, :]].float() * factor / 255.0
    ).clamp_max_(1.0)
    return plane, torch.stack([points[..., 0] + dx[:, None], points[..., 1]], -1)
