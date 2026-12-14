"""Each object votes with unit total weight, even in a contiguous string of narrow signs."""

import torch
from torch.nn import functional as F


def grid_labels(labels, h, w):
    """Return at most one target and weight at each 4-pixel voting site.

    A real interior wins over an adjacent thin object's centre fallback.
    The paired data check makes sure that every fallback has its own site.
    Nonoverlap and that check make the positive labels permutation invariant.
    """
    if labels.ndim != 3 or labels.shape[1] < 1 or labels.shape[2] != 4:
        raise ValueError("use B x K x 4 boxes")
    options = dict(device=labels.device, dtype=torch.float32)
    y, x = torch.meshgrid(
        torch.arange(h, **options) * 4 + 2, torch.arange(w, **options) * 4 + 2, indexing="ij"
    )
    a, b, r, s = labels.float()[..., None, None].unbind(2)
    valid = (r > a) & (s > b)
    inside = (x >= a) & (x < r) & (y >= b) & (y < s)
    fallback = valid & (x == ((a + r) / 8).floor() * 4 + 2) & (y == ((b + s) / 8).floor() * 4 + 2)
    rank, owner = (inside.to(torch.uint8) * 2 + fallback).max(1)
    member = (rank[:, None] > 0) & (
        owner[:, None] == torch.arange(labels.shape[1], device=labels.device)[None, :, None, None]
    )
    count = member.sum((2, 3), keepdim=True)
    weight = (member / count.clamp_min(1).float()).sum(1)
    edges = torch.stack([x - a, y - b, r - x, s - y], dim=2)
    distance = (edges * member[:, :, None]).sum(1).clamp_min(0.15)
    return rank > 0, distance, weight, count.flatten(1), valid.flatten(1)


def objective(outputs, labels):
    score, quality, pred = outputs
    h, w = score.shape[1:]
    mask, target, weight, count, valid = grid_labels(labels, h, w)
    # No masked indexing or host synchronization. The caller must check the
    # count of unrepresented labels before accepting any segment.
    m = valid.sum().clamp_min(1)
    positive = (F.softplus(-score) * (-score).sigmoid().pow(1.5) * weight).sum() / m
    negative = (F.softplus(score) * score.sigmoid().square() * (~mask)).sum() / labels.shape[0] / 12

    def area(t):
        return (t[:, 0] + t[:, 2]) * (t[:, 1] + t[:, 3])

    common = area(torch.minimum(pred, target))
    overlap = common / (area(pred) + area(target) - common).clamp_min(0.0001)
    quality_cost = F.binary_cross_entropy_with_logits(quality, overlap.detach(), reduction="none")
    geometry = -overlap.clamp_min(0.001).log() + 0.4 * (pred - target).abs().mean(1) / 16
    location = (geometry * weight).sum() / m
    calibration = (quality_cost * weight).sum() / m
    missing = ((count == 0) & valid).sum()
    components = torch.stack([positive, negative, location, calibration, missing]).detach()
    return positive + negative + 0.70 * location + 0.1 * calibration, components
