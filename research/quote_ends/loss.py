"""Conditional quotation losses on physical glyph intervals, for training only."""

from __future__ import annotations

import torch


def edge_cost(log_views, log_strips, member, question, bounds, targets, width):
    """Recover the strip given either end, pooling all its addresses per page.

    member[b] lists the disjoint consecutive owners of page b in reading order,
    padded on the right with -1. bounds give local passage start ownership,
    excluding each owner window's copy of the question. targets are padded
    local flattened band indices, including that question. Each page must
    have at least one target. All targets are distinct, equal-width spans.
    """
    if width < 1 or log_strips.ndim != 2 or log_strips.shape[1] % width:
        raise ValueError("Need a complete interval band")
    n, u = member.shape
    views = log_strips.size(0)
    if (
        not u
        or member.shape != log_views.shape
        or bounds.shape != (views, 2)
        or question.shape != (views,)
        or targets.ndim != 2
        or targets.shape[0] != views
    ):
        raise ValueError("Mismatched owners, starts or lengths")
    owners = member.long().clamp_min(0)
    active = member >= 0
    begin, stop = bounds.long()[owners].unbind(-1)
    count = (stop - begin).masked_fill(~active, 0)
    edges = count.cumsum(1)
    # offset + a global start yields the local mark in the question+view.
    offset = question.long()[owners] + begin - (edges - count)
    site = targets.long()[owners]
    valid = (site >= 0) & active.unsqueeze(-1)
    start = site.clamp_min(0) // width - offset.unsqueeze(-1)
    last = start + site.clamp_min(0) % width
    step = torch.arange(width, device=site.device)
    per_view = log_strips.shape[1]

    # All exact targets and same-left alternatives belong to the same owner.
    def mass(indices, owner, prior, mask):
        key = owner * per_view + indices
        score = log_strips.reshape(-1)[key.masked_fill(~mask, 0)] + prior
        return score.masked_fill(~mask, -torch.inf).flatten(1).logsumexp(1)

    z = mass(site, owners[:, :, None], log_views[:, :, None], valid)
    possible = start[..., None] + step < edges[:, -1, None, None, None]
    a = mass(
        site[..., None].clamp_min(0) // width * width + step,
        owners[:, :, None, None],
        log_views[:, :, None, None],
        valid[..., None] & possible,
    )
    # Fix the right mark. A longer answer may begin in an earlier window.
    starts = (last[..., None] - step).flatten(1)
    slots = torch.searchsorted(edges, starts.clamp_min(0), right=True).clamp_max(u - 1)
    local = starts + offset.gather(1, slots)
    keys = local * width + step.repeat(starts.size(1) // width)
    ok = valid[..., None].expand(-1, -1, -1, width).reshape(n, -1) & (starts >= 0)
    b = mass(keys, owners.gather(1, slots), log_views.gather(1, slots), ok)
    return ((a - z) + (b - z)) * 0.5
