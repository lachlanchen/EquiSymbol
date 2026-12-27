"""Physical match lengths, bucketed start mass and a causal duration law."""

import torch
from torch.nn import functional as F

from equisymbol.reading_on.filter import SMOOTH

LIMIT = 32


def limits(x, maximum=LIMIT):
    """Number of visible positions to the next field boundary, including the start."""
    n = x.size(-1)
    i = torch.arange(n, device=x.device)[None, :]
    boundary = torch.where(x > 0, n, i)
    ends = boundary.flip(1).cummin(1).values.flip(1)
    return (ends - i).clamp_max(maximum)


def common(x, y, maximum=LIMIT):
    """Compare two visible runs, doubling the range with each shift."""
    if maximum < 1 or maximum & (maximum - 1):
        raise ValueError("Use a power-of-two lookahead")
    identical = (x[:, None, :] == y[:, :, None]) & (y[:, :, None] != 0)
    span = identical.to(torch.int32)
    k = 1
    while k < maximum and k < min(x.size(1), y.size(1)):
        rest = F.pad(span[:, k:, k:], (0, k, 0, k))
        span = torch.where(span == k, span + rest, span)
        k *= 2
    return span.long()


def tail(mass, matched, maximum=LIMIT):
    """All start-site mass matching the first d pictures for every d."""
    assert mass.shape == matched.shape
    buckets = mass.new_zeros((*mass.shape[:-1], maximum + 1))
    groups = buckets.scatter_add(-1, matched, mass)
    return groups[..., 1:].flip(-1).cumsum(-1).flip(-1)


def duration(scores):
    # Keep the length-one weight representable, even if every field is short.
    relative = scores - scores.amax(-1, keepdim=True)
    return torch.softmax(relative.clamp_min(-60.0), -1)


def partition(a, b, available):
    """Joint normalizer, no start-dependent length softmax."""
    cdf = F.pad(b.cumsum(-1), (1, 0))
    span = available[:, None, :].expand_as(a) if a.ndim == 3 else available
    return (a * cdf.gather(-1, span)).sum(-1, keepdim=True)


def probabilities(x, y, drawing, sites, switch, ds):
    """Batch by time by duration. One non-copy alternative at duration one."""
    length = ds.size(-1)
    rate = 1 - SMOOTH
    weights = sites.softmax(-1)
    choice = duration(ds)
    z = partition(weights, choice, limits(x, length))
    matched = tail(weights, common(x, y, length), length)
    mass = (matched * choice / z) * (rate * switch.sigmoid().unsqueeze(-1))
    gold = -F.cross_entropy(
        drawing.flatten(0, 1), y.flatten(), reduction="none"
    ).view_as(y)
    fresh = rate * torch.sigmoid(-switch) * gold.exp() + SMOOTH / drawing.size(-1)
    return torch.cat((mass[:, :, :1] + fresh[..., None], mass[:, :, 1:]), -1)


def log_edges(mass):
    possible = mass > 0
    return mass.masked_fill(~possible, 1).log().masked_fill(~possible, -torch.inf)


def reference(scores, n):
    """Exact log likelihood on the time lattice, with autograd."""
    batch, steps, width = scores.shape
    assert n.shape == (batch,) and torch.all((n <= steps) & (n >= 1))
    forward = [scores.new_zeros(batch)]
    for t in range(1, steps + 1):
        size = min(t, width)
        candidates = torch.stack(
            [forward[t - j] + scores[:, t - j, j - 1] for j in range(1, size + 1)], 1
        )
        forward.append(torch.logsumexp(candidates, 1))
    return torch.stack(forward, 1).gather(1, n[:, None])[:, 0]


def likelihood(scores, n, fast=True):
    if scores.is_cuda and fast:
        from .lattice import execute

        return execute(scores, n)
    return reference(scores, n)


def committed(x, answer, pending):
    """Lower bounds on the next 1..D marks from the pre-decision posterior.

    The realized continuation names the event. Its probability bound uses only
    mass carried into the current position. No subsequent jump, draw or
    duration score contributes. Sum the stored positive masses in binary64.
    """
    b, t = answer.shape
    d = pending[0].size(-1)
    assert len(pending) == t
    run = common(x, answer, d)
    sizes = torch.arange(1, d + 1, device=x.device)
    stats = []
    for start in range(0, t, 8):
        active = torch.stack(pending[start : start + 8], 1).double()
        match = run[:, start : start + 8, :, None] >= sizes
        law = active.flip(-1).cumsum(-1).flip(-1)
        stats.append((law * match).sum(-2))
    return torch.cat(stats, 1).view(b, t, d)
