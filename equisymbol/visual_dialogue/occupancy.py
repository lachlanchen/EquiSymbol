"""One visible occurrence or vacancy per role. Site zero means vacant.

For logits [B, roles, 1+sites], increasing every term of an entire row
including the vacancy by the same constant has no effect. Site identity
is independent of pixel content or the reading of the marks at that site.
"""

from __future__ import annotations
from functools import lru_cache

import numpy as np
import torch


@lru_cache(maxsize=10)
def edges(d):
    """Columns are choices at one site. Rows are sets of still-free roles."""
    if isinstance(d, bool) or not isinstance(d, int) or not 1 <= d <= 10:
        raise ValueError("Use between one and ten roles")
    avail = np.arange(1 << d, dtype=np.int64)[:, None]
    roles = np.array([0, *[1 << n for n in range(d)]], dtype=np.int64)
    take = avail & roles
    after = avail - take
    valid = take == roles
    return after, valid


@lru_cache(maxsize=24)
def table(d, device):
    after, valid = edges(d)
    return (
        torch.tensor(after, device=device).flatten(),
        torch.tensor(~valid, device=device),
    )


def log_total(x, joint=True):
    """Log partition relative to all roles vacant. Keep all per-case terms.

    Only one of the two axes is small, so eliminate in the direction of
    the physical sites. The all-zero path keeps every sum finite.
    """
    n, d, k = x.shape
    if not x.is_floating_point() or k < 1:
        raise ValueError("Use floating point logits and include the vacancy")
    if not joint:
        return (torch.logsumexp(x, -1) - x[..., 0]).sum(-1)
    after, invalid = table(d, x.device)
    score = (x[:, :, 1:] - x[:, :, :1]).transpose(1, 2)
    score = torch.cat((score.new_zeros((n, k - 1, 1)), score), dim=-1)
    # Reverse the sequence once so the max decoder traces in forward order.
    z = x.new_zeros((n, 1 << d))
    if k == 1:
        return x[:, 0, 0] * 0
    for j in reversed(range(k - 1)):
        terms = z.index_select(1, after).view(n, 1 << d, d + 1)
        terms = terms + score[:, j, None, :]
        z = torch.logsumexp(terms.masked_fill(invalid, -torch.inf), dim=-1)
    return z[:, -1]


def legal(assignments):
    if assignments.ndim != 2:
        raise ValueError("A batch of allocation rows is required")
    ordered = assignments.sort(-1).values
    return ~((ordered[:, 1:] > 0) & (ordered[:, 1:] == ordered[:, :-1])).any(-1)


def loss(logits, targets, joint=True):
    """Return per-form negative log likelihood. A collision is impossible."""
    if logits.shape[:2] != targets.shape or targets.dtype != torch.long:
        raise ValueError("Need one address per row")
    z = log_total(logits, joint)
    chosen = logits.gather(-1, targets[..., None])[..., 0]
    costs = z - (chosen - logits[..., 0]).sum(-1)
    return costs.masked_fill(~legal(targets), torch.inf) if joint else costs


def solve(logits, joint=True):
    """Decode whole assignments with deterministic vacancy-first ties.

    Return 1-based site indices or zero. This step is deliberately on the CPU
    in binary64 for single-page response and covers batches in the same order.
    """
    x = np.asarray(logits, dtype=np.float64)
    n, d, k = x.shape
    if k < 1 or not np.isfinite(x).all():
        raise ValueError("Empty or non-finite scores")
    if not joint:
        return np.argmax(x, axis=-1)
    after, valid = edges(d)
    z = np.zeros((n, 1 << d))
    terms = np.zeros((n, 1, d + 1))
    back = []
    for j in reversed(range(1, k)):
        terms[:, 0, 1:] = x[:, :, j] - x[:, :, 0]
        votes = z[:, after] + terms
        votes[:, ~valid] = -np.inf
        back.append(votes.argmax(-1))
        z = votes.max(-1)
    rows = np.arange(n)
    free = np.full(n, (1 << d) - 1, dtype=np.int64)
    result = np.zeros((n, d + 1), dtype=np.int64)
    for j, t in enumerate(reversed(back), 1):
        act = t[rows, free]
        result[rows, act] = j
        free = after[free, act]
    return result[:, 1:]
