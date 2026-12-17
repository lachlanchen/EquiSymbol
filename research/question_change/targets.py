"""Map the frozen reader's distributions and differential fields to ink addresses."""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np
import torch

from . import paths as d

ROUTES = 64
ANCHORS = 32
DIM = 128
WIDTH = 1024
SEED = 603140


def frame():
    """Rows are assigned a random sign, then 128 columns of the Walsh basis are kept."""
    h = np.ones((1, 1), np.float32)
    while len(h) < WIDTH:
        h = np.block([[h, h], [h, -h]])
    rng = np.random.Generator(np.random.PCG64(SEED))
    sign = rng.choice(np.array([-1.0, 1.0], np.float32), size=(WIDTH, 1))
    w = (h[:, rng.permutation(WIDTH)[:DIM]] * sign) / 32
    assert np.array_equal(w.T @ w, np.eye(DIM))
    return torch.from_numpy(w.copy(order="C"))


@dataclass
class Route:
    codes: torch.Tensor
    mass: torch.Tensor
    retained: torch.Tensor


def competing(start, end, a, b):
    """Keep at most 64 ordered subword routes, even when several hit the same glyphs.

    For aligned teacher boundaries [a_i,b_j), the physical code is
    96*a_i + (b_j-a_i)-1. The training sum over routes adds duplicate mass.
    """
    if start.ndim != 2 or not (start.shape == end.shape == a.shape == b.shape):
        raise ValueError("Expected aligned boundary arrays")
    n, t = a.shape
    if t < 1 or t > d.WINDOW:
        raise ValueError("Invalid teacher window")
    torch._assert_async((torch.isfinite(start) & torch.isfinite(end)).all(), "Nonfinite boundary")
    valid = (a >= 0) & (b > a)
    length = b[:, None, :] - a[:, :, None]
    legal = (valid[:, :, None] & valid[:, None, :] & (length >= 1) & (length <= d.SPAN)).triu_()
    flat = (
        ((start.float()[:, :, None] + end.float()[:, None, :]) * 0.5)
        .masked_fill_(~legal, -torch.inf)
        .flatten(1)
    )
    values, idx = flat.topk(min(ROUTES, t * t), dim=1)
    torch._assert_async(values[:, 0].isfinite().all(), "No complete teacher route")
    left = a.gather(1, idx // t)
    right = b.gather(1, idx % t)
    codes = (left.long() * d.SPAN + right - left - 1).masked_fill_(~torch.isfinite(values), -1)
    weights = torch.softmax(values, 1)
    retained = torch.exp(torch.logsumexp(values, 1) - torch.logsumexp(flat, 1))
    return Route(codes.int(), weights, retained)


def positions(importance, first):
    """Within a passage, take strong sites and an evenly spaced sample of the rest."""
    if first.ndim != 1 or first.shape != importance.shape or not np.isfinite(importance).all():
        raise ValueError("Invalid anchor positions")
    active = np.flatnonzero(first >= 0)
    if len(active) <= ANCHORS:
        return active
    ranked = np.argsort(-importance[active], kind="stable")
    strong = active[ranked[: ANCHORS // 2]]
    other = np.sort(active[ranked[ANCHORS // 2 :]])
    full = other[np.linspace(0, len(other) - 1, ANCHORS // 2, dtype=int)]
    return np.sort(np.concatenate([strong, full]))


def displacements(tokens, start, end, hidden, first, k, matrix):
    """Pairs are adjacent. Origin and question-dependent offsets disappear before scoring.

    Only selected token states need a change of basis. Work on both original rows,
    maintaining separate question widths. The caller guarantees common offsets.
    """
    if not k or k * 2 > len(tokens):
        raise ValueError("Require complete pairs")
    peak = np.maximum(start[: 2 * k].float().cpu().numpy(), end[: 2 * k].float().cpu().numpy())
    which = np.zeros((k, 2, ANCHORS), dtype="i8")
    addr = np.full((k, ANCHORS), -1, dtype="<i2")
    for j in range(k):
        a, b = 2 * j, 2 * j + 1
        x, y = int(first[a]), int(first[b])
        t = tokens.shape[1] - max(x, y)
        starts = tokens["left"][a, x : x + t]
        if not np.array_equal(starts, tokens["left"][b, y : y + t]):
            raise ValueError("Mismatched pair")
        scores = np.maximum(peak[a, x : x + t], peak[b, y : y + t])
        chosen = positions(scores, starts)
        addr[j, : len(chosen)] = starts[chosen]
        which[j, 0, : len(chosen)] = chosen + x
        which[j, 1, : len(chosen)] = chosen + y
    rows = torch.arange(k * 2, device=hidden.device)
    ix = torch.from_numpy(which).to(hidden.device).view(2 * k, -1)
    vectors = hidden[rows[:, None], ix].float()
    basis = (vectors[::2] - vectors[1::2]) @ matrix
    live = torch.from_numpy(addr >= 0).to(hidden.device)[:, :, None]
    direction = center(basis, live)
    torch._assert_async(torch.isfinite(direction).all(), "Nonfinite transfer")
    return addr, direction.cpu().numpy()


def center(vector, mask):
    active = vector * mask
    return (active - active.sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)) * mask
