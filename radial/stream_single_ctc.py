"""Hierarchical CTC decoding for a *complete* single-letter output.

A nonempty CTC path for one symbol is a single nonempty run of it surrounded
by blanks. Pool these paths before selecting the letter. For expensive child
groups the same calculation on the parent probabilities is an upper bound.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from torch.nn import functional as F


def one_run(blank, values):
    """Sum paths in binary64. The leading dimensions can include several views."""
    if blank.shape != values.shape[:-1] or not blank.shape[-1]:
        raise ValueError("Expected one weight per frame and sign")
    b = blank.double().unsqueeze(-1)
    z = torch.ones_like(b[..., 0, :])
    live = mass = torch.zeros_like(values[..., 0, :], dtype=torch.float64)
    for null, ink in zip(b.unbind(-2), values.double().unbind(-2), strict=True):
        live = (live + z) * ink
        mass = mass * null + live
        z = z * null
    return mass


@dataclass(frozen=True)
class Choice:
    indices: torch.Tensor
    probability: torch.Tensor
    opened: torch.Tensor
    rival_bound: torch.Tensor
    runner_up: torch.Tensor


def keys(features, views):
    gate, g, q = features
    if (
        gate.ndim != 2
        or views < 1
        or gate.size(0) % views
        or g.shape[:2] != gate.shape
        or q.shape[:2] != gate.shape
    ):
        raise ValueError("Inconsistent views")
    n, t = gate.shape
    root = (-gate.double()).sigmoid().unsqueeze(-1) * F.softmax(g.double(), -1)
    return (
        gate.double().sigmoid().view(n // views, views, t),
        root.view(n // views, views, t, -1),
        q.double().view(n // views, views, t, -1),
    )


def mass(blank, roots, query, weights, groups):
    # The same ordered list of candidate groups across views makes this the
    # mixture of *whole paths*, not independent view switching per time step.
    n, m, t = blank.shape
    ng = groups.size(1)
    at = weights[groups].double()
    logits = torch.bmm(query.reshape(n, m * t, -1), at.flatten(1, 2).transpose(1, 2))
    prob = logits.reshape(n, m, t, ng, -1).softmax(-1)
    p = roots.gather(-1, groups[:, None, None, :].expand(-1, m, t, -1))
    return one_run(blank, (p.unsqueeze(-1) * prob).flatten(3)).mean(dim=1)


@torch.inference_mode()
def winner(features, weights, views=1, *, all_groups=False, first=4):
    if first <= 0 or weights.ndim != 3:
        raise ValueError("Invalid code hierarchy")
    b, g, q = keys(features, views)
    n = b.size(0)
    total, size, dim = weights.shape
    if not n or total != g.size(-1) or dim != q.size(-1) or total * size < 2 or size < 2:
        raise ValueError("Invalid model width")
    upper = one_run(b, g).mean(1)
    if not torch.isfinite(upper).all():
        raise ValueError("Invalid feature distribution")
    # Do not discard ties. Open another level if any remaining group could
    # carry a winner of equal mass. Keep an upper bound on the runner-up.
    order = torch.argsort(upper, descending=True, stable=True)
    ids = torch.full((n,), -1, dtype=torch.int64, device=b.device)
    counts = torch.zeros_like(ids)
    high, rest, second = [torch.zeros_like(upper[:, 0]) for _ in range(3)]
    live = torch.arange(n, device=b.device)
    width = total if all_groups else min(first, total)
    while len(live):
        # Bound peak memory even for a batch of entirely ambiguous inputs.
        done = []
        for sub in live.split(max(1, 8192 // (width * max(1, views)))):
            group = order[sub, :width]
            pool = mass(b[sub], g[sub], q[sub], weights, group)
            code = (group.unsqueeze(-1) * size + torch.arange(size, device=b.device)).flatten(1)
            vals = pool.topk(2, dim=1).values
            best = vals[:, 0]
            if not torch.isfinite(best).all():
                raise ValueError("Invalid glyph probabilities")
            letter = torch.where(pool == best[:, None], code, total * size).amin(1)
            unseen = upper[sub, order[sub, width]] if width < total else torch.zeros_like(best)
            # Roundoff guard in the control comparison. A model giving every
            # legal symbol zero mass requires explicit handling by its caller.
            certain = (
                best > unseen * (1.0 + 1e-10) + 1e-280
                if width < total
                else torch.ones_like(best, dtype=torch.bool)
            )
            ids[sub] = letter
            counts[sub] = width
            high[sub] = best
            rest[sub] = unseen
            second[sub] = torch.maximum(vals[:, 1], unseen)
            done.append(sub[~certain])
        live = torch.cat(done)
        if width == total:
            break
        width = min(4 * width, total)
    if len(live) or (ids < 0).any() or (high <= 0).any():
        raise ValueError("Insufficient supported glyph mass")
    return Choice(ids, high, counts, rest, second)
