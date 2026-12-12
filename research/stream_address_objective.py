"""Differentiable address likelihood for a dynamic number of page symbols."""

from __future__ import annotations

from dataclasses import dataclass
import torch
from torch.nn import functional as F


@dataclass
class Supervision:
    # CTC class zero means blank. The other classes are physical key rows + 1.
    addresses: torch.Tensor
    counts: torch.Tensor
    full: torch.Tensor
    empty: torch.Tensor
    reachable: torch.Tensor


def labels(seqs, orders, steps):
    targets = []
    whole = []
    possible = []
    sizes = []
    for seq, order, n in zip(seqs, orders, steps, strict=True):
        order = list(order)
        if not order or len(order) != len(set(order)):
            raise ValueError("Need unique addresses")
        column = tuple(1 + order.index(i) for i in sorted(order))
        items = tuple(seq)
        target = column if items == (1,) else tuple(i - 1 for i in items)
        if not 0 < n or not all(0 < k <= len(order) for k in target):
            raise ValueError("Invalid training address")
        whole.append(target == column)
        reach = len(target) + sum(a == b for a, b in zip(target, target[1:])) <= n
        if not reach and not whole[-1]:
            raise ValueError("No alignment for a named response")
        possible.append(reach)
        if reach:
            targets.extend(target)
        sizes.append(len(target) if reach else 0)
    counts = torch.tensor(sizes, dtype=torch.long)
    full = torch.tensor(whole, dtype=torch.bool)
    return Supervision(
        torch.tensor(targets, dtype=torch.long),
        counts,
        full,
        (counts == 0) & ~full,
        torch.tensor(possible, dtype=torch.bool),
    )


def log_address(scores, lengths, target: Supervision):
    """Return log probability of each full answer, not its most likely program.

    Use first whole frame for a positive sum. The difference of two products
    loses precision when the column event is rare. All valid named paths
    are counted with the combined blank, including repeated locations.
    """
    valid = torch.arange(scores.shape[1], device=scores.device)[None] < lengths[:, None]
    a = scores.log_softmax(-1)
    combined = torch.logaddexp(a[:, :, 0], a[:, :, 1])
    merged = torch.cat((combined.unsqueeze(2), a[:, :, 2:]), 2)
    # Every unreachable column path has an empty placeholder at this call.
    named = -F.ctc_loss(
        merged.transpose(0, 1).contiguous(),
        target.addresses,
        lengths,
        target.counts,
        reduction="none",
        zero_infinity=False,
    )
    blank = a[:, :, 0].masked_fill(~valid, 0)
    d = combined.masked_fill(~valid, 0)
    before = F.pad(blank.cumsum(1)[:, :-1], (1, 0))
    after = F.pad(d.flip(1).cumsum(1).flip(1)[:, 1:], (0, 1))
    global_mass = (before + a[:, :, 1] + after).masked_fill(~valid, -torch.inf).logsumexp(1)
    total = torch.where(target.reachable, torch.logaddexp(named, global_mass), global_mass)
    return torch.where(target.empty, blank.sum(1), torch.where(target.full, total, named))
