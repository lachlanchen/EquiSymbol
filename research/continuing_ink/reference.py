"""A normalized writer with a soft bookmark for every possible pen position.

The state is a subprobability measure on source positions after seeing
the previous output. The remainder represents a previous literal. Neural
predictions may depend on visible history but never on a sampled pointer.
"""

from __future__ import annotations

from typing import NamedTuple
import torch


class Step(NamedTuple):
    literal: torch.Tensor
    address: torch.Tensor


def links(length, question, width):
    """A page can never continue the last glyph of the question."""
    i = torch.arange(width, device=length.device)[None, :]
    return (i > 0) & (i != question[:, None]) & (i < length[:, None])


def next_address(previous, allowed):
    return (
        torch.cat((torch.zeros_like(previous[..., :1]), previous[..., :-1]), -1)
        * allowed
    )


def shift(previous, allowed, rate):
    moved = next_address(previous, allowed) * rate[..., None]
    return moved, 1.0 - moved.sum(-1, keepdim=True)


def step(literal, address, previous, allowed, rate):
    """All values are probabilities. The last dimension indexes actions."""
    moved, z = shift(previous, allowed, rate)
    return Step(literal * z, address * z + moved)


def teacher(literal, address, rate, marks, target, allowed):
    """NLL per row with no reduction, exact filtering of repeated shapes.

    literal is only the probability of the observed generator action at
    each site. -1 targets are padding after the final 0 (stop).
    """
    prev = torch.zeros_like(address[:, 0])
    total = torch.zeros_like(rate[:, 0])
    for t in range(target.size(1)):
        ok = target[:, t] >= 0
        moved, z = shift(prev, allowed, rate[:, t])
        observed = marks == target[:, t, None]
        pointer = (address[:, t] * z + moved) * observed
        prob = (z[:, 0] * literal[:, t] + pointer.sum(1)).masked_fill(~ok, 1.0)
        total = total - prob.log()
        prev = pointer / prob[:, None]
    return total


class Draw(NamedTuple):
    glyph: torch.Tensor
    probability: torch.Tensor
    posterior: torch.Tensor
    origin: torch.Tensor


def choose(action, marks, width):
    """Pool aliases first, then report the highest conditional-mass witness.

    EOS has index zero. A mask position uses zero address mass. Source
    symbols outside the writer's alphabet have indices from the next
    available index to width-1. A witness of -1 denotes a literal.
    """
    literal, position = action
    out = torch.nn.functional.pad(literal, (0, width - literal.size(-1)))
    out.scatter_add_(-1, marks, position)
    probability, glyph = out.max(-1)
    mass = position * (marks == glyph[:, None])
    best, origin = mass.max(-1)
    n = literal.size(-1)
    generated = literal.gather(1, glyph[:, None].clamp_max(n - 1)).squeeze(-1)
    origin = origin.masked_fill((glyph < n) & (generated >= best), -1)
    return Draw(glyph, probability, mass / probability[:, None], origin)
