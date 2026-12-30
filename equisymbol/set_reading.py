"""A distribution on finite sets of visible source intervals.

Only requested groups enter the loss explicitly. Unrequested groups are
integrated using the total rate. A displayed item conserves one address
and its complete glyph sequence, even if other occurrences support it.
"""

from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
import math
import torch
from torch.nn import functional as F
import numpy as np

TAU = math.log(2)


def log_intensity(strength):
    """log(softplus) without losing the gradient at very low rates."""
    a = strength.double()
    return torch.where(a < -37, a, F.softplus(a.clamp_min(-37), threshold=40.0).log())


def log_seen(log_rate):
    """log probability that Poisson(rate) produced at least one event."""
    x = log_rate.double()
    return torch.where(x < -37, x, (-torch.expm1(-x.clamp(min=-37, max=7).exp())).log())


def pool_log(logs, group, max_items):
    """Stable sums by document and requested item. Padding is group −1."""
    if group.ndim != 2 or logs.shape != group.shape or max_items < 1:
        raise ValueError("Expected aligned, grouped addresses")
    active = group >= 0
    slots = group.clamp_min(0)
    peak = logs.new_full((len(group), max_items), -torch.inf)
    peak.scatter_reduce_(
        1,
        slots,
        logs.detach().masked_fill(~active, -torch.inf),
        reduce="amax",
        include_self=True,
    )
    peak = peak.masked_fill(peak.isneginf(), 0.0)
    scaled = (logs - peak.gather(1, slots)).masked_fill(~active, -torch.inf).exp()
    values = logs.new_zeros(peak.shape).scatter_add_(1, slots, scaled)
    present = values > 0
    return values.masked_fill(~present, 1.0).log() + peak, present


def set_loss(reading, prior, members, target, group, maximum, language):
    """Count each page once, even when one item crosses multiple windows.

    Each target address is owned by exactly one view and belongs to at most
    one requested group. Group indices are local to a whole document.
    """
    if target.shape != group.shape or reading.logits.shape[0] != group.shape[0]:
        raise ValueError("One group number per requested address")
    rates = log_intensity(reading.strength) + prior.double()
    ix = members.clamp_min(0)
    invalid = members < 0
    total = rates.exp()[ix].masked_fill(invalid, 0).sum(1)
    # Invalid local addresses may have score -inf. Mask before any subtraction.
    band = reading.logits.double()
    local = band.gather(1, target.clamp_min(0))
    lam = local + (rates - torch.logsumexp(band, dim=1))[:, None]
    gids = group[ix].masked_fill(invalid[:, :, None], -1).flatten(1)
    log_r, active = pool_log(lam[ix].flatten(1), gids, maximum)
    requested = (log_r.exp() + log_seen(log_r)).masked_fill(~active, 0).sum(1)
    label = F.cross_entropy(
        reading.language[ix[:, 0]].float(), language, reduction="none"
    )
    return total - requested, label


@dataclass(frozen=True)
class Part:
    start: int
    end: int
    mass: float
    witness: float
    places: int

    @property
    def chance(self):
        return -math.expm1(-self.mass)


@dataclass(frozen=True)
class Choice:
    pooled: tuple[Part, ...]
    individual: tuple[Part, ...]
    single: tuple[Part, ...]
    inspected: tuple[int, ...]
    total: float
    nearest_gap: float

    def __post_init__(self):
        if len(self.single) != min(1, len(self.pooled)):
            raise ValueError("A single choice cannot invent an answer")


def choose(identities, band, *, exhaustive=False):
    """Exact threshold decision on the rectangular page band of rates.

    identities[i] is the physical key of one glyph. A key must be a
    hashable value whose equality means identical ink. Imprecise distances
    cannot serve as equivalence classes. Columns are lengths minus one.
    """
    x = np.asarray(band, dtype=np.float64)
    tokens = tuple(identities)
    if x.ndim != 2 or x.shape[0] != len(tokens) or not tokens or not x.shape[1]:
        raise ValueError("Expected one nonempty row per mark")
    if not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Rates must be finite and nonnegative")
    n, width = x.shape
    # Stable total over the actual column. A repeated phrase cannot mix
    # two lengths, so every group's rate is bounded by this quantity.
    limits = x.sum(axis=0, dtype=np.float64)
    candidates, visited = [], []
    gap = TAU
    for k, limit in enumerate(limits, 1):
        count = n - k + 1
        if k > 1 and np.any(x[max(0, count) :, k - 1]):
            raise ValueError("A rate extends beyond the source")
        if count < 1:
            continue
        # Never prune a close sum. For n<=4096 the relative margin exceeds
        # the worst-case error of n-1 binary64 additions at this threshold.
        if not exhaustive and n <= 4096 and limit < TAU * (1.0 - 1e-11):
            gap = min(gap, max(0.0, TAU - limit * (1.0 + 1e-11)))
            continue
        visited.append(k)
        col = x[:count, k - 1]
        groups = defaultdict(list)
        for i in np.flatnonzero(col).tolist():
            groups[tokens[i : i + k]].append(i)
        for positions in groups.values():
            mass = math.fsum(col[i] for i in positions)
            gap = min(gap, abs(mass - TAU))
            if mass > TAU:
                winner = max(positions, key=col.__getitem__)
                candidates.append(
                    Part(winner, winner + k, mass, float(col[winner]), len(positions))
                )
    accepted = tuple(sorted(candidates, key=lambda e: (e.start, e.end)))
    individual = tuple(p for p in accepted if p.witness > TAU)
    single = () if not accepted else (max(accepted, key=lambda e: e.mass),)
    return Choice(accepted, individual, single, tuple(visited), math.fsum(limits), gap)
