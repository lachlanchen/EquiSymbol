"""Continuous source addresses across overlapping fields of visual attention."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
from radial.stream_selection_input import CELLS, INTERVAL

ALIGN = 4


@dataclass(frozen=True)
class Windows:
    question: int
    length: int

    def __post_init__(self):
        if not (self.question > 0 and self.length > 0 and self.step > 0):
            raise ValueError("A positive question must leave space for all legal answer lengths")

    @property
    def width(self):
        return CELLS - self.question

    @property
    def step(self):
        return (self.width - INTERVAL + 1) // ALIGN * ALIGN

    @property
    def count(self):
        return 1 + max(0, (self.length - self.width + self.step - 1) // self.step)

    def __iter__(self):
        for i in range(self.count):
            start = i * self.step
            yield start, min(self.length, start + self.width)

    def coverage(self, begin, end):
        """Number of covering windows, at one or many half-open intervals."""
        a, b = np.asarray(begin), np.asarray(end)
        if ((a < 0) | (b > self.length) | (a >= b) | (b - a > INTERVAL)).any():
            raise ValueError("Illegal address")
        low = np.maximum(0, (b - self.width + self.step - 1) // self.step)
        high = np.minimum(a // self.step, self.count - 1)
        return high - low + 1


def correction(sizes, start, windows, width):
    """GPU vectorization of log coverage by window-local address.

    Padded query and invalid end entries have no hypothesis and a zero adjustment.
    """
    if (
        sizes.ndim != 2
        or sizes.size(1) != 2
        or sizes.size(0) != start.numel()
        or start.ndim != 1
        or windows.shape != start.shape
        or not 1 <= width <= CELLS
    ):
        raise ValueError("Inconsistent local geometry")
    question = sizes[:, 0, None, None]
    i = torch.arange(width, device=sizes.device)[None, :, None] - question + start[:, None, None]
    j = i + torch.arange(1, INTERVAL + 1, device=sizes.device)[None, None, :]
    capacity = CELLS - question
    step = (capacity - INTERVAL + 1) // ALIGN * ALIGN
    upper = torch.minimum(windows[:, None, None] - 1, i // step)
    lower = ((j - capacity + step - 1) // step).clamp_min(0)
    num = upper - lower + 1
    ok = (i >= start[:, None, None]) & (j <= start[:, None, None] + sizes[:, 1, None, None])
    return torch.where(ok, num, 1).float().log().flatten(1)


def marginal(logits, adjustment, owner, cases, positions, credit):
    """One continuous training decision with arbitrary nonempty sparse supervision."""
    if not (
        logits.shape == adjustment.shape
        and logits.size(0) == len(owner)
        and positions.shape == credit.shape
        and positions.size(0) == len(owner)
    ):
        raise ValueError("Incompatible score arrays")
    x = logits.float() - adjustment
    denominator = x.logsumexp(1)
    y = x.gather(1, positions.clamp_min(0).long())
    # Every page has credit somewhere, but a particular field can lack any
    # credit. Keep the empty-field gradient zero without differentiating log 0.
    valid = positions >= 0
    y = torch.where(valid, y + credit.float(), -torch.inf)
    active = valid.any(1)
    numerator = torch.where(active[:, None], y, 0.0).logsumexp(1).masked_fill(~active, -torch.inf)

    def by_page(z):
        table = torch.full((cases,), -torch.inf, dtype=z.dtype, device=z.device)
        hi = table.scatter_reduce(0, owner, z.detach(), reduce="amax")
        mass = hi.new_zeros(cases).scatter_add_(0, owner, (z - hi[owner]).exp())
        return mass.log() + hi

    return by_page(denominator) - by_page(numerator)


def select(plan, local):
    """Average raw masses over every covering field, then maximize at physical addresses."""
    result = np.full((plan.length, INTERVAL), -np.inf, dtype=np.float64)
    counters = np.zeros_like(result, np.int32)
    for (start, end), scores in zip(plan, local, strict=True):
        block = np.asarray(scores, dtype=np.float64).reshape(-1, INTERVAL)[
            plan.question : plan.question + end - start
        ]
        n = end - start
        legal = np.arange(n)[:, None] + np.arange(INTERVAL) < n
        if (
            block.shape != (n, INTERVAL)
            or not np.isfinite(block[legal]).all()
            or np.isfinite(block[~legal]).any()
        ):
            raise ValueError("Incomplete interval scores")
        counters[start:end] += legal
        result[start:end] = np.logaddexp(result[start:end], np.where(legal, block, -np.inf))
    support = counters > 0
    if not np.array_equal(support, np.arange(plan.length)[:, None] + np.arange(INTERVAL) < plan.length):
        raise ArithmeticError("Window gap")
    result[support] -= np.log(counters[support])
    i, j = map(int, np.unravel_index(result.argmax(), result.shape))
    log_mass = result[i, j]
    partition = log_mass + np.log(np.exp(result - log_mass).sum(dtype=np.float64))
    return dict(
        start=i,
        end=i + j + 1,
        score=float(log_mass),
        probability=float(np.exp(log_mass - partition)),
        windows=plan.count,
        views=int(counters[i, j]),
        candidates=int(support.sum()),
    )
