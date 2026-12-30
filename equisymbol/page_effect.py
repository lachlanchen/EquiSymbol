"""Remove any physical page after a full read, keeping every surviving field intact.

Locations are always in the original unfiltered field numbering of the input
to this module. Page identifiers are positive integers in reading order.
All quoted mass and all word votes disappear together on removing a page.
"""

from __future__ import annotations
from dataclasses import dataclass
import math

import numpy as np
from . import sweep_attention as law

TOLERANCE = 1.0e-8


@dataclass(frozen=True, slots=True)
class Answer:
    field: int | None
    start: int | None
    stop: int | None
    word: int | None
    probability: float
    bank_mass: float
    log_partition: float

    @property
    def identity(self):
        return self.field, self.start, self.stop, self.word

    @classmethod
    def native(cls, action):
        return cls(
            action.page,
            action.start,
            action.end,
            action.word,
            action.probability,
            action.bank_mass,
            action.log_partition,
        )


@dataclass(frozen=True, slots=True)
class Removal:
    page: int
    quotation_mass: float
    result: Answer | None
    fallback: bool


def _rows(sheets, pages):
    n = len(sheets)
    if not 1 <= n <= law.PAGES or len(pages) != n:
        raise ValueError("Supply one page index per field")
    if any(
        not isinstance(x, int) or isinstance(x, bool) or x <= 0 or x > 2**31 - 1
        for x in pages
    ) or any(x > y for x, y in zip(pages, pages[1:])):
        raise ValueError("Number pages in positive reading order")
    for row in sheets:
        row.check()
    pos = np.asarray(pages, dtype=np.int64)
    first = np.r_[0, np.flatnonzero(pos[1:] != pos[:-1]) + 1]
    width = np.asarray([s.size for s in sheets], dtype=np.int64)
    return pos[first], first, np.r_[first[1:], n], width


def _original(sheets, selected, width):
    return Answer.native(law.choose(sheets, width, selected))


def _aggregate(sheets, lengths):
    terms = np.array([(s.total, *s.words) for s in sheets], dtype=np.float64)
    return terms + np.log(lengths[:, None])


def _page_probabilities(terms, begins):
    # Use the same denominator for every page. The learned inventory is separate.
    z = float(np.logaddexp.reduce(np.logaddexp.reduce(terms, axis=0)))
    p = np.exp(np.logaddexp.reduceat(terms[:, 0], begins) - z)
    return np.minimum(p, 1.0)


def separate(sheets, pages):
    """Reference implementation. Recompute the old competition per removal."""
    names, begins, ends, width = _rows(sheets, pages)
    masses = _page_probabilities(_aggregate(sheets, width), begins)
    result = []
    for i, key in enumerate(names):
        keep = [j for j, p in enumerate(pages) if p != key]
        answer = _original(sheets, keep, width) if keep else None
        result.append(Removal(int(key), float(masses[i]), answer, False))
    return tuple(result)


def _best(scores, order):
    # Prefix trace including the empty prefix. Retain second place even
    # when it is within the same half of a future concatenation.
    top = np.r_[-np.inf, np.maximum.accumulate(scores)]
    advances = np.maximum.accumulate(
        np.where(scores > top[:-1], np.arange(len(scores)), -1)
    )
    address = np.r_[-1, order[advances]]
    second = np.r_[-np.inf, np.maximum.accumulate(np.minimum(top[:-1], scores))]
    return top, address, second


def remove(sheets, pages):
    """All one-page deletions in O(n * (1+words)) plus explicit fallbacks."""
    names, begins, ends, width = _rows(sheets, pages)
    n = len(sheets)
    terms = _aggregate(sheets, width)
    mass = _page_probabilities(terms, begins)
    if len(names) == 1:
        return (Removal(int(names[0]), float(mass[0]), None, False),)

    # Do not subtract a large deleted page from a rounded total.
    neutral = np.full((1, terms.shape[1]), -np.inf)
    before = np.r_[neutral, np.logaddexp.accumulate(terms, axis=0)]
    after = np.r_[np.logaddexp.accumulate(terms[::-1], axis=0)[::-1], neutral]
    by_type = np.logaddexp(before[begins], after[ends])
    z = np.logaddexp.reduce(by_type, axis=1)
    sizes = np.r_[0, width.cumsum()]
    partitions = z - np.log(sizes[-1] - (sizes[ends] - sizes[begins]))
    bank = np.minimum(1.0, np.exp(by_type[:, 1:] - z[:, None]).sum(axis=1))

    # A distinct span may not be pooled with the same spelling on another page.
    scores = np.array([s.peak for s in sheets]) + np.log(width)
    order = np.arange(n)
    left, li, ls = _best(scores, order)
    r, ri, rs = _best(scores[::-1], order[::-1])
    j = n - ends
    candidates = np.column_stack(
        [left[begins], r[j], by_type[:, 1:], ls[begins], rs[j]]
    )
    winner = candidates.argmax(axis=1)
    tops = np.partition(candidates, -2, axis=1)[:, -2:]
    close = tops.max(axis=1) - tops.min(axis=1) <= TOLERANCE
    chance = np.exp(np.minimum(0, tops.max(axis=1) - z))
    unsafe = (
        (not np.all(np.isfinite(terms)))
        or float(np.max(np.abs(terms))) > 1.0e5
        or float(np.max(np.abs(scores))) > 1.0e5
    )
    answers = []
    for k, number in enumerate(names):
        p = int(number)
        loc = int(winner[k])
        fallback = bool(
            unsafe
            or close[k]
            or loc >= 2 + law.WORDS
            or not math.isfinite(chance[k] + bank[k] + partitions[k])
        )
        if fallback:
            a = _original(sheets, [i for i, t in enumerate(pages) if t != p], width)
        else:
            if loc < 2:
                idx = int(li[begins[k]] if loc == 0 else ri[j[k]])
                if idx < 0 or pages[idx] == p:
                    raise ArithmeticError("Invalid surviving field")
                s = sheets[idx]
                identity = (idx, s.start, s.end, None)
            else:
                identity = (None, None, None, loc - 2)
            a = Answer(
                *identity, float(chance[k]), float(bank[k]), float(partitions[k])
            )
        answers.append(Removal(p, float(mass[k]), a, fallback))
    return tuple(answers)
