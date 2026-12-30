"""Locate a question in a collection of anonymous pages and pool physical replies.

No vocabulary labels, spelling search or document metadata. A matching run may
cross a word boundary but not a page boundary. A source address can win only
through the visual reader's interval distribution.
"""

from dataclasses import dataclass
import math

import numpy as np

QUESTION = 256
PAGES = 3072
MARKS = 1_048_576
WORDS = 8


@dataclass(frozen=True, slots=True)
class Focus:
    length: np.ndarray
    starts: np.ndarray
    weights: np.ndarray

    def ranked(self):
        return np.argsort(-self.weights, kind="stable").tolist()


def weights(counts, lengths, starts):
    """Integrate observations, with one background draw. Include short pages."""
    n = np.asarray(counts, dtype=np.float64)
    u = np.asarray(lengths)
    occurrences = np.asarray(starts)
    if (
        n.ndim != 1
        or not 1 <= n.size <= PAGES
        or not np.isfinite(n).all()
        or (n <= 0).any()
        or n.sum() > MARKS
        or (n != n.astype("i8")).any()
        or u.ndim != 1
        or u.size > QUESTION
        or (u < 0).any()
        or (u > np.arange(len(u), 0, -1)).any()
        or not np.issubdtype(u.dtype, np.integer)
        or occurrences.shape != (len(u), len(n))
        or not np.issubdtype(occurrences.dtype, np.integer)
        or (occurrences < 0).any()
        or (occurrences > n).any()
    ):
        raise ValueError("Inconsistent sight profile")
    background = n / n.sum()
    sums = occurrences.sum(axis=1, dtype=np.float64)
    if not np.array_equal(sums > 0, u > 0):
        raise ValueError("Missing support for a run")
    influence = u.astype(np.float64) ** 2
    score = background + (influence / np.maximum(1, sums)) @ occurrences
    return score / (1 + influence.sum())


def matching(query, pages, counts):
    """All longest-prefix multiplicities with sparse, backwards propagation.

    Only positions carrying the next query image need to be written. A timestamp
    distinguishes a residual entry from the preceding step. One extra position
    after each page prevents continuations across sheets.
    """
    if (
        not 1 <= len(pages) == len(counts) <= PAGES
        or len(query) > QUESTION
        or min(counts) < 1
        or sum(counts) > MARKS
    ):
        raise ValueError("Use a shorter document or a shorter question")
    buckets = {v: [] for v in query}
    n = sum(counts) + len(counts)
    section = np.empty(n, dtype=np.int32)
    start = 0
    for i, letters in enumerate(pages):
        if len(letters) > counts[i]:
            raise ValueError("More terms than source marks")
        for k in letters:
            if k in buckets:
                buckets[k].append(start)
            start += 1
        section[start - len(letters) : start] = i
        start += 1
    where = {k: np.asarray(ids, dtype=np.int32) for k, ids in buckets.items() if ids}
    length = np.zeros(len(query), dtype=np.int32)
    starts = np.zeros((len(query), len(pages)), dtype=np.int32)
    run = np.zeros(n, dtype=np.int16)
    stamp = np.full(n, -1, dtype=np.int16)
    for j in reversed(range(len(query))):
        ix = where.get(query[j])
        if ix is None:
            continue
        d = ix + 1
        # Read the entire successor layer before writing any repeated symbol.
        here = 1 + np.where(stamp[d] == j + 1, run[d], 0)
        stamp[ix] = j
        run[ix] = here
        length[j] = best = here.max()
        starts[j] = np.bincount(section[ix[here == best]], minlength=len(pages))
    return Focus(length, starts, weights(counts, length, starts))


def physical(stream):
    from .visual_terms import key, alphabet

    upper, _, punct, space = alphabet()
    return tuple(
        upper.get(k, k) for k in map(key, stream.cells) if k != space and k not in punct
    )


@dataclass(frozen=True, slots=True)
class Sheet:
    size: int
    windows: int
    start: int
    end: int
    peak: float
    total: float
    words: tuple[float, ...]

    def check(self):
        if (
            not 0 <= self.start < self.end <= self.size <= 4096
            or not 1 <= self.windows <= self.size
            or self.peak > self.total + 1e-5
            or len(self.words) != WORDS
            or not all(math.isfinite(x) for x in (self.peak, self.total, *self.words))
        ):
            raise ValueError("Invalid page masses")
        return self


@dataclass(frozen=True, slots=True)
class Action:
    page: int | None
    start: int | None
    end: int | None
    word: int | None
    probability: float
    bank_mass: float
    log_partition: float
    order: tuple[int, ...]


def summarize(plan, rows):
    """Keep exactly the statistics required at a page boundary.

    A row stores one normalized interval log-sum and one best endpoint per
    owned position. The local denominator is already in the reader's summary.
    """
    if len(plan) != len(rows) or not plan:
        raise ValueError("Missing visual window")
    n = plan[-1].stop
    if not 1 <= n <= 4096:
        raise ValueError("Unreadable page")
    first = 0
    masses = []
    best = -math.inf
    words = []
    for window, (head, starts) in zip(plan, rows, strict=True):
        m = window.stop - first
        if (
            m <= 0
            or window.first != first
            or starts.shape != (m, 4)
            or head.shape[0] < 1 + WORDS
        ):
            raise ValueError("Inconsistent page boundaries")
        h = np.asarray(head, dtype=np.float64)
        x = np.asarray(starts, dtype=np.float64)
        if not np.isfinite(x).all() or not np.isfinite(h).all():
            raise ArithmeticError("Nonfinite probabilities")
        prior = np.log(m / n)
        factor = h[0] + prior
        words.append(h[1 : 1 + WORDS] + prior)
        masses.append(x[:, 1] + factor)
        j = int(x[:, 2].argmax())
        peak = float(factor + x[j, 2])
        if peak > best:
            width = int(x[j, 3]) + 1
            if width - 1 != x[j, 3]:
                raise ArithmeticError("Nonintegral endpoint")
            a = first + j
            b = a + width
            window.address(a, b)
            best = peak
        first = window.stop
    total = float(np.logaddexp.reduce(np.concatenate(masses)))
    bank = tuple(np.logaddexp.reduce(np.stack(words), axis=0).tolist())
    return Sheet(n, len(plan), a, b, best, total, bank).check()


def choose(sheets, prior, selected=None):
    """Propagate the entire word bank. Never pool normalized local probabilities."""
    q = np.asarray(prior, dtype=np.float64)
    if (
        q.ndim != 1
        or not 1 <= len(sheets) == len(q) <= PAGES
        or (q <= 0).any()
        or not np.isfinite(q).all()
    ):
        raise ValueError("One positive weight per sheet required")
    indices = tuple(range(len(q))) if selected is None else tuple(sorted(selected))
    if (
        not indices
        or indices[0] < 0
        or indices[-1] >= len(q)
        or len(indices) != len(set(indices))
        or not all(isinstance(i, int) and not isinstance(i, bool) for i in indices)
    ):
        raise ValueError("Choose distinct valid sheets")
    q = q[list(indices)]
    z = float(q.sum())
    if not math.isfinite(z):
        raise ValueError("Invalid total weight")
    bias = np.log(q / z)
    usable = [sheets[i].check() for i in indices]
    bank = np.logaddexp.reduce(
        bias[:, None] + np.asarray([s.words for s in usable]), axis=0
    )
    spans = bias + np.asarray([s.total for s in usable])
    peaks = bias + np.asarray([s.peak for s in usable])
    total = float(np.logaddexp.reduce(np.concatenate([spans, bank])))
    entries = np.concatenate([peaks, bank])
    best = int(entries.argmax())
    probability = math.exp(min(0.0, float(entries[best]) - total))
    word_mass = min(1.0, float(np.exp(bank - total).sum()))
    if best < len(indices):
        addr = (indices[best], usable[best].start, usable[best].end, None)
    else:
        addr = (None, None, None, best - len(indices))
    return Action(*addr, probability, word_mass, total, indices)
