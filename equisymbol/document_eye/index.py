"""Index glyph streams directly. A search step reads no unproposed direction.

The only identities are the eye's visual directions. A posting contains a page
position (23 bits), a leading-direction flag and one probability numerator.
There are no decoded words or character strings in the index.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


K = 5
WIDTH = 7900
MAX_MARKS = 8192
MAX_PAGES = 2048
MAX_CURSOR = 1 << 23
CHANNELS = ("single", "pair", "uncertain", "short", "long")
METHODS = ("unigram", "bigram", "hard", "unordered", "full")
DIM = 21
ORDER = {
    "hard": tuple(range(8)) + (DIM - 1,),
    "unordered": tuple(range(4)) + tuple(range(8, 12)) + (DIM - 1,),
    "full": tuple(range(DIM)),
}


def symbols(marks):
    """Round to exact byte totals and retain the original top-one choice."""
    x = np.asarray(marks)
    if (
        x.ndim != 2
        or x.shape[1] < 2 * K
        or len(x) > MAX_MARKS
        or x.dtype.kind not in "fiu"
    ):
        raise ValueError("Expected an observed page")
    heads = x[:, :K]
    if not (
        np.isfinite(heads).all()
        and np.all((heads >= -1) & (heads < WIDTH))
        and np.all(np.floor(heads) == heads)
    ):
        raise ValueError("Unknown visual direction")
    p = x[:, K : 2 * K].astype(np.float64)
    den = p.sum(1)
    if not (
        np.isfinite(p).all() and np.all(p >= 0.0) and np.all(np.abs(den - 1.0) < 1.0e-4)
    ):
        raise ValueError("Invalid direction mass")
    q = p * (255.0 / den[:, None])
    w = np.floor(q).astype(np.int32)
    slots = 255 - w.sum(1)
    order = np.argsort(w - q, axis=1, kind="stable")
    rows, priority = np.nonzero(np.arange(K) < slots[:, None])
    w[rows, order[rows, priority]] += 1
    if np.any(w.sum(1) != 255):
        raise ArithmeticError("Bad posterior rounding")
    return heads.astype(np.int32), w


def ink_events(marks, start):
    """One event per nonzero alternative. Never count the blank as a word."""
    labels, w = symbols(marks)
    first = np.arange(K) == 0
    loc, j = np.nonzero((labels >= 0) & ((w > 0) | first))
    addr = (start + loc).astype(np.uint32)
    code = (addr << 9) | ((j == 0).astype(np.uint32) << 8) | w[loc, j].astype(np.uint32)
    return labels[loc, j], code


def gather(keys, previous, scores):
    """Look up sparse predecessor values. Missing positions have zero support."""
    if not len(previous):
        return np.zeros((len(keys), scores.shape[1]), np.float64)
    idx = np.minimum(np.searchsorted(previous, keys), len(previous) - 1)
    return scores[idx] * (previous[idx] == keys)[:, None]


def channels(addr, hit, previous, values):
    """Accumulate uncertain matches one or two steps apart, in reading order."""
    one = gather(addr - 1, previous, values)
    two = gather(addr - 2, previous, values)
    hard, soft = hit.T
    return np.column_stack(
        (
            hard,
            hard * one[:, 0],
            soft,
            soft * (4 * one[:, 1] + two[:, 1]) / 5,
            soft * (4 * one[:, 2] + two[:, 2]) / 5,
        )
    )


def pool(match, pages, denominator):
    """Compute the four additive features for every channel and page."""
    n = len(denominator)
    out = np.zeros((n, len(CHANNELS), 4), np.float64)
    if not len(pages):
        return out
    # All matches are in address order, so every page appears in a single run.
    offsets = np.r_[0, np.flatnonzero(pages[1:] != pages[:-1]) + 1]
    ids = pages[offsets]
    f = np.add.reduceat(match, offsets, axis=0)
    u = np.maximum.reduceat(match, offsets, axis=0)
    idf = np.log((1.0 + n) / (0.5 + np.minimum(f, 1.0).sum(0)))
    bm = idf * 2.2 * f / (f + denominator[ids, None])
    out[ids] = np.stack((bm, bm, idf * u, u), axis=-1)
    return out


@dataclass(frozen=True)
class Index:
    """Immutable page data. The order of the supplied pages breaks ties."""

    end: np.ndarray
    offsets: np.ndarray
    codes: np.ndarray

    def __post_init__(self):
        if not 0 < len(self.end) <= MAX_PAGES or self.end.shape != (len(self.end),):
            raise ValueError("Invalid page count")
        if self.offsets.shape != (WIDTH + 1,) or self.codes.ndim != 1:
            raise ValueError("Unexpected visual index shape")
        for src in (self.end, self.offsets, self.codes):
            if src.dtype != np.dtype("<u4"):
                raise ValueError("Unexpected address encoding")
            src.setflags(write=False)
        if (
            self.offsets[0]
            or self.offsets[-1] != len(self.codes)
            or np.any(self.offsets[1:] < self.offsets[:-1])
        ):
            raise ValueError("Invalid posting boundaries")
        if (
            np.any(self.sizes < 0)
            or np.any(self.sizes > MAX_MARKS)
            or self.end[-1] > MAX_CURSOR
        ):
            raise ValueError("Invalid page length")
        if len(self.codes) and int(self.codes.max()) >> 9 >= int(self.end[-1]):
            raise ValueError("Invalid posting position")

    @classmethod
    def build(cls, observations):
        ends = []
        cursor = 0
        ids = []
        events = []
        for marks in observations:
            if len(ends) >= MAX_PAGES:
                raise ValueError(f"Use at most {MAX_PAGES} pages")
            # There can be no match across these two empty sites.
            if cursor + 2 + len(marks) > MAX_CURSOR:
                raise ValueError("Document exceeds the 23-bit glyph address space")
            cursor += 2
            d, v = ink_events(marks, cursor)
            ids.append(d)
            events.append(v)
            cursor += len(marks)
            ends.append(cursor)
        if not ends:
            raise ValueError("Supply at least one page")
        labels = np.concatenate(ids)
        offsets = np.r_[0, np.cumsum(np.bincount(labels, minlength=WIDTH))]
        codes = np.concatenate(events)[np.argsort(labels, kind="stable")]
        return cls(
            np.array(ends, "<u4"),
            offsets.astype("<u4"),
            codes.astype("<u4", copy=False),
        )

    @property
    def sizes(self):
        return np.diff(self.end.astype(np.int64), prepend=0) - 2

    @property
    def nbytes(self):
        return self.end.nbytes + self.offsets.nbytes + self.codes.nbytes

    def hits(self, ids, weights):
        """Sum all mutually matching alternatives before evaluating a run."""
        all_codes = []
        all_hits = []
        for j, (k, w) in enumerate(zip(ids, weights, strict=True)):
            if k < 0 or (j > 0 and not w):
                continue
            postings = self.codes[self.offsets[k] : self.offsets[k + 1]]
            if not len(postings):
                continue
            all_codes.append((postings >> 9).astype(np.int32))
            product = (postings & 255).astype(np.float64) * (float(w) / 65025.0)
            leading = ((postings & 256) != 0) & (j == 0)
            all_hits.append(np.column_stack((leading, product)))
        if not all_codes:
            return np.zeros(0, np.int32), np.zeros((0, 2)), 0
        if len(all_codes) == 1:
            loc, hit = all_codes[0], all_hits[0]
        else:
            keys = np.concatenate(all_codes)
            order = np.argsort(keys, kind="stable")
            loc = keys[order]
            hit = np.concatenate(all_hits)[order]
        work = len(loc)
        if np.any(loc[1:] == loc[:-1]):
            starts = np.r_[0, np.flatnonzero(loc[1:] != loc[:-1]) + 1]
            hit = np.add.reduceat(hit, starts, axis=0)
            loc = loc[starts]
        return loc, hit, work

    def features(self, query):
        if not 1 <= len(query) <= 96:
            raise ValueError("Use one to 96 observed question marks")
        labels, mass = symbols(query)
        n = len(self.end)
        sizes = self.sizes.astype(np.float64)
        avg = float(sizes.mean()) or 1.0
        den = 1.2 * (0.25 + 0.75 * sizes / avg)
        address = np.empty(0, np.int32)
        state = np.empty((0, 3), float)
        table = np.zeros((n, len(CHANNELS), 4), float)
        postings = matches = 0
        for row, weight in zip(labels, mass, strict=True):
            loc, hit, cost = self.hits(row, weight)
            postings += cost
            matches += len(loc)
            values = channels(loc, hit, address, state)
            address, state = loc, values[:, [0, 2, 3]]
            page = np.searchsorted(self.end, address, side="right")
            table += pool(values, page, den)
        table[:, :, [1, 3]] /= len(query)
        return np.column_stack((table.reshape(n, -1), np.log1p(sizes))), dict(
            visits=postings,
            matches=matches,
            positions=int(sizes.sum()),
            terms=len(query),
        )


@dataclass(frozen=True)
class Ranker:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    def __post_init__(self):
        for x in (self.mean, self.scale, self.weights):
            if x.shape != (DIM,) or not np.isfinite(x).all():
                raise ValueError("Expected 21 finite values")
            x.setflags(write=False)
        if np.any(self.scale <= 0):
            raise ValueError("Nonpositive page scale")

    @classmethod
    def from_record(cls, data):
        return cls(
            *(np.asarray(data[k], np.float64) for k in ("mean", "scale", "weights"))
        )

    def record(self):
        return dict(
            mean=self.mean.tolist(),
            scale=self.scale.tolist(),
            weights=self.weights.tolist(),
        )

    def scores(self, features):
        return ((features - self.mean) / self.scale) @ self.weights


def alternatives(features, models):
    return dict(
        unigram=features[:, 0],
        bigram=features[:, 0] + features[:, 4],
        **{k: models[k].scores(features) for k in ORDER},
    )


def rank(scores):
    x = np.asarray(scores)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected at least one valid page")
    return np.argsort(-x, kind="stable")
