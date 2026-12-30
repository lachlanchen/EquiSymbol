"""Recover a line on fixed visual sites, without converting its marks to text.

Each glyph has two address coordinates. A bounded neighboring vote lets us
discard individual axis choices before considering pairs, without changing
the optimal integer objective. The original observation stays available.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

UNIT = 4096
MAXIMUM = 3 * UNIT
WORK = 65536


@dataclass(frozen=True, slots=True)
class Slot:
    observed: int
    labels: np.ndarray
    cost: np.ndarray

    @classmethod
    def from_axes(cls, observed, rows, columns, hole, degree):
        """Use a rectangle containing every site whose cost can be recovered."""
        if degree not in (0, 1, 2):
            raise ValueError("Only edges to adjacent sites")
        cols = len(columns)
        if not (0 <= observed < len(rows) * cols) or observed == hole:
            raise ValueError("The input must have a grid address")
        threshold = degree * MAXIMUM

        def axis(values, tag):
            if values.ndim != 1 or not np.isfinite(values).all():
                raise ValueError("Invalid visual costs")
            v = np.maximum(values[tag] - values, 0.0)
            # Larger values are already excluded by one coordinate.
            weights = np.rint(np.minimum(v, 7.0) * UNIT).astype(np.int32)
            active = np.flatnonzero(weights <= threshold).astype(np.int32)
            return active, weights[active]

        i, x = axis(rows, observed // cols)
        j, y = axis(columns, observed % cols)
        ids = (i[:, None] * cols + j).ravel()
        loss = (x[:, None] + y).ravel()
        mask = (loss <= threshold) & (ids != hole)
        return cls(int(observed), ids[mask], loss[mask])


class Links:
    """One sorted sparse edge table. Missing edges earn zero."""

    def __init__(self, size, keys, values):
        if not (
            isinstance(size, int)
            and 0 < size <= 32768
            and keys.dtype == np.int32
            and values.dtype == np.uint16
            and keys.shape == values.shape
            and keys.ndim == 1
            and np.all(keys >= 0)
            and np.all(keys < size * size)
            and np.all(keys[1:] > keys[:-1])
            and np.all(values <= MAXIMUM)
        ):
            raise ValueError("Invalid adjacency table")
        self.size = size
        self.keys = np.append(keys, np.int32(size * size))
        self.values = np.append(values, np.uint16(0))
        self.offset = np.searchsorted(
            self.keys, np.arange(size + 1, dtype=np.int32) * size
        )
        for a in (self.keys, self.values, self.offset):
            a.flags.writeable = False

    @classmethod
    def learn(cls, x, first, size, unknown):
        """x retains the original strip boundaries. Count only consecutive grid labels."""
        x = np.asarray(x)
        if (
            x.ndim != 2
            or x.shape[1] < 2
            or not np.issubdtype(x.dtype, np.integer)
            or not 0 < size <= 32768
            or first < 0
            or x.size == 0
            or x.min() < 0
            or x.max() >= first + size
            or not first <= unknown < first + size
        ):
            raise ValueError("Unexpected training addresses")
        y = x.astype(np.int32) - first
        ok = (y >= 0) & (x != unknown)
        present = ok[:, 1:] & ok[:, :-1]
        left = y[:, :-1][present]
        right = y[:, 1:][present]
        n = len(left)
        if not n:
            raise ValueError("No visual adjacencies")
        a = np.bincount(left, minlength=size)
        b = np.bincount(right, minlength=size)
        keys, count = np.unique(left * size + right, return_counts=True)
        weighted = count.astype(np.float64)
        support = a[keys // size] * b[keys % size]
        score = np.log1p(weighted / (weighted + 4.0) * n * weighted / support)
        values = np.rint(UNIT * np.minimum(3.0, score)).astype(np.uint16)
        return cls(size, keys.astype(np.int32), values)

    @classmethod
    def load(cls, path, pin, size):
        data = Path(path).read_bytes()
        if sha256(data).hexdigest() != pin:
            raise ValueError("Changed visual adjacency table")
        with np.load(BytesIO(data), allow_pickle=False) as d:
            if (
                set(d.files) != {"keys", "values", "alphabet"}
                or d["alphabet"].item() != size
            ):
                raise ValueError("Unexpected address inventory")
            return cls(size, d["keys"], d["values"])

    def save(self, path):
        with Path(path).open("xb") as f:
            np.savez_compressed(
                f,
                keys=self.keys[:-1],
                values=self.values[:-1],
                alphabet=np.int32(self.size),
            )

    def lookup(self, left, right, reverse=False):
        a, b = (right, left) if reverse else (left, right)
        code = a * self.size + b
        index = np.searchsorted(self.keys, code)
        return np.where(self.keys[index] == code, self.values[index], np.uint16(0))


@dataclass(frozen=True, slots=True)
class PathScore:
    labels: tuple[int, ...]
    units: int
    changes: int
    improvement: int


def transition(score, a, b, edges, scale, reverse, stats=None):
    """Max with the best predecessor, then positive bonuses for present links.

    For a wide uncertainty set enumerate the training rows incident to the
    accepted addresses, in bounded chunks. A second reduction retains the
    smallest winning predecessor without a multiplied tie-key or float cast.
    """
    base = int(np.argmax(score))
    viable = np.flatnonzero(score + scale * MAXIMUM >= score[base]).astype(np.int32)
    aa = a[viable]
    if len(aa) * len(b) <= 8192:
        vals = (
            score[viable]
            + edges.lookup(aa, b[:, None], reverse).astype(np.int64) * scale
        )
        choice = vals.argmax(1)
        if stats is not None:
            stats["evaluated"] += vals.size
        return vals[np.arange(len(choice)), choice], viable[choice]

    rows, columns = (b, aa) if reverse else (aa, b)
    index = np.full(edges.size, -1, np.int32)
    index[columns] = np.arange(len(columns), dtype=np.int32)
    starts = edges.offset[rows]
    lengths = edges.offset[rows + 1] - starts
    ends = lengths.cumsum()
    count = int(ends[-1])
    best = np.full(len(b), score[base], dtype=np.int64)
    prev = np.full(len(b), base, dtype=np.int32)
    if stats is not None:
        stats["sparse"] += 1
        stats["inspected"] += count
    for j0 in range(0, count, WORK):
        ordinal = np.arange(j0, min(count, j0 + WORK))
        row = np.searchsorted(ends, ordinal, side="right")
        ij = starts[row] + ordinal + lengths[row] - ends[row]
        col = index[edges.keys[ij] % edges.size]
        hit = col >= 0
        i, j = (viable[col[hit]], row[hit]) if reverse else (viable[row[hit]], col[hit])
        vals = score[i] + edges.values[ij[hit]].astype(np.int64) * scale
        improve = vals > best[j]
        prev[j[improve]] = len(a)
        np.maximum.at(best, j, vals)
        win = vals == best[j]
        np.minimum.at(prev, j[win], i[win])
        if stats is not None:
            stats["evaluated"] += len(i)
    return best, prev


def solve(slots, edges, reverse=False, stats=None):
    """Exact MAP. Resolve ties by fewer edits, then the last smaller address."""
    if not slots:
        return PathScore((), 0, 0, 0)
    if len(slots) > 1_000_000:
        raise ValueError("Line too large")
    scale = len(slots) + 1
    ptr = []
    start = slots[0]
    score = -start.cost.astype(np.int64) * scale - (start.labels != start.observed)
    for a, b in zip(slots, slots[1:]):
        best, prev = transition(score, a.labels, b.labels, edges, scale, reverse, stats)
        ptr.append(prev)
        score = best - b.cost.astype(np.int64) * scale - (b.labels != b.observed)
        if stats is not None:
            stats["edges_considered"] += len(a.labels) * len(b.labels)
    loc = int(np.argmax(score))
    total = int(score[loc])
    positions = [loc]
    for back in reversed(ptr):
        positions.append(int(back[positions[-1]]))
    selected = positions[::-1]
    result = tuple(int(s.labels[j]) for s, j in zip(slots, selected, strict=True))
    changes = sum(k != s.observed for s, k in zip(slots, result, strict=True))
    terms = (total + changes) // scale
    keep = np.fromiter((s.observed for s in slots), dtype=np.int32)
    base = int(edges.lookup(keep[:-1], keep[1:], reverse).sum())
    if terms * scale - changes != total or terms < base or (terms == base and changes):
        raise ArithmeticError("Inconsistent path or tie")
    return PathScore(result, terms, changes, terms - base)


def blocks(labels, first, hole):
    """The address at the unknown site and every outside choice are immutable."""
    mask = (labels >= first) & (labels != hole)
    bounds = np.flatnonzero(
        np.diff(mask.astype(np.int8), prepend=np.int8(0), append=np.int8(0))
    )
    for lft, rgt in bounds.reshape(-1, 2):
        yield int(lft), int(rgt)


def slots(labels, a, b, start, end, first, hole):
    return tuple(
        Slot.from_axes(
            int(labels[i]) - first,
            a[i],
            b[i],
            hole - first,
            int(i > start) + int(i + 1 < end),
        )
        for i in range(start, end)
    )


def read_line(labels, rows, cols, first, hole, edges, modes=("forward",), stats=None):
    if (
        rows.shape[0] != len(labels)
        or cols.shape[0] != len(labels)
        or rows.shape[1] * cols.shape[1] != edges.size
    ):
        raise ValueError("Mismatched conditional observations")
    if not set(modes) <= {"local", "forward", "backward"}:
        raise ValueError("Unknown direction")
    counts = stats if stats is not None else Counter()
    counts["lines"] += 1
    counts["positions"] += len(labels)
    out = {name: labels.copy() for name in modes}
    for left, right in blocks(labels, first, hole):
        graph = slots(labels, rows, cols, left, right, first, hole)
        counts["blocks"] += 1
        counts["grid"] += len(graph)
        counts["retained"] += sum(len(s.labels) for s in graph)
        counts["peak"] = max(counts["peak"], max(len(s.labels) for s in graph))
        for name in modes:
            if name == "local":
                continue
            p = solve(graph, edges, reverse=name == "backward", stats=counts)
            counts[name + "_changes"] += p.changes
            counts[name + "_units"] += p.improvement
            out[name][left:right] = np.asarray(p.labels, dtype=np.int32) + first
    return out
