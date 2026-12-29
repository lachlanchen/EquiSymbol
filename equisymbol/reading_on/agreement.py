"""Pool equal pictured strings under the passage and interval law.

Binary64 exponentiation defines the nonnegative weights. All comparisons of
sums that can decide the answer are exact on those weights. Prefix filters
use only 52-bit outward rounding. They may retain harmless extra candidates.
"""

from dataclasses import dataclass
import math

import numpy as np
from .navigation import LIMIT

SCALE = 1 << 52
DEN = 1 << 1074


def numerator(x):
    """Express an individual finite nonnegative binary64 mass in units 2^-1074."""
    n, d = float(x).as_integer_ratio()
    return n << (1075 - d.bit_length())


def joint(scores):
    """A row per actual starting mark, a column per width. Invalid entries are zero."""
    scores.check()
    sizes = scores.sizes
    num = int(sizes.sum(dtype=np.int64))
    if num > 1_500_000 or sizes.max() > 224:
        raise ValueError("Split this collection before combining it")
    x = scores.value.astype(np.float64)
    window = x - x.max()
    window -= math.log(float(np.exp(window).sum()))
    bias = scores.preference.astype(np.float64)
    all_rows = np.empty((num, LIMIT), np.float64)
    at = 0
    for i in range(0, len(x), 32):
        widths = sizes[i : i + 32]
        n = int(widths.max())
        begin = np.arange(n)[:, None]
        last = begin + np.arange(LIMIT)
        ends = np.minimum(last, n - 1)
        left = scores.left[i : i + len(widths), :n].astype(np.float64)
        right = scores.right[i : i + len(widths), :n].astype(np.float64)
        mat = left[:, :, None] + right[:, ends] + bias
        mat[last >= widths[:, None, None]] = -np.inf
        flat = mat.reshape(len(widths), -1)
        flat -= flat.max(1)[:, None]
        log_peak = window[i : i + len(widths)] - np.log(np.exp(flat).sum(1))
        mat += log_peak[:, None, None]
        valid = np.arange(n) < widths[:, None]
        here = int(widths.sum())
        np.exp(mat[valid], out=all_rows[at : at + here])
        at += here
    if at != num or not abs(float(all_rows.sum()) - 1.0) < 1e-10:
        raise ArithmeticError("The joint route law did not normalize")
    return all_rows


@dataclass(frozen=True)
class Mode:
    units: int
    address: tuple[int, int]
    first: tuple[int, int]
    count: int
    ties: int


def instances(active, groups, retained):
    """Keep occurrence order stable. Avoid quadratic scans for a flat posterior."""
    keys = np.flatnonzero(retained)
    if len(keys) < 5:
        for group in keys:
            yield active[groups == group]
        return
    rows = np.flatnonzero(retained[groups])
    take = rows[np.argsort(groups[rows], kind="stable")]
    parts = groups[take]
    sep = np.flatnonzero(parts[1:] != parts[:-1]) + 1
    for ids in np.split(active[take], sep):
        yield ids


def bounded(labels, remaining, mass):
    """An exact prefix traversal. Indices in the returned mode count starts globally.

    A continuation of the current string has at most one occurrence at each
    live start. Bound its weight by the sum of the largest remaining entries,
    one per row. Round every upper summand *up* to a strictly larger integer,
    and each lower summand down. Equality suffices for discarding in this
    particular comparison because of the strict outward round.
    """
    n, limit = mass.shape
    if not (
        0 < n <= 1500000
        and 1 <= limit <= LIMIT
        and labels.shape == remaining.shape == (n,)
        and labels.dtype.kind in "iu"
        and labels.min() >= 0
        and labels.max() < 2**31
        and remaining.dtype.kind in "iu"
        and remaining.min() > 0
        and remaining.max() <= n
        and mass.dtype == np.float64
        and (mass >= 0).all()
        and 0 < float(mass.sum()) < 1.1
    ):
        raise ValueError("Expected a bounded, nonempty route law")
    # Sums stay below 2^53. Each floor and each addition in bincount is exact.
    # Even if all legal scores round below 2^-52 this explores all contenders.
    lower = np.floor(mass * SCALE)
    upper = np.maximum.accumulate(lower[:, ::-1], axis=1)[:, ::-1] + 1
    incumbent = int(lower.max())
    nodes = 0
    examined = 0
    active = np.arange(n)
    group = np.zeros(n, dtype=np.int64)
    radix = int(labels.max()) + 1
    best = 0
    selected = None
    largest = 0
    visited = 0
    for delta in range(limit):
        enough = remaining[active] > delta
        active = active[enough]
        if not len(active):
            break
        here = active + delta
        if here[-1] >= n:
            raise ValueError("Lengths point past the last position")
        key = group[enough] * radix + labels[here].astype(np.int64)
        _, group = np.unique(key, return_inverse=True)
        group = group.reshape(-1)
        visited += len(group)
        possible = np.bincount(group, weights=upper[active, delta])
        keep = possible > incumbent
        largest = max(largest, int(possible[~keep].max(initial=0)))
        if not keep.any():
            break
        use = keep[group]
        active = active[use]
        group = group[use]
        nodes += int(keep.sum())
        fixed = np.bincount(group, weights=lower[active, delta], minlength=len(keep))
        total = np.bincount(group, minlength=len(keep))
        incumbent = max(incumbent, int(fixed.max()))
        # A group's floored sum plus number of occurrences strictly exceeds
        # its true mass in 52-bit units. Resolve only overlapping intervals.
        ceiling = fixed + total
        largest = max(largest, int(ceiling[ceiling <= incumbent].max(initial=0)))
        for ids in instances(active, group, ceiling > incumbent):
            values = mass[ids, delta]
            u = sum(numerator(v) for v in values)
            examined += 1
            if u < best:
                continue
            first = int(ids[0]), delta + 1
            if u > best:
                ties = 1
            elif u > 0:
                ties = selected.ties + 1
                if first >= selected.first:
                    selected = Mode(
                        best, selected.address, selected.first, selected.count, ties
                    )
                    continue
            else:
                continue
            best = u
            incumbent = max(incumbent, u >> (1074 - 52))
            witness = int(ids[values.argmax()]), delta + 1
            selected = Mode(u, witness, first, len(ids), ties)
    if selected is None or largest > (selected.units >> (1074 - 52)):
        raise ArithmeticError("The retained answer has no certificate")
    return selected, dict(
        active_prefixes=nodes,
        exact_sums=examined,
        visited_starts=visited,
        upper52=largest,
        lower52=selected.units >> (1074 - 52),
    )


def decide(words, mass):
    """Input labels are arbitrary per-question handles, compared for equality only."""
    sizes = np.array(list(map(len, words)), dtype=np.int64)
    if not len(words) or sizes.min() <= 0 or int(sizes.sum()) != len(mass):
        raise ValueError("One label per start is required")
    ends = np.cumsum(sizes)
    labels = np.fromiter(
        (ord(ch) for line in words for ch in line), np.int64, count=len(mass)
    )
    remaining = np.repeat(ends, sizes) - np.arange(len(mass))
    mode, proof = bounded(labels, remaining, mass)

    def resolve(address):
        index, width = address
        k = int(np.searchsorted(ends, index, side="right"))
        start = index - int(ends[k] - sizes[k])
        return k, start, start + width

    k, start, end = resolve(mode.address)
    j, u, v = resolve(mode.first)
    if not (
        end <= len(words[k])
        and v <= len(words[j])
        and words[k][start:end] == words[j][u:v]
    ):
        raise ArithmeticError("Witness points outside the winning group")
    top = divmod(int(mass.argmax()), mass.shape[1])
    mark = resolve((top[0], top[1] + 1))
    return dict(
        window=k,
        start=start,
        end=end,
        first=[j, u, v],
        occurrences=mode.count,
        prob=mode.units / DEN,
        numerator=str(mode.units),
        ties=mode.ties,
        witness_prob=float(mass[mode.address[0], mode.address[1] - 1]),
        route=list(mark),
        route_prob=float(mass[top]),
        proof=proof,
    )


def select(words, scores):
    if not np.array_equal(scores.sizes, np.asarray(list(map(len, words)))):
        raise ValueError("Wrong visual address lengths")
    return decide(words, joint(scores))
