"""Label-free assignment of distinct visual measurements to a fixed palette.

Use only for a single style of repeated, isolated marks. Positions, repetitions,
and any names attached to the inputs play no part in the optimization.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .palette import Palette, features, simplex, require, MEASURED, WIDTH, INK, MAXIMUM

Q = 1 << 20
LIMIT = 1 << 40
INF = 1 << 58


@dataclass(frozen=True)
class Matching:
    """Dual prices prove optimality for a rectangular integer reward matrix."""

    choice: tuple[int, ...]
    total: int
    rows: tuple[int, ...]
    prices: tuple[int, ...]
    gap: int | None

    def check(self, scores):
        """Check feasibility, the upper bound and the gap to the best different map."""
        a = _matrix(scores)
        n, m = a.shape
        require(
            len(set(self.choice)) == len(self.choice) == len(self.rows) == n
            and all(isinstance(j, int) and not isinstance(j, bool) and 0 <= j < m for j in self.choice)
            and len(self.prices) == m
            and all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v < INF for v in self.prices)
            and all(
                isinstance(v, int) and not isinstance(v, bool) and -INF < v < INF for v in self.rows
            ),
            "Invalid assignment or dual",
        )
        delta = (
            np.array(self.rows, dtype=np.int64)[:, None]
            + np.array(self.prices, dtype=np.int64)[None]
            - a
        )
        value = sum(int(a[i, j]) for i, j in enumerate(self.choice))
        require(
            np.all(delta >= 0) and self.total == value == sum(self.rows) + sum(self.prices),
            "Primal and dual values must coincide",
        )
        require(self.gap == _gap(a, self.choice), "Incorrect optimum gap")
        return self


def _matrix(scores):
    a = np.asarray(scores)
    require(
        a.ndim == 2
        and 0 <= a.shape[0] <= a.shape[1] <= MAXIMUM
        and a.dtype.kind in "iu"
        and np.all(a >= -LIMIT)
        and np.all(a <= LIMIT),
        "Use a bounded rectangular integer matrix",
    )
    return a.astype(np.int64, copy=False)


def _gap(a, choice):
    # Any other injection differs by alternating cycles and paths ending in
    # free columns. Arc cost is the loss of the row that takes the next column.
    n, m = a.shape
    if not n or m < 2:
        return None
    used = np.asarray(choice, dtype=np.int64)
    loss = a[np.arange(n), used, None] - a
    edge = loss[:, used].copy()
    dist = edge.copy()
    for i in range(n):
        np.minimum(dist, dist[:, i, None] + dist[i, None, :], out=dist)
    require(np.all(dist.diagonal() >= 0), "Negative exchange cycle")
    np.fill_diagonal(edge, INF)
    # A cycle has at least two edges. Its return path may use any row.
    best = int(np.min(edge + dist.T))
    if m > n:
        free = np.ones(m, dtype=bool)
        free[used] = False
        last = loss[:, free].min(axis=1)
        best = min(best, int(np.min(dist + last[None, :])))
    require(0 <= best < INF // 2, "Invalid maximum")
    return best


def solve(scores):
    """Maximum-weight injection by shortest augmenting paths, with all ties stable."""
    a = _matrix(scores)
    n, m = a.shape
    u = [0] * (n + 1)
    v = [0] * (m + 1)
    owner = [0] * (m + 1)
    for i in range(1, n + 1):
        owner[0] = i
        slack = [INF] * (m + 1)
        prev = [0] * (m + 1)
        used = [False] * (m + 1)
        col = 0
        while owner[col]:
            used[col] = True
            row = owner[col]
            w = a[row - 1]
            change = INF
            target = 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                alt = -int(w[j - 1]) - u[row] - v[j]
                if alt < slack[j]:
                    slack[j] = alt
                    prev[j] = col
                if slack[j] < change:
                    change, target = slack[j], j
            for j in range(m + 1):
                if used[j]:
                    u[owner[j]] += change
                    v[j] -= change
                else:
                    slack[j] -= change
            col = target
        while col:
            owner[col] = owner[prev[col]]
            col = prev[col]
    choice = [-1] * n
    for j, i in enumerate(owner[1:]):
        if i:
            choice[i - 1] = j
    cols = tuple(choice)
    return Matching(cols, v[0], tuple(-x for x in u[1:]), tuple(-x for x in v[1:]), _gap(a, cols)).check(
        a
    )


@dataclass(frozen=True)
class Map:
    """Images and assignments in sensor-byte order, with exact anchors removed from the free problem."""

    samples: tuple[bytes, ...]
    columns: tuple[int, ...]
    local: tuple[int, ...]
    rounded: tuple[int, ...]
    fixed: tuple[int, ...]
    free: tuple[int, ...]
    optimum: Matching

    @property
    def unique(self):
        return self.optimum.gap != 0


def rewards(palette, x, mode):
    f = features(x)
    if mode == "align":
        return f @ palette.matrix() @ simplex(len(palette.centers)).T
    if mode == "nearest":
        t = features(palette.centers)
        return 2 * f @ t.T - (f * f).sum(1)[:, None] - (t * t).sum(1)[None, :]
    raise ValueError("Use align or nearest")


def collection(palette: Palette, measured, mode="align"):
    """Return projected measurements and a witness. No image in the input is changed."""
    a = np.asarray(measured)
    require(a.ndim >= 2 and a.shape[-1] == WIDTH and a.dtype == np.uint8, "Require measured glyphs")
    out = a.copy().reshape(-1, WIDTH)
    ok = out[:, :INK].any(axis=1)
    x, inv = np.unique(out[ok, :MEASURED], axis=0, return_inverse=True)
    n = len(x)
    m = len(palette.centers)
    require(n <= m, "More distinct marks than available shapes")
    samples = tuple(map(bytes, x))
    known = {bytes(v): i for i, v in enumerate(palette.centers)}
    assignment = np.array([known.get(b, -1) for b in samples], dtype=np.int64)
    fixed = np.flatnonzero(assignment >= 0)
    rows = np.flatnonzero(assignment < 0)
    cols = np.setdiff1d(np.arange(m), assignment)
    scores = rewards(palette, x, mode)
    require(np.isfinite(scores).all() and np.all(abs(scores) <= LIMIT / Q), "Invalid scores")
    quant = np.rint(scores * Q).astype(np.int64)
    witness = solve(quant[np.ix_(rows, cols)])
    assignment[rows] = cols[list(witness.choice)]
    require(len(set(assignment)) == n, "Repeated prototype")
    out[ok, :MEASURED] = palette.centers[assignment[inv.reshape(-1)]]
    mapping = Map(
        samples,
        tuple(assignment.tolist()),
        tuple(palette.indices(x, mode).tolist()),
        tuple(quant.argmax(1).tolist()),
        tuple(fixed.tolist()),
        tuple(cols.tolist()),
        witness,
    )
    return out.reshape(a.shape), mapping
