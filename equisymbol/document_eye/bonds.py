"""Exact marginals of a binary chain and fast selection for expected positional F1.

The finite quadrature approximation has a uniform, separately checked
coefficient error for all page lengths. No independence of sites is needed
for the ranking or convexity argument. The chain makes the sums inexpensive.
"""

from ctypes import CDLL, c_int, c_double
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import numpy as np
from numpy.ctypeslib import ndpointer

LIMIT = 8192
EPS = 2.0**-14
CAP = 1.0 - 2.0**-12
ERROR = 0.000062
SOURCE = Path(__file__).with_suffix(".cpp")
EXPECTED = "d211d8e9701bc1a9ea4f2d8d224e76f40721ec0f44548c8681494be78f3b52d4"
FLAGS = (
    "-std=c++17",
    "-O3",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-fPIC",
    "-shared",
    "-fno-exceptions",
    "-fno-rtti",
    "-fno-fast-math",
    "-ffp-contract=off",
)


@lru_cache(maxsize=1)
def points():
    y = sqrt(3 / 5)
    items = []
    for j in range(14):
        lo = 1.0 - 0.5**j
        hi = 1.0 - 0.5 ** (j + 1) if j < 13 else 1.0
        a = (hi + lo) * 0.5
        b = (hi - lo) * 0.5
        items.extend([(a - b * y, b * 5 / 9), (a, b * 8 / 9), (a + b * y, b * 5 / 9)])
    nodes, weights = np.array(items, np.float64).T.copy()
    if not np.all(np.diff(nodes) > 0) or nodes[-1] >= 1:
        raise ArithmeticError("Bad nodes")
    for seq in (nodes, weights):
        seq.setflags(write=False)
    return nodes, weights


@lru_cache(maxsize=1)
def kernel():
    body = SOURCE.read_bytes()
    if sha256(body).hexdigest() != EXPECTED:
        raise RuntimeError("Unverified source for answer coupling")
    with TemporaryDirectory(prefix="bonds_") as tmp:
        work = Path(tmp).resolve()
        path = work / "program.so"
        subprocess.run(
            ["/usr/bin/c++", *FLAGS, "-x", "c++", "-", "-o", str(path)],
            input=body,
            check=True,
            timeout=50,
            cwd=work,
            env={"LANG": "C", "PATH": "/usr/bin:/bin", "TMPDIR": str(work)},
        )
        lib = CDLL(str(path))
    mat = ndpointer(dtype=np.float64, ndim=3, flags=("C_CONTIGUOUS", "ALIGNED"))
    vec = ndpointer(dtype=np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    out = ndpointer(
        dtype=np.float64, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE")
    )
    row = ndpointer(
        dtype=np.uint8, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE")
    )
    lib.included.argtypes = [c_int, c_int, c_double, mat, vec, out]
    lib.included.restype = c_int
    lib.whole.argtypes = [c_int, c_double, mat, row]
    lib.whole.restype = c_int
    return lib


def row(x, n, lo, hi):
    a = np.asarray(x)
    if (
        a.dtype.kind not in "iuf"
        or a.shape != (n,)
        or not np.isfinite(a).all()
        or np.any(a < lo)
        or np.any(a > hi)
    ):
        raise ValueError("Invalid site or coupling probability")
    return np.array(a, np.float64, order="C", copy=True)


class Law:
    """One probability per position, one coupling per consecutive pair."""

    def __init__(self, p, r):
        n = np.size(p)
        if not 1 <= n <= LIMIT:
            raise ValueError("Use a nonempty page of at most 8192 marks")
        self.p = p = row(p, n, EPS, 1 - EPS)
        self.r = r = row(r, n - 1, 0, CAP)
        a, b = p[:-1], p[1:]
        z = np.empty((n - 1, 2, 2), np.float64)
        # Calculate the smaller event directly, even at very unequal marginals.
        z[:, 0, 0] = (1 - r) * (1 - b) + r * np.minimum(1 - a, 1 - b) / (1 - a)
        z[:, 0, 1] = (1 - r) * b + r * np.maximum(0, b - a) / (1 - a)
        z[:, 1, 0] = (1 - r) * (1 - b) + r * np.maximum(0, a - b) / a
        z[:, 1, 1] = (1 - r) * b + r * np.minimum(a, b) / a
        if (
            not np.all(z > 0)
            or not np.allclose(z.sum(-1), 1.0, rtol=0, atol=5e-16)
            or not np.allclose(
                z[:, 0, 1] * (1 - a) + z[:, 1, 1] * a, b, rtol=0, atol=5e-16
            )
        ):
            raise ArithmeticError("Inconsistent marginals")
        self.transitions = z
        for arr in (self.p, self.r, z):
            arr.setflags(write=False)

    def log_terms(self, mask):
        a = np.asarray(mask)
        if (
            a.shape != self.p.shape
            or a.dtype.kind not in "biu"
            or np.any((a != 0) & (a != 1))
        ):
            raise ValueError("A binary path needs a decision at each position")
        a = a.astype(np.int64)
        p0 = self.p[0] if a[0] else 1 - self.p[0]
        return np.log(np.r_[p0, self.transitions[np.arange(len(a) - 1), a[:-1], a[1:]]])

    def moments(self):
        x, _ = points()
        result = np.empty((len(self.p), len(x)), np.float64)
        if kernel().included(
            len(self.p), len(x), self.p[0], self.transitions, x, result
        ):
            raise ValueError("Invalid number of sites or nodes")
        if not np.all((result >= 0) & (result <= self.p[:, None] + 1e-10)):
            raise ArithmeticError("Invalid discounted inclusion sum")
        return result

    def mode(self):
        active = np.empty(len(self.p), np.uint8)
        if kernel().whole(len(self.p), self.p[0], self.transitions, active):
            raise ValueError("Invalid path")
        return np.flatnonzero(active)

    def choose(self):
        return maximize(self.moments())


@dataclass(frozen=True)
class Decision:
    sites: np.ndarray
    reward: float
    tested: tuple[int, ...]
    pruned: int
    closest: float | None


def maximize(moments):
    """Chord bounds for a convex score per address, with changing ranks.

    sum of top-k gains at an intermediate length is at most the
    interpolation of the two best *k*-site sums at the bracketing lengths.
    Interpolating the two optimal values at their own lengths is unsafe.
    """
    x, w = points()
    if (
        moments.ndim != 2
        or not 1 <= len(moments) <= LIMIT
        or moments.shape[1] != len(x)
        or not np.all(np.isfinite(moments) & (moments >= 0) & (moments <= 1 + 1e-10))
    ):
        raise ValueError("Invalid inclusion moments")
    n = len(moments)
    best = -1.0
    order = []
    best_k = 0
    labels = None

    def test(k):
        nonlocal best, best_k, labels
        score = moments @ (2 * w * x**k)
        sums = np.cumsum(np.sort(score)[::-1])
        y = float(sums[k - 1])
        order.append(k)
        if y > best or (y == best and k < best_k):
            best, best_k, labels = y, k, score
        return sums

    first = test(1)
    stack = [(1, n, first, test(n))] if n > 1 else []
    discard = 0
    top = -1.0
    while stack:
        lower, h, a, b = stack.pop()
        if h == lower + 1:
            continue
        idx = np.arange(lower + 1, h, dtype=np.int64)
        values = (a[lower : h - 1] * (h - idx) + b[lower : h - 1] * (idx - lower)) / (
            h - lower
        )
        largest = float(values.max())
        if largest + 1e-10 < best:
            discard += h - lower - 1
            top = max(largest, top)
            continue
        # Bisection remains logarithmic in stack depth even at an endpoint tie.
        mid = (lower + h) // 2
        costs = test(mid)
        stack.append((mid, h, costs, b))
        stack.append((lower, mid, a, costs))
    if discard + len(order) != n or not (0 <= best < 1 + ERROR + 1e-9):
        raise ArithmeticError("Invalid range certificate or reward")
    a = np.argsort(-labels, kind="stable")[:best_k]
    return Decision(
        np.sort(a), best, tuple(order), discard, None if top < 0 else best - top
    )
