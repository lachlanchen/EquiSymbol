"""An integer certificate for the number of independent optical log odds."""

from hashlib import sha256
from math import isqrt

import numpy as np


# Every finite binary16 number is an integer times 2**-24. Scaling all rows
# by this nonzero value does not change rank over the reals.
SCALE = 2**24
PRIME = 65521


def minor(table):
    """Find a full-rank key-difference minor, or give a lower bound."""
    x = np.asarray(table)
    if x.ndim != 2 or min(x.shape) < 1 or x.dtype != np.float16 or not np.isfinite(x).all():
        raise ValueError("A finite 2D half-precision key matrix is required")
    assert all(PRIME % k for k in range(2, isqrt(PRIME) + 1))
    n, d = x.shape
    pivot = []
    basis = []
    used = []
    base = (x[0].astype("f8") * SCALE).astype("i8")
    # Keep only the independent rows. Multiplication of reduced residues
    # and subsequent subtraction fit in int64, including the largest half.
    for j in range(1, n):
        a = (x[j].astype("f8") * SCALE).astype("i8")
        y = (a - base) % PRIME
        for i, col in enumerate(pivot):
            if y[col]:
                y = (y - y[col] * basis[i]) % PRIME
        if y.any():
            col = int(np.argmax(y > 0))
            pivot.append(col)
            used.append(j)
            basis.append((y * pow(int(y[col]), -1, PRIME)) % PRIME)
            if len(pivot) == d:
                break
    # A second elimination uses a column sweep with row pivoting. The
    # determinant is for the *published row and column order*.
    a = (x[used].astype("f8") * SCALE).astype("i8")
    mat = (a - base)[:, pivot] % PRIME
    det = determinant(mat)
    if not det:
        raise ArithmeticError("Singular witness")
    return dict(
        keys=sha256(x.astype("<f2", copy=False).tobytes()).hexdigest(),
        shape=[n, d],
        scale=SCALE,
        prime=PRIME,
        base=0,
        rows=used,
        columns=pivot,
        determinant=det,
        rank_at_least=len(pivot),
        rank_at_most=min(n - 1, d),
    )


def determinant(a):
    b = np.array(a, dtype="i8", copy=True) % PRIME
    if b.ndim != 2 or b.shape[0] != b.shape[1]:
        raise ValueError("A square integer matrix is required")
    value = 1
    for col in range(len(b)):
        lo = col
        while lo < len(b) and b[lo, col] == 0:
            lo += 1
        if lo >= len(b):
            return 0
        if lo != col:
            b[[lo, col]] = b[[col, lo]]
            value = -value
        lead = int(b[col, col])
        value = value * lead % PRIME
        factors = b[col + 1 :, col : col + 1] * pow(lead, -1, PRIME) % PRIME
        b[col + 1 :, col:] = (b[col + 1 :, col:] - factors * b[col, col:]) % PRIME
    return value
