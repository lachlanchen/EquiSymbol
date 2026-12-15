"""Eight decisions for a 28,561-place visual alphabet. No learned lookup table.

Use the order of visual representatives in a shared local alphabet. A
successful decision addresses pixels, not a guaranteed Unicode reading.
The module is independent of any particular font and of text token IDs.
"""

from __future__ import annotations

from itertools import combinations
import numpy as np

BASE = 13
WIDTH = 8
DEGREE = 3
CAPACITY = BASE ** (DEGREE + 1)
CHECKS = tuple((2 * i, 2 * i + 1, 2 * j, 2 * j + 1) for i, j in combinations(range(4), 2))


def _interpolate(subset):
    # Solve for low-to-high polynomial coefficients by elimination over F_13.
    a = np.concatenate([_evaluation[:, subset].T, np.eye(4, dtype=np.int32)], axis=1)
    for j in range(4):
        k = next(k for k in range(j, 4) if a[k, j])
        a[[j, k]] = a[[k, j]]
        a[j] = a[j] * pow(int(a[j, j]), -1, BASE) % BASE
        for k in range(4):
            if j != k:
                a[k] = (a[k] - a[k, j] * a[j]) % BASE
    return a[:, 4:].T


_place = BASE ** np.arange(4, dtype=np.int32)
_evaluation = np.arange(1, 9, dtype=np.int32)[None, :] ** np.arange(4, dtype=np.int32)[:, None] % BASE
_inverse = tuple(_interpolate(s) for s in CHECKS)


def _integers(values, limit):
    x = np.asarray(values)
    if x.dtype.kind not in "iu" or (x.size and (x.max() >= limit or x.min() < 0)):
        raise ValueError("Nonnegative integers in the shared alphabet required")
    return x.astype(np.int32, copy=False)


def encode(indices):
    """Index array of arbitrary shape to an array with a final axis of eight digits."""
    x = _integers(indices, CAPACITY)
    return (x[..., None] // _place % BASE @ _evaluation) % BASE


def decode(digits, *, size=CAPACITY):
    """Return the in-range index and Hamming distance or (-1, -1) to abstain.

    Recover every pattern of at most two erroneous digits. More errors
    may yield a different accepted word. This does not certify recognition.
    """
    if isinstance(size, bool) or not isinstance(size, int) or not 1 <= size <= CAPACITY:
        raise ValueError("Choose an alphabet size within capacity")
    data = _integers(digits, BASE)
    if data.shape[-1:] != (WIDTH,):
        raise ValueError("Eight received digits are required")
    shape = data.shape[:-1]
    flat = data.reshape(-1, WIDTH)
    output = np.full(len(flat), -1, dtype=np.int32)
    distance = np.full_like(output, -1)
    active = np.arange(len(output))
    for positions, inv in zip(CHECKS, _inverse, strict=True):
        if not len(active):
            break
        raw = flat[active]
        coeff = raw[:, positions] @ inv % BASE
        index = coeff @ _place
        errors = np.count_nonzero((coeff @ _evaluation % BASE) != raw, axis=1)
        valid = (errors <= 2) & (index < size)
        output[active[valid]] = index[valid]
        distance[active[valid]] = errors[valid]
        active = active[~valid]
    return output.reshape(shape), distance.reshape(shape)
