"""Bounds on scores before block compression. They cannot certify the name itself."""

import numpy as np


def bin_number(cosine):
    c = np.asarray(cosine, np.float64)
    if c.ndim != 1 or not c.size or not np.isfinite(c).all() or (np.abs(c) > 1 + 1e-10).any():
        raise ValueError("Each class needs one finite cosine")
    return np.floor((1 + c.clip(-1.0, 1.0)) * 127.5).astype(np.uint8)


def corners(code):
    code = np.asarray(code)
    if code.ndim != 1 or not code.size or code.dtype != np.uint8:
        raise ValueError("Expect one byte per class")
    x = code.astype(np.float64)
    return x / 127.5 - 1, np.minimum((x + 1) / 127.5 - 1, 1.0)


def enclosure(y, lower, upper, *, sphere=True):
    """Inputs are normalized. Include ties and separately budget numerical error."""
    s, a, b = (np.asarray(v, np.float64) for v in (y, lower, upper))
    if (
        s.ndim != 2
        or not s.size
        or a.shape != (s.shape[1],)
        or a.shape != b.shape
        or (a > b).any()
        or any(not np.isfinite(x).all() or (np.abs(x) > 1 + 1e-10).any() for x in (s, a, b))
    ):
        raise ValueError("Inconsistent range or non-unit directions")
    s = np.clip(s, -1.0, 1.0)
    a = np.clip(a, -1.0, 1.0)
    b = np.clip(b, -1.0, 1.0)
    delta = np.sqrt(2 - 2 * a)
    lo = np.maximum(-1.0, s - delta)
    hi = np.minimum(1.0, s + delta)
    if sphere:
        least = np.maximum(0, np.maximum(a, -b))
        radius = np.sqrt((1 - s * s) * (1 - least * least))
        i, j = s * a, s * b
        lo = np.maximum(lo, np.minimum(i, j) - radius)
        hi = np.minimum(hi, np.maximum(i, j) + radius)
    return lo, hi


def survivors(lo, hi, *, epsilon=1e-9):
    """If each endpoint may err by epsilon, pay it on both sides."""
    if (
        not 0 <= epsilon < 1
        or lo.shape != hi.shape
        or lo.ndim != 2
        or not lo.size
        or not np.isfinite(lo).all()
        or not np.isfinite(hi).all()
        or (lo > hi + 2 * epsilon).any()
    ):
        raise ValueError("Bad enclosure")
    return hi + epsilon >= lo.max(axis=1, keepdims=True) - epsilon
