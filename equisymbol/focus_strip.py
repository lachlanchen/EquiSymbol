"""Transfer positional attention as one visible, fixed-total dot per column.

Rounding happens on exact cumulative sums of the stored finite binary weights.
For a step kernel, CDF error matters only at a change in the preference.
"""

from __future__ import annotations

import math
import struct
from typing import NamedTuple
from zlib import compress, crc32, decompressobj

import numpy as np

LIMIT = 4096
MAGIC = b"\x89PNG\r\n\x1a\n"


def _chunk(kind, data):
    return (
        struct.pack(">I", len(data))
        + kind
        + data
        + struct.pack(">I", crc32(kind + data))
    )


def _header(n, bits):
    if (
        not isinstance(n, int)
        or isinstance(n, bool)
        or not 1 <= n <= LIMIT
        or not isinstance(bits, int)
        or isinstance(bits, bool)
        or bits not in (8, 16)
    ):
        raise ValueError("Use one greyscale position per mark")
    return MAGIC + _chunk(b"IHDR", struct.pack(">IIBBBBB", n, 1, bits, 0, 0, 0, 0))


def ticks(focus, bits=16):
    """CDF rounding with exact integral comparisons even at the half-unit boundary."""
    v = np.asarray(focus, dtype=np.float64)
    if v.ndim != 1 or not np.isfinite(v).all() or not (v >= 0).all():
        raise ValueError("Expected a nonnegative vector")
    _header(len(v), bits)
    grid = (1 << bits) - 1
    fractions = [x.as_integer_ratio() for x in v.tolist()]
    depth = max(z.bit_length() for _, z in fractions)
    items = [a << (depth - z.bit_length()) for a, z in fractions]
    total = sum(items)
    if total == 0:
        raise ValueError("Empty distribution")
    prefix = 0
    prev = 0
    marks = []
    for value in items:
        prefix += value
        now = (2 * grid * prefix + total) // (2 * total)
        marks.append(now - prev)
        prev = now
    if prev != grid or min(marks) < 0:
        raise ArithmeticError("Rounding did not conserve mass")
    return np.array(marks, dtype=np.int64)


def ribbon(focus, bits=16):
    ink = ticks(focus, bits)
    shade = (1 << bits) - 1 - ink
    raw = b"\0" + shade.astype(">u2" if bits == 16 else "u1").tobytes()
    return (
        _header(len(ink), bits)
        + _chunk(b"IDAT", compress(raw, 6))
        + _chunk(b"IEND", b"")
    )


def resolve(png, n, bits=16):
    """Decode the one-row subset we write. No labels, metadata or colour profiles."""
    pre = _header(n, bits)
    length = n * (bits // 8) + 1
    if not isinstance(png, bytes) or len(png) > length + 192 or not png.startswith(pre):
        raise ValueError("Different attention image")
    body = png[len(pre) :]
    data = body[8:-16]
    if body != _chunk(b"IDAT", data) + _chunk(b"IEND", b""):
        raise ValueError("Wrong attention chunks")
    import zlib

    reader = decompressobj()
    try:
        raw = reader.decompress(data, length + 1)
    except zlib.error as exc:
        raise ValueError("Invalid attention pixels") from exc
    if not reader.eof or reader.unused_data or len(raw) != length or raw[0] != 0:
        raise ValueError("Wrong attention image geometry")
    grid = (1 << bits) - 1
    counts = grid - np.frombuffer(raw, ">u2" if bits == 16 else "u1", offset=1).astype(
        np.int64
    )
    if counts.sum() != grid:
        raise ValueError("Attention ink has changed")
    return counts.astype(np.float64) / grid


class Test(NamedTuple):
    clear: bool
    gap: float | None
    margin: float | None
    index: int | None


def test_action(rows, prior, chosen, *, bits=16):
    """Bound the old location multiplier for every first mark, in one pass.

    Within a first mark the best endpoint, including its tie break, does not
    depend on the multiplier. At the back of the vector are the fixed replies.
    A negative answer asks for a full read of the preceding query.
    """
    from .turn_attention import BREAKS, WORDS

    heads, columns = zip(*rows, strict=True)
    h = np.stack(heads).astype(np.float64)
    c = np.concatenate(columns, axis=0).astype(np.float64)
    n = len(c)
    _header(n, bits)
    widths = np.array([len(v) for v in columns])
    end = WORDS + 1
    prior = np.asarray(prior, dtype=np.float64)
    if (
        h.shape != (len(widths), end + len(BREAKS) + 1)
        or c.shape != (n, 4)
        or min(widths) <= 0
        or prior.shape != (n,)
        or np.min(prior) < 0
        or not abs(float(prior.sum()) - 1) < 1e-10
    ):
        raise ValueError("Invalid locations or heads")
    unknown = Test(False, None, None, None)
    if not (np.isfinite(h).all() and np.isfinite(c).all()):
        return unknown
    # Keep well clear of underflow, especially in the subtractions at a cut.
    # Values outside these conditions require full recovery.
    if (
        np.abs(h[:, end:]).max() > 240
        or np.abs(h[:, :end]).max() > 1.0e5
        or np.abs(c[:, 2]).max() > 1.0e5
    ):
        return unknown
    a = np.repeat(np.arange(len(h)), widths)
    place = np.log(widths / n)
    base = (place + h[:, 0])[a] + c[:, 2]
    bank = np.logaddexp.reduce(place[:, None] + h[:, 1:end], axis=0)
    cuts = np.empty((n, len(BREAKS) + 2), dtype=np.int32)
    cuts[:, 0], cuts[:, -1] = 0, n
    cuts[:, 1:-1] = np.clip(np.arange(n)[:, None] + BREAKS, 0, n)
    w = np.exp(h[:, end:])[a]
    cdf = np.r_[0.0, np.cumsum(prior, dtype=np.float64)]
    center = (np.diff(cdf[cuts], axis=1) * w).sum(axis=1)
    normal = (np.diff(cuts, axis=1) * w).sum(axis=1) / n
    inside = (cuts[:, 1:-1] > 0) & (cuts[:, 1:-1] < n)
    change = (np.abs(np.diff(w, axis=1)) * inside).sum(axis=1)
    radius = change / (2 * ((1 << bits) - 1)) + 1e-10 * w.max(axis=1)
    lower = np.maximum(0.0, center - radius)
    upper = center + radius
    with np.errstate(divide="ignore"):
        score = np.r_[base + np.log(center / normal), bank]
        hi = np.r_[base + np.log(upper / normal), bank]
        lo = np.r_[base + np.log(lower / normal), bank]
    i = int(np.argmax(score))
    if not i == chosen or not np.isfinite(lo[i]):
        return unknown
    hi[i] = -np.inf
    gap = float(lo[i] - np.max(hi))
    margin = float(score[i] - np.partition(score, -2)[-2])
    if not math.isfinite(gap) or not math.isfinite(margin):
        return unknown
    return Test(gap > 1.0e-7, gap, margin, i)
