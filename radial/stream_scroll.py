"""Join overlapping views of anonymous glyphs without clipping any legal answer.

All positions are absolute on the supplied stream. Scores stay in a frontier
as wide as one window. A position is retired only when every window that can
observe it has contributed. No tokenizer, font or neural runtime is imported.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import sqrt
from numbers import Integral

import numpy as np

from .stream_edges import signs, balanced, restore

CAPACITY = 960
WIDTH = 96
ALIGN = 4
RADIX = (64, 64, 64, 128)
EXTENT = 64**3
BYTES = sum(RADIX) // 4
WINDOWS = ("prefix", "confidence", "raw", "mean", "aligned")
ARMS = (*WINDOWS, "global")


def integer(x):
    return isinstance(x, Integral) and not isinstance(x, bool)


@dataclass(frozen=True)
class Address:
    left: int
    length: int

    def __post_init__(self):
        if (
            not integer(self.left)
            or not integer(self.length)
            or not 0 <= self.left < EXTENT
            or not 1 <= self.length <= WIDTH
            or int(self.left) + int(self.length) > EXTENT
        ):
            raise ValueError("Unrepresentable location")
        object.__setattr__(self, "left", int(self.left))
        object.__setattr__(self, "length", int(self.length))

    @property
    def right(self):
        return self.left + self.length

    def pack(self):
        hi, last = divmod(self.left, 64)
        first, mid = divmod(hi, 64)
        rows = (first, mid, last, self.length - 1)
        return b"".join(
            np.packbits(balanced(signs(n, i))).tobytes() for n, i in zip(RADIX, rows, strict=True)
        )

    @classmethod
    def receive(cls, packet):
        if not isinstance(packet, bytes) or len(packet) != BYTES:
            raise ValueError("Invalid scroll address")
        entries = []
        delta = []
        at = 0
        for n in RADIX:
            length = n // 4
            chunk = np.unpackbits(np.frombuffer(packet, np.uint8, count=length, offset=at))
            m, d = restore(chunk, n)
            entries.append(m)
            delta.append(d)
            at += length
        a, b, c, w = entries
        return cls((a * 64 + b) * 64 + c, w + 1), tuple(delta)

    def cells(self, source):
        from .stream_folio import Folio

        page = source.cells if isinstance(source, Folio) else source
        if self.right > len(page):
            raise ValueError("Selected location outside this page")
        return Folio(tuple(page[self.left : self.right])).strip_labels()


def windows(question, length):
    """Return (left, exclusive right) along the original source."""
    if (
        not integer(question)
        or not integer(length)
        or not 0 < question < CAPACITY
        or not 0 < length <= EXTENT
    ):
        raise ValueError("Require a question and up to 262144 source cells")
    n, q = int(length), int(question)
    c = CAPACITY - q
    if n <= c:
        return ((0, n),)
    if c < 4 * WIDTH:
        raise ValueError("Keep the complete question within 576 cells for scrolling")
    steps = (n - c + ALIGN - 1) // ALIGN
    stride = (c - 2 * WIDTH) // ALIGN
    count = (steps + stride - 1) // stride
    starts = [ALIGN * (i * steps // count) for i in range(count + 1)]
    return tuple((a, min(n, a + c)) for a in starts)


def legal(n):
    w = min(n, WIDTH)
    return w * n - w * (w - 1) // 2


def mask(n):
    return np.arange(n)[:, None] + np.arange(WIDTH) < n


def check(band, n):
    if band.shape != (n, WIDTH) or band.dtype.kind != "f":
        raise ValueError("Expected a floating point band in absolute length order")
    valid = mask(n)
    if not np.isfinite(band[valid]).all() or not np.isneginf(band[~valid]).all():
        raise ValueError("A legal score is absent or an illegal address has mass")
    return valid


@dataclass(frozen=True)
class Winner:
    address: Address
    score: float


def best(values, start=0):
    i = int(values.argmax())
    s = float(values.flat[i])
    if not np.isfinite(s):
        raise ValueError("Empty quotation measure")
    j, w = divmod(i, WIDTH)
    return Winner(Address(start + j, w + 1), s)


@dataclass(frozen=True)
class Diagnostics:
    windows: int
    candidates: int
    evaluated: int
    shared: int
    rms: float
    offset_range: float


def combine(question: int, length: int, bands: Iterable[np.ndarray], arms=WINDOWS):
    """Linear work in the number of scores. Adjacent differences fix the gauge.

    Keep O(C*96) scores at fixed question width. Use only 'aligned' in
    single-reader serving so confidence and the other controls cost nothing.
    The score in Winner is a logit on its own scale, not a probability.
    """
    arms = tuple(arms)
    if not arms or len(set(arms)) != len(arms) or any(a not in WINDOWS for a in arms):
        raise ValueError("Unknown or repeated rule")
    pairs = windows(question, length)
    if arms == ("prefix",):
        pairs = pairs[:1]
    winners = {}
    c = pairs[0][1]
    shape = (c, WIDTH)
    count = np.zeros(shape, dtype=np.int32)
    frontier = {
        k: np.full(shape, 0.0 if k in ("mean", "aligned") else -np.inf) for k in arms if k != "prefix"
    }
    previous = None
    last = 0
    common = 0
    residual = 0.0
    offset = low = high = 0.0
    coverage = work = 0
    for h, ((lo, hi), raw) in enumerate(zip(pairs, bands, strict=True)):
        n = hi - lo
        valid = check(raw, n)
        z = np.asarray(raw, dtype=np.float64)
        if h == 0 and "prefix" in arms:
            winners["prefix"] = best(z)
        if previous is not None and "aligned" in arms:
            common_width = last - lo
            if common_width < 2 * WIDTH:
                raise ArithmeticError("Insufficient overlap")
            old = previous[-common_width:]
            use = mask(common_width)
            d = z[:common_width][use] - old[use]
            shift = float(d.mean())
            offset += shift
            low = min(low, offset)
            high = max(high, offset)
            common += len(d)
            residual += float(np.square(d - shift).sum())
        count[:n] += valid
        work += legal(n)
        for k, x in frontier.items():
            if k == "confidence":
                norm = z.max()
                logsum = norm + np.log(np.exp(z - norm).sum())
                np.maximum(x[:n], z - logsum, out=x[:n])
            elif k == "raw":
                np.maximum(x[:n], z, out=x[:n])
            else:
                inc = z if k == "mean" else z - offset
                np.add(x[:n], inc, out=x[:n], where=valid)
        # No later window can include any interval starting before this edge.
        retire = (pairs[h + 1][0] - lo) if h + 1 < len(pairs) else n
        m = count[:retire]
        supported = m > 0
        coverage += int(supported.sum())
        for k, x in frontier.items():
            block = x[:retire]
            if k in ("mean", "aligned"):
                block[~supported] = -np.inf
                np.divide(block, m, out=block, where=supported)
            win = best(block, lo)
            if k not in winners or win.score > winners[k].score:
                winners[k] = win
            x[: c - retire] = x[retire:]
            x[c - retire :] = 0 if k in ("mean", "aligned") else -np.inf
        count[: c - retire] = count[retire:]
        count[c - retire :] = 0
        previous, last = z, hi
    if coverage != legal(pairs[-1][1]) or set(winners) != set(arms):
        raise ArithmeticError("At least one interval was missed")
    return winners, Diagnostics(
        len(pairs), coverage, work, common, sqrt(residual / common) if common else 0.0, high - low
    )
