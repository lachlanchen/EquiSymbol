"""Exact surface MAP from bounded-frequency seeds and *all* their aliases.

Use only visual equality. The unit of mass is 2**-149, the least positive
float32. Conversion happens without floating arithmetic or rounding of sums.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .stream_selection_input import CELLS, INTERVAL

UNIT = 1 << 149


def integer(bit):
    # Positive finite IEEE binary32, including subnormals and zero.
    raw = int(bit)
    e = raw >> 23
    if e >= 255:
        raise ValueError("Invalid probability")
    if not e:
        return raw
    return (int(raw & 0x7FFFFF) | 0x800000) << (e - 1)


def alphabet(cells):
    d = {}
    return "".join(chr(d.setdefault((x.width, x.height, x.rgba), len(d))) for x in cells)


def occurrences(body, pattern):
    here = body.find(pattern)
    while here >= 0:
        yield here * INTERVAL + len(pattern) - 1
        here = body.find(pattern, here + 1)


@dataclass(frozen=True)
class Pooled:
    index: int
    mass: int
    winner_address: tuple
    seeds: int
    candidates: int
    additions: int
    alternate: int
    locations: int

    def receipt(self):
        return dict(
            index=self.index,
            numerator=str(self.mass),
            winners=self.winner_address,
            seeds=self.seeds,
            candidates=self.candidates,
            occurrences=self.additions,
            positive_below_threshold=self.alternate,
            locations=self.locations,
        )


def decode(cells, law, primary):
    """Logit winner takes precedence in a surface tie, including a rounded top tie."""
    n = len(cells)
    if law.shape != (n, INTERVAL) or not 1 <= n <= CELLS or law.dtype != np.dtype("<f4"):
        raise ValueError("Use the full float32 interval law")
    if not np.isfinite(law).all() or np.signbit(law).any() or not law.max() > 0 or law.max() > 1:
        raise ValueError("Invalid weights")
    top = law.max()
    if not 0 <= primary < n * INTERVAL or law.flat[primary] != top:
        raise ValueError("Wrong logit winner")
    # Local IDs encode only exact equality on this page. Numeric order is irrelevant.
    body = alphabet(cells)
    ids = np.fromiter(map(ord, body), dtype=np.int32, count=n)
    frequency = np.bincount(ids)[ids].astype(np.int16)
    ends = np.pad(frequency, (0, INTERVAL - 1))
    counts = np.minimum.accumulate(np.lib.stride_tricks.sliding_window_view(ends, INTERVAL), axis=1)
    if np.any((counts == 0) & (law != 0)):
        raise ValueError("Nonzero mass beyond source")
    # At most 24+10 significant bits, so no rounding in this screen.
    seeds = np.flatnonzero(np.multiply(law, counts, dtype=np.float64) >= float(top))
    seen = set()
    bits = law.view("<u4").ravel()
    best = -1
    winners = []
    primary_in = False
    below = 0
    terms = 0
    for seed in seeds.tolist():
        i, d = divmod(seed, INTERVAL)
        label = body[i : i + d + 1]
        if label in seen:
            continue
        seen.add(label)
        contribution = (-1, 0)
        total = 0
        original = False
        for vote in occurrences(body, label):
            terms += 1
            p = integer(bits[vote])
            total += p
            if vote == primary:
                original = True
            rank = (p, -vote)
            if rank > contribution:
                contribution = rank
            if p and int(counts.flat[vote]) * float(law.flat[vote]) < float(top):
                below += 1
        if total >= best:
            if total > best:
                winners = []
                primary_in = False
                best = total
            primary_in |= original
            winners.append(contribution)
    leaders = tuple(sorted(-k for _, k in winners))
    output = int(primary) if primary_in else -max(winners)[1]
    return Pooled(output, best, leaders, len(seeds), len(seen), terms, below, int((counts > 0).sum()))
