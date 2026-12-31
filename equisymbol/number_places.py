"""A bounded numeral grammar on physical glyph addresses.

The only comparison features are order statistics. The writer needs exact
decimal values for execution. No scalar value is passed as an embedding.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re
import string

import numpy as np

SCALE = 10**6
PERCENT = 100 * SCALE
MAXIMUM = 80
LITERALS = 21
ORDER_DIM = 8
QUOTED, LITERAL, READ, REST, TOTAL, GAP = range(6)
NAMES = ("quote", "literal", "read", "complement", "sum", "difference")

# This grammar only describes how to read numbers. No question or answer
# patterns are used. Hyphens are breaks, including in scores and dates.
SMALL = dict(
    enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
)
WORD = {s: i for i, s in SMALL.items()}
WORD.update(
    {
        s: i * 10
        for i, s in enumerate(
            "thirty forty fifty sixty seventy eighty ninety".split(), 3
        )
    }
)
KNOWN = string.ascii_letters + string.digits + "., "
NUM = re.compile(r"[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?|[a-z]+")
SPELLED = re.compile(r"[0-9]{1,10}(?:\.[0-9]{1,6})?\Z")


def number(token: str):
    if token in WORD:
        return WORD[token] * SCALE
    plain = token.replace(",", "")
    if not SPELLED.fullmatch(plain):
        return None
    units, _, part = plain.partition(".")
    return int(units) * SCALE + int(part.ljust(6, "0"))


def decimal(value: int) -> str:
    units, part = divmod(abs(int(value)), SCALE)
    return ("-" if value < 0 else "") + ("%d.%06d" % (units, part)).rstrip("0").rstrip(
        "."
    )


def reference(token: str):
    """Parse an annotated result. Never used when a reader answers."""
    try:
        x = Decimal(token.strip().replace(",", ""))
        if not x.is_finite() or abs(x) >= 10**11:
            return None
        if int(x * SCALE) != x * SCALE:
            return None
        return int(x * SCALE)
    except (ValueError, InvalidOperation):
        return None


@dataclass(frozen=True)
class Place:
    start: int
    stop: int
    value: int


def scan(projected: str):
    for token in NUM.finditer(projected):
        val = number(token[0])
        if val is not None:
            yield Place(token.start(), token.end(), val)


def spelling(line):
    """Training and coverage checks with the same fixed inventory as the reader."""
    return "".join(c.lower() if c in KNOWN else " " for c in line)


class Projection:
    """A pointwise transducer. Everything outside the inventory is a break."""

    def __init__(self, keys):
        if len(keys) != len(KNOWN) or max(keys) > 65535 or min(keys) < 1:
            raise ValueError("An ordinary numeral glyph is missing")
        self.map = np.full(65536, 32, dtype=np.uint8)
        for k, ch in zip(keys, KNOWN.lower(), strict=True):
            if self.map[k] not in (32, ord(ch)):
                raise ValueError("Conflicting physical symbols in the numeral alphabet")
            self.map[k] = ord(ch)

    def __call__(self, keys):
        return self.map[np.asarray(keys, dtype=np.uint16)].tobytes().decode("ascii")


def ranks(values):
    """Tie-preserving ranks and signs. Invariant under strictly increasing relabelling."""
    v = np.asarray(values, dtype=np.int64)
    if v.ndim != 1:
        raise ValueError("Expected the assigned scalar at each numerical address")
    if not len(v):
        return np.empty((0, ORDER_DIM), dtype=np.float32)
    ordered = np.sort(v)
    lo = np.searchsorted(ordered, v)
    hi = len(v) - np.searchsorted(ordered, v, side="right")
    before = np.r_[0, np.sign(np.diff(v))]
    after = np.r_[-np.sign(np.diff(v)), 0]
    n = max(1, len(v) - 1)
    return np.stack(
        (
            lo / n,
            hi / n,
            lo == 0,
            hi == 0,
            before,
            after,
            np.sign(v - v[0]),
            np.sign(v - v[-1]),
        ),
        1,
    ).astype(np.float32)


def actions(values):
    """Return one vector of distinct legal actions for each operation.

    An unordered pair has a single address i*N+j, i<j. Occurrences may
    share a value. Indices are relative to this page's numerical addresses.
    """
    v = np.asarray(values, dtype=np.int64)
    n = len(v)
    if v.ndim != 1 or n > MAXIMUM or (v < 0).any() or (v >= 10**10 * SCALE).any():
        raise ValueError("Invalid page values")
    c = np.arange(LITERALS, dtype=np.int64)
    a = np.arange(n)
    ix = a[v <= PERCENT]
    i, j = np.triu_indices(n, 1)
    pair = i * n + j
    return (
        (c, c * SCALE),
        (a, v),
        (ix, PERCENT - v[ix]),
        (pair, v[i] + v[j]),
        (pair, np.abs(v[i] - v[j])),
    )


def witness(kind, slot, values):
    """An executable operand trace. The ranker supplies kind and address."""
    if kind == LITERAL and 0 <= slot < LITERALS:
        return (), slot * SCALE
    n = len(values)
    if kind in (READ, REST) and 0 <= slot < n:
        x = int(values[slot])
        if kind == REST and x > PERCENT:
            raise ValueError("Complement outside [0, 100]")
        return (slot,), x if kind == READ else PERCENT - x
    if kind in (TOTAL, GAP) and n:
        i, j = divmod(slot, n)
        if 0 <= i < j < n:
            a, b = int(values[i]), int(values[j])
            return (i, j), a + b if kind == TOTAL else abs(a - b)
    raise ValueError("Invalid arithmetic witness")


@dataclass(frozen=True)
class Choice:
    kind: int
    slot: int
    value: int | None
    mass: float
    witness_mass: float
    aliases: int


def choose(quote, weights, values, *, execute=True, pool=True):
    """MAP among the best interval and all numerical result classes.

    Quotation preserves the exact source strip and its address. Normalized
    numbers are a different output type. Use the most likely action within
    the winning numerical class for the example shown to the reader.
    """
    route = actions(values)
    end = len(route) if execute else 2
    slots = [r[0] for r in route[:end]]
    amounts = [r[1] for r in route[:end]]
    ps = [
        np.asarray(z, dtype=np.float64).reshape(-1)[x]
        for z, x in zip(weights[:end], slots, strict=True)
    ]
    p = np.concatenate(ps)
    value = np.concatenate(amounts)
    qslot, qmass, qsum = quote
    norm = float(qsum) + p.sum()
    if (
        not 0 <= qmass <= qsum
        or not np.isfinite(norm)
        or norm <= 0
        or not (p >= 0).all()
    ):
        raise ValueError("Expected finite nonnegative probability masses")
    if pool:
        keys, idx = np.unique(value, return_inverse=True)
        total = np.bincount(idx, p)
        winner = int(total.argmax())
        mass = total[winner]
        valid = np.flatnonzero(idx == winner)
        addr = valid[p[valid].argmax()]
        multiplicity = len(valid)
    else:
        addr = int(p.argmax())
        mass = p[addr]
        multiplicity = 1
    if qmass >= mass:
        return Choice(
            QUOTED, int(qslot), None, float(qmass / norm), float(qmass / norm), 1
        )
    kind = np.repeat(np.arange(1, end + 1), list(map(len, slots)))[addr]
    slot = int(np.concatenate(slots)[addr])
    _, target = witness(int(kind), slot, values)
    assert target == value[addr]
    return Choice(
        int(kind), slot, target, float(mass / norm), float(p[addr] / norm), multiplicity
    )
