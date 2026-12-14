"""Evidence from a distribution before a single output token is generated.

Lengths are byte counts and may stop inside a UTF-8 scalar. For a fixed prefix
the matching dictionary words form a consecutive interval in byte order. We
compute its mass once, including tokenizations that the encoder of the source
page would not have selected. The input also contains the probability of an
exact one-token match. The two numbers describe nested events.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

SPAN = 8
SIGNALS = 4 * SPAN


@dataclass(frozen=True)
class Level:
    keys: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    terminal: np.ndarray

    @classmethod
    def compile(cls, words, order, k, separator):
        # At a fixed level byte padding is unambiguous, even for trailing NULs.
        ranges = {}
        for i, address in enumerate(order):
            raw = words[address]
            if not raw.startswith(separator) or len(raw) < len(separator) + k:
                continue
            prefix = raw[len(separator) : len(separator) + k]
            value = int.from_bytes(prefix, "big") << (8 * (SPAN - k))
            a, b, end = ranges.get(value, (i, i, len(order)))
            if b != i:
                raise ArithmeticError("Discontiguous spelling interval")
            ranges[value] = (a, i + 1, address if len(raw) == k + len(separator) else end)
        keys = np.array(list(ranges), np.uint64)
        if np.any(keys[:-1] >= keys[1:]):
            raise ArithmeticError("Unsorted prefixes")
        # A sentinel entry deals with absent requests and empty levels.
        bounds = np.array([*ranges.values(), (0, 0, len(order))], np.int32)
        return cls(keys, bounds[:, 1], bounds[:, 0], bounds[:, 2])

    def find(self, values):
        i = np.searchsorted(self.keys, values)
        valid = i < len(self.keys)
        valid[valid] = self.keys[i[valid]] == values[valid]
        i[~valid] = len(self.keys)
        return i


@dataclass(frozen=True)
class Spelling:
    order: np.ndarray
    groups: tuple

    @classmethod
    def compile(cls, words):
        if (
            not len(words)
            or len(set(words)) != len(words)
            or any(not isinstance(b, bytes) or not b for b in words)
        ):
            raise ValueError("Use distinct, nonempty byte strings in token order")
        order = np.array(sorted(range(len(words)), key=words.__getitem__), np.int32)
        return cls(
            order,
            tuple(
                tuple(Level.compile(words, order, k, s) for k in range(1, SPAN + 1)) for s in (b"", b" ")
            ),
        )

    def masses(self, pairs, probabilities):
        """Return (cells, 32) in question then page order for each pair.

        'probabilities' includes all token scores after the softmax including
        any control tokens at the end. No conditional renormalization.
        """
        prob = np.asarray(probabilities, dtype=np.float64)
        if (
            prob.ndim != 2
            or len(pairs) != len(prob)
            or prob.shape[1] < len(self.order)
            or not np.isfinite(prob).all()
            or np.min(prob) < 0
            or np.any(np.abs(prob.sum(1) - 1) > 1e-5)
        ):
            raise ValueError("Require one probability distribution per page")
        total = np.zeros((len(prob), len(self.order) + 1), np.float64)
        np.cumsum(prob[:, self.order], axis=1, out=total[:, 1:])
        plain = np.zeros_like(total)
        plain[:, :-1] = prob[:, : len(self.order)]
        words, lengths, which = views(pairs)
        out = np.zeros((len(words), SIGNALS), np.float64)
        for i in range(SPAN):
            key = words & np.uint64(((1 << 64) - 1) ^ ((1 << (8 * (SPAN - 1 - i))) - 1))
            absent = lengths <= i
            for group in range(2):
                level = self.groups[group][i]
                rows = level.find(key)
                rows[absent] = len(level.keys)
                pos = group * (2 * SPAN) + 2 * i
                out[:, pos] = plain[which, level.terminal[rows]]
                out[:, pos + 1] = np.maximum(
                    out[:, pos], total[which, level.upper[rows]] - total[which, level.lower[rows]]
                )
        return out.astype(np.float32)


def views(pairs):
    """A word of eight bytes starting at each glyph, plus available bytes."""
    values = []
    lengths = []
    which = []
    for index, pair in enumerate(pairs):
        if len(pair) != 2:
            raise ValueError("Separate the two fields")
        for text in pair:
            if not isinstance(text, str) or not text:
                raise ValueError("Give two nonempty fields")
            data = text.encode()
            raw = np.frombuffer(data + bytes(SPAN - 1), "u1")
            starts = np.flatnonzero((raw[: len(data)] & 192) != 128)
            octets = np.lib.stride_tricks.sliding_window_view(raw, SPAN)[starts]
            values.append(octets.view(">u8").reshape(-1))
            lengths.append(len(data) - starts)
            which.append(np.full(len(starts), index, np.int32))
    return np.concatenate(values), np.concatenate(lengths), np.concatenate(which)


@lru_cache(maxsize=1)
def compiled(words):
    return Spelling.compile(words)
