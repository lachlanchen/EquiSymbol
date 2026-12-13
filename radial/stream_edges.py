"""Independent balanced factors for the two coordinates of a visual quotation."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .stream_factor_code import spectrum

STARTS, LENGTHS = 1024, 128
WIRE_BYTES = (STARTS + LENGTHS) // 4


def _integer(x):
    return isinstance(x, int) and not isinstance(x, bool)


def signs(size, row):
    if not _integer(row) or not 0 <= row < size:
        raise ValueError("Invalid Walsh row")
    return np.fromiter(((row & i).bit_count() & 1 for i in range(size)), np.uint8, count=size)


def balanced(bits):
    return np.stack((bits, 1 - bits), axis=-1).reshape(-1)


def restore(bits, size):
    rows = bits.astype("i4").reshape(size, 2)
    score = spectrum(2 * (rows[:, 1] - rows[:, 0]))
    i = int(score.argmax())
    changed = (2 * size - int(score[i])) // 2
    if 2 * changed >= size:
        raise ValueError("Corrupt interval factor")
    return i, changed


@dataclass(frozen=True)
class Edges:
    left: int
    length: int

    def __post_init__(self):
        if (
            not _integer(self.left)
            or not _integer(self.length)
            or self.left < 0
            or not 1 <= self.length <= LENGTHS
            or self.left + self.length > STARTS
        ):
            raise ValueError("Out of bounds interval")

    def subset(self, page, limit=96):
        if self.length > limit or self.left + self.length > len(page):
            raise ValueError("Span unavailable on this source")
        return page.take(range(self.left, self.left + self.length))

    def pack(self):
        a, b = balanced(signs(STARTS, self.left)), balanced(signs(LENGTHS, self.length - 1))
        return np.packbits(np.concatenate((a, b))).tobytes()

    def expanded(self):
        return balanced(np.bitwise_xor.outer(signs(STARTS, self.left), signs(LENGTHS, self.length - 1)))

    @classmethod
    def receive(cls, packet):
        if not isinstance(packet, bytes) or len(packet) != WIRE_BYTES:
            raise ValueError("Malformed interval packet")
        bits = np.unpackbits(np.frombuffer(packet, np.uint8))
        i, da = restore(bits[: 2 * STARTS], STARTS)
        j, db = restore(bits[2 * STARTS :], LENGTHS)
        return cls(i, j + 1), (da, db)
