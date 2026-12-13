"""Read all historical alternatives with a single optical feature vector.

Variant counts are conditional proportions within a character. The last
directions represent print-only candidates and can absorb probability but
never point to an article. No image, title or character labels are required.
"""

from __future__ import annotations

from dataclasses import dataclass
import struct

import numpy as np

from .stream_open_sign import DIM, CODE_BYTES, SCALE, decode, pack, unit

HEADER = struct.Struct("<8sIII")
MAGIC = b"EQVVAR01"
MAX = 3_500_000


def angular8(values):
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != DIM or not np.isfinite(a).all():
        raise ValueError("Expected finite visual directions")
    scale = np.abs(a).max(axis=1, keepdims=True)
    if np.any(scale == 0):
        raise ValueError("A direction cannot be blank")
    return np.rint(127 * (a / scale)).astype(np.int8)


def average(z):
    v = z.sum(0, dtype=np.float64)
    length = np.linalg.norm(v)
    return v / length if length else z[0].copy()


def cluster(x, k):
    """Spherical Lloyd steps, ordered ties, and fallbacks for cancelling strokes."""
    if not 1 <= k <= 4 or x.ndim != 2 or x.shape[1] != DIM or not len(x):
        raise ValueError("One to four centres and some examples required")
    z = unit(x).astype(np.float64)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    first = average(z)
    if k == 1 or len(z) == 1:
        return first[None], np.array([len(z)])
    centers = [first]
    similarity = z @ first
    while len(centers) < min(k, len(z)):
        index = int(np.argmin(similarity))
        if similarity[index] >= 1 - 1e-14:
            break
        centers.append(z[index])
        similarity = np.maximum(similarity, z @ z[index])
    centers = np.array(centers)
    for step in range(8):
        assigned = np.argmax(z @ centers.T, axis=1)
        live, count = np.unique(assigned, return_counts=True)
        centers = np.stack([average(z[assigned == i]) for i in live])
    return centers, count


def encode(keys, offsets, training, print_only, k):
    """Store one byte per family, two per count and three bits per centre coordinate."""
    n = len(training)
    if (
        n < 2
        or len(offsets) != n + 1
        or offsets[0] != 0
        or offsets[-1] != len(keys)
        or (np.diff(offsets) < 1).any()
    ):
        raise ValueError("Family addresses must include every observation exactly once")
    if (np.diff(offsets) > 65535).any():
        raise ValueError("Too many examples in a family")
    centers = []
    counts = []
    sizes = bytearray()
    for a, b in zip(offsets[:-1], offsets[1:], strict=True):
        c, m = cluster(keys[a:b], k)
        centers.extend(c)
        counts.extend(m)
        sizes.append(len(c))
    primary = angular8(training)
    extra = angular8(print_only)
    compressed = pack(np.asarray(centers, dtype=np.float32))
    data = b"".join(
        (
            HEADER.pack(MAGIC, n, len(extra), len(counts)),
            bytes(sizes),
            np.asarray(counts, dtype="<u2").tobytes(),
            compressed.tobytes(),
            primary.tobytes(),
            extra.tobytes(),
        )
    )
    if len(data) > MAX:
        raise ValueError("Visual catalogue exceeds its budget")
    return data


@dataclass(frozen=True)
class Choice:
    mode: str
    classifier: float

    def __post_init__(self):
        if self.mode not in ("one", "many") or not 0 <= self.classifier <= 1:
            raise ValueError("Unknown score")


@dataclass(frozen=True)
class Confidence:
    scale: float
    printed: bool
    absent: float | None
    threshold: float | None = None

    def __post_init__(self):
        if not (
            1 <= self.scale <= 64
            and isinstance(self.printed, bool)
            and (self.absent is None or -1 <= self.absent <= 1)
            and (self.threshold is None or 0 <= self.threshold <= 1)
        ):
            raise ValueError("Invalid confidence rule")


def variant_scores(z, centres, weight, first):
    # Exponents stay in [-36,36]. Each contiguous block has unit total weight.
    values = np.exp((z @ centres.T) * SCALE)
    values *= weight[None, :]
    return np.log(np.add.reduceat(values, first, axis=1)) / SCALE


def combine(proxies, empirical, amount):
    return amount * proxies + (1 - amount) * empirical


def summary(scores):
    rows = np.arange(len(scores))
    argmax = np.argmax(scores, axis=1)
    best = scores[rows, argmax]
    alt = np.partition(scores, -2, axis=1)[:, -2]
    return argmax, best, alt


def denominator(scores, others, best, scale):
    inside = np.exp((scores - best[:, None]) * scale).sum(1)
    outside = np.exp((others - best[:, None]) * scale).sum(1)
    return inside, outside


def coverage(known, other, best, size, historical, rule):
    total = known
    if rule.printed:
        total = total + other
    if rule.absent is not None:
        total = total + size * np.exp(rule.scale * (rule.absent - best))
    return historical / total


class Inventory:
    def __init__(self, raw):
        if not isinstance(raw, bytes) or not HEADER.size <= len(raw) <= MAX:
            raise ValueError("Expected an encoded visual inventory")
        magic, n, m, k = HEADER.unpack_from(raw)
        required = HEADER.size + n + k * (2 + CODE_BYTES) + (n + m) * DIM
        if magic != MAGIC or not (n >= 2 and n <= k <= 4 * n) or len(raw) != required:
            raise ValueError("Unknown or truncated visual inventory")
        cursor = HEADER.size
        sizes = np.frombuffer(raw, np.uint8, n, offset=cursor)
        if sizes.min() < 1 or sizes.max() > 4 or int(sizes.sum()) != k:
            raise ValueError("Wrong variant boundaries")
        self.first = np.r_[0, sizes[:-1].cumsum(dtype=np.int64)]
        cursor += n
        counts = np.frombuffer(raw, "<u2", k, offset=cursor).astype(np.float64)
        if np.any(counts == 0):
            raise ValueError("Unrepresented variant")
        self.weight = counts / np.repeat(np.add.reduceat(counts, self.first), sizes)
        cursor += 2 * k
        self.centres = decode(raw[cursor : cursor + k * CODE_BYTES]).astype(np.float64)
        cursor += k * CODE_BYTES
        codes = np.frombuffer(raw, np.int8, offset=cursor).reshape(n + m, DIM)
        if np.any(np.max(np.abs(codes.astype(np.int16)), axis=1) != 127):
            raise ValueError("Corrupt classifier code")
        self.keys = unit(codes).astype(np.float64)
        self.n = n
        self.count = k
        self.size = len(raw)
        self.loaded_bytes = sum(v.nbytes for v in (self.centres, self.first, self.weight, self.keys))

    def parts(self, features):
        z = unit(features).astype(np.float64)
        if z.ndim != 2 or z.shape[1] != DIM:
            raise ValueError("Expected visual features")
        direct = z @ self.keys.T
        variants = variant_scores(z, self.centres, self.weight, self.first)
        return direct[:, : self.n], variants, direct[:, self.n :]

    def predict(self, features, historical, amount, rule):
        q = np.asarray(historical, dtype=np.float64)
        if q.shape != (len(features),) or not np.all((q >= 0) & (q <= 1)) or not 0 <= amount <= 1:
            raise ValueError("Bad input scores")
        direct, variants, other = self.parts(features)
        values = combine(direct, variants, amount)
        slot, best, second = summary(values)
        inside, outside = denominator(values, other, best, rule.scale)
        p = coverage(inside, outside, best, self.n, q, rule)
        return slot, best, second, p
