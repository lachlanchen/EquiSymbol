"""Choose one illustrated editor from an ordered sequence of original pictures."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from zlib import crc32
import numpy as np

from .stream_folio import Folio

DIM = 16384
ARMS = ("picture", "field", "illustrated")
ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = Path("evidence/stream-v1/excerpts/dispatch/fit.json")
RULE = "e515e07559c1b44be551591fc0d633b527db0aa2c5e69c5aa8c39728e48c2d4c"
START = sha256(b"start:dispatch/1").digest()
END = sha256(b"end:dispatch/1").digest()


@lru_cache(maxsize=32768)
def coordinate(group):
    n = crc32(b"".join(group))
    return n & (DIM - 1), 1 if (n & DIM) == 0 else -1


def sketch(keys):
    """Nonzero signed counts and a unit-norm scaling. Last coordinate is the bias."""
    sequence = (START, *keys, END)
    counts = {}
    for length in range(1, 5):
        for i in range(len(sequence) - length + 1):
            f, delta = coordinate(sequence[i : i + length])
            counts[f] = counts.get(f, 0) + delta
    return [(i, k) for i, k in sorted(counts.items()) if k]


def row(keys):
    hist = sketch(keys)
    factor = max(1, sum(v * v for _, v in hist)) ** -0.5
    return [*[(k, n * factor) for k, n in hist], (DIM, 1.0)]


def cells(source):
    if not isinstance(source, Folio) or not 0 < len(source) <= 1024:
        raise ValueError("Expected a nonempty visual question of at most 1024 glyphs")
    return tuple(bytes.fromhex(c.digest) for c in source.cells)


@dataclass(frozen=True)
class Choice:
    arm: str
    probabilities: tuple[float, ...]
    visual: str

    def report(self):
        return dict(
            selected=self.arm,
            source=self.visual,
            probabilities=dict(zip(ARMS, self.probabilities, strict=True)),
        )


class Gate:
    def __init__(self, weights):
        if (
            weights.shape != (DIM + 1, len(ARMS))
            or weights.dtype != np.float32
            or not np.isfinite(weights).all()
        ):
            raise ValueError("Malformed editor gate")
        self.weights = weights.copy()
        self.weights.flags.writeable = False

    @classmethod
    def load(cls, pin, root=ROOT):
        def path(rel, digest):
            f = (Path(root) / rel).resolve()
            if (
                not f.is_relative_to(Path(root).resolve())
                or sha256(f.read_bytes()).hexdigest() != digest
            ):
                raise ValueError("Question gate requires the authenticated release")
            return f

        rec = json.loads(path(ARTIFACT, pin).read_bytes())
        if (
            rec["rule"] != RULE
            or tuple(rec["routes"]) != ARMS
            or rec["shape"] != [DIM + 1, 3]
            or rec["bindings"]["radial/stream_dispatch.py"]
            != sha256(Path(__file__).read_bytes()).hexdigest()
        ):
            raise ValueError("Incorrect route features")
        return cls(np.load(path(rec["file"], rec["digest"]), allow_pickle=False))

    def score(self, source):
        bins, values = zip(*row(cells(source)), strict=True)
        # Promote before accumulation. Fixed bin order and earliest maximum.
        out = (self.weights[list(bins)] * np.array(values, dtype=np.float64)[:, None]).sum(0)
        p = np.exp(out - out.max())
        p /= p.sum()
        return Choice(ARMS[int(out.argmax())], tuple(map(float, p)), source.fingerprint)
