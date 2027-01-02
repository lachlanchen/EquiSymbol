"""Compare positions using one weighted sum over the attention heads."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import numpy as np


FITTED = ("before", "after", "change", "pair")
ALL = ("local",) + FITTED


def contrasts(heads, method):
    v = heads.astype(np.float64, copy=False)
    if method == "before":
        return v[0]
    if method == "after":
        return v[1]
    if method in ("change", "pair"):
        return v[1] - v[0]
    raise ValueError("Unknown comparison")


@dataclass(frozen=True)
class Measure:
    kind: str
    weight: np.ndarray
    scale: np.ndarray

    def __post_init__(self):
        if (
            self.kind not in FITTED
            or self.weight.ndim != 1
            or self.weight.shape != self.scale.shape
            or not len(self.weight)
        ):
            raise ValueError("Unexpected readout")
        if not (
            np.isfinite(self.weight).all()
            and np.isfinite(self.scale).all()
            and (self.scale >= 0.1).all()
        ):
            raise ValueError("Invalid readout")

    def save(self, f):
        np.savez(
            f,
            weight=np.asarray(self.weight, "<f8"),
            scale=np.asarray(self.scale, "<f8"),
        )

    @classmethod
    def load(cls, kind, path, digest):
        data = Path(path).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError("Changed reading weights")
        with np.load(BytesIO(data), allow_pickle=False) as f:
            return cls(kind, f["weight"], f["scale"])

    def scores(self, sample):
        raw = contrasts(sample.heads, self.kind)
        return ((raw - raw.mean(0)) / self.scale) @ self.weight


def choice(logits):
    if logits.ndim != 1 or not len(logits) or not np.isfinite(logits).all():
        raise ValueError("Expected at least one score")
    best = int(np.argmax(logits))
    order = np.sort(logits)
    return dict(
        index=best,
        values=logits.tolist(),
        probability=1.0 / float(np.exp(logits - logits[best]).sum()),
        margin=float(order[-1] - order[-2]) if len(logits) >= 2 else None,
    )


def return_glyph(source, positions, pick):
    from equisymbol.paired_stream import PairedStrip

    x = positions[pick]
    fragment = source.select(x, x + 1)
    if fragment.original != fragment.reading:
        raise ValueError("Expected a complete illustration")
    packet = fragment.eqr
    if PairedStrip.loads(packet) != fragment:
        raise ValueError("Changed picture")
    return packet
