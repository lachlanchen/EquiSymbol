"""A two-axis image layer with an exactly reversible reading view.

The two projected scores are respectively even and odd under a transpose.
Only positive evidence on both authorizes the spacing transform. No textual
interface or knowledge of the page's language is needed at this boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import io
from pathlib import Path

import numpy as np
from PIL import Image

from . import page_rhythm as layout

SIZE = 44
SIZES = (2 * SIZE, 48, 24, 2)


def _distribution(sequence):
    if not len(sequence):
        return (0.0, 0.0, 0.0, 0.0)
    x = np.asarray(sequence, np.float64)
    a, b, c = np.quantile(x, [0.25, 0.5, 0.75])
    return (float(a), float(b), float(c), float(np.mean(np.abs(x - b)) / (1 + b)))


def _axis(bitmap):
    a = np.ascontiguousarray(bitmap, dtype=bool)
    live = a.any(1)
    if not live.any():
        return np.zeros(SIZE, dtype=np.float64)
    l, r = np.flatnonzero(live)[[0, -1]]
    b = a[l : r + 1]
    live = live[l : r + 1]
    old = layout.axis(a)
    # Intersections of whitespace corridors with a line perpendicular to them.
    runs = np.diff(np.r_[0, np.flatnonzero(live[1:] != live[:-1]) + 1, len(live)])
    heights, spaces = runs[::2], runs[1::2]
    pitch = heights[:-1] + spaces
    # Component widths in the projection can include punctuation and drop caps.
    # Measure a recurrence independent of a single exceptionally high line.
    s = b.mean(1)
    mean = s.mean()
    v = s - mean
    corr = np.fft.irfft(abs(np.fft.rfft(v, n=2 * len(s))) ** 2, n=2 * len(s))
    corr = corr[: len(s)] / max(1e-12, corr[0])
    lags = corr[12 : min(97, len(s) // 2 + 1)]
    peak = int(np.argmax(lags)) + 12 if len(lags) else 0
    marks = int(b.sum())
    first = b[live].argmax(1)
    last = b.shape[1] - 1 - b[live, ::-1].argmax(1)
    extra = [
        mean,
        marks / max(1, np.sum(last - first + 1)),
        np.count_nonzero(b[1:] != b[:-1]) / marks,
        np.count_nonzero(b[:, 1:] != b[:, :-1]) / marks,
        (np.mean(first) - np.mean(b.shape[1] - 1 - last)) / b.shape[1],
        np.mean((last - first + 1) / b.shape[1]),
        sum(k >= 3 for k in spaces) / len(heights),
        np.mean(spaces / pitch) if len(pitch) else 0.0,
        np.mean(np.abs(np.diff(first))) / b.shape[1] if len(first) > 1 else 0.0,
        np.mean(np.abs(np.diff(last))) / b.shape[1] if len(last) > 1 else 0.0,
        peak,
        corr[peak] if peak else 0.0,
        corr[peak // 2] if peak else 0.0,
        corr[2 * peak] if peak and 2 * peak < len(s) else 0.0,
        *_distribution(heights),
        *_distribution(spaces),
        *_distribution(pitch),
    ]
    x = np.concatenate((old, np.asarray(extra)))
    if x.shape != (SIZE,) or not np.isfinite(x).all():
        raise ArithmeticError("Invalid optical observation")
    return x


def supported(image):
    return (
        isinstance(image, Image.Image)
        and image.mode == "RGB"
        and 1 <= min(image.size)
        and max(image.size) <= 16384
        and image.width * image.height <= layout.MAX
    )


def features(image):
    if not supported(image):
        raise ValueError("Use an RGB print within the 16 megapixel limit")
    mask = np.asarray(image.convert("L")) < 144
    return np.stack((_axis(mask), _axis(mask.T))), layout.gaps(mask.any(axis=1))


def decision(pair):
    z = np.asarray(pair, dtype=np.float64)
    if z.shape != (2, 2) or not np.isfinite(z).all():
        raise ValueError("Two pairs of finite scores required")
    return float((z[0, 0] + z[1, 0]) * 0.5), float((z[0, 1] - z[1, 1]) * 0.5)


@dataclass(frozen=True)
class Model:
    centre: np.ndarray
    scale: np.ndarray
    layers: tuple

    def __post_init__(self):
        sizes = (
            SIZE,
            SIZE,
            *(x for j in range(3) for x in ((SIZES[j + 1], SIZES[j]), (SIZES[j + 1],))),
        )
        for f, shape in zip(
            (self.centre, self.scale, *self.layers), sizes, strict=True
        ):
            want = (shape,) if isinstance(shape, int) else shape
            if f.shape != want or f.dtype != np.float64 or not np.isfinite(f).all():
                raise ValueError("Expected the complete finite optical state")
            f.flags.writeable = False
        if np.min(self.scale) < 1e-4:
            raise ValueError("Degenerate coordinates")

    @classmethod
    def load(cls, path, expected):
        raw = Path(path).read_bytes()
        if not expected or sha256(raw).hexdigest() != expected:
            raise ValueError("Different optical state")
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            if set(f.files) != {"centre", "scale", *("v" + str(i) for i in range(6))}:
                raise ValueError("Unexpected parameter set")
            return cls(
                f["centre"], f["scale"], tuple(f["v" + str(i)] for i in range(6))
            )

    def predict(self, observations):
        x = np.asarray(observations, dtype=np.float64)
        if x.shape != (2, SIZE) or not np.isfinite(x).all():
            raise ValueError("Both axes required")
        v = np.clip((x - self.centre) / self.scale, -6.0, 6.0)

        def directed(values):
            # Always multiply one contiguous vector, even if the other order
            # has the same score to the precision of the printed output.
            h = np.ascontiguousarray(values).reshape(-1)
            for a, b in zip(self.layers[::2], self.layers[1::2], strict=True):
                h = np.tanh(a @ h + b)
            return h

        return decision((directed(v), directed(v[::-1])))

    def read(self, image):
        x, holes = features(image)
        paper, order = self.predict(x)
        margin = min(paper, order)
        view, back, mode = (
            layout.change(image, holes) if margin > 0 else (image, None, "unchanged")
        )
        return (
            view,
            back,
            dict(
                network="ordered-axes",
                paper=paper,
                direction=order,
                margin=margin,
                positive=margin > 0,
                view=mode,
                original=list(image.size),
                size=list(view.size),
            ),
        )
