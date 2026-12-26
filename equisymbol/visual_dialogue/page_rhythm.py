"""A trained, reversible spacing decision from scan lines alone.

The detector may use a thresholded image. Only the original RGB bytes may
enter the reading view. A negative choice returns the identical image object.
"""

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
import json

import numpy as np
from PIL import Image

from . import page_phase

MAX = 16_000_000
# log pitch ratio, sparsity differences and transposition-invariant pairs
SIZE = 40


def gaps(active):
    """Maximal runs between bands, excluding exterior white margins."""
    before = np.flatnonzero(active)
    if not len(before):
        return ()
    splits = np.flatnonzero(np.diff(before) > 1)
    return tuple((int(before[i] + 1), int(before[i + 1])) for i in splits)


def axis(ink):
    """Look for regularly spaced gaps and a ragged edge transverse to them."""
    occupancy = ink.mean(1)
    live = np.flatnonzero(occupancy)
    if not len(live):
        return np.zeros(18, dtype=np.float64)
    left, r = live[0], live[-1] + 1
    trace = occupancy[left:r]
    n = len(trace)
    blank = trace == 0
    # Fractions of line length inked and of width left unused.
    region = ink[left:r][~blank]
    start = np.argmax(region, axis=1) / ink.shape[1]
    end = np.argmax(region[:, ::-1], axis=1) / ink.shape[1]
    # Fourfold padding approximates physical spatial frequencies on uneven crops.
    bins = np.arange(1, 2 * n + 1)
    valid = (bins >= 8) & (bins * 12 <= 4 * n) & (bins * 96 >= 4 * n)
    freq = bins[valid]
    features = [
        float(blank.mean()),
        float((trace <= trace.mean() * 0.12).mean()),
        trace.std() / max(trace.mean(), 1e-8),
        float(trace.max()),
        start.std(),
        end.std(),
        start.mean(),
        end.mean(),
    ]
    for v in (trace, blank.astype("float64")):
        power = np.abs(np.fft.rfft(v - v.mean(), n=4 * n)[1:][valid]) ** 2
        if not len(freq) or power.sum() < 1e-16:
            features.extend((0.0, 0.0, 0.0, 0.0, 0.0))
            continue
        best = int(power.argmax())
        f = float(freq[best])
        # Coherent amplitude, local power and spectral concentration.
        peak = power[best] ** 0.5 / max(v.sum(), 1e-12)
        main = power[abs(freq - f) <= 2].sum() / power.sum()
        entropy = (power**2).sum() / power.sum() ** 2
        pitch = 4 * n / f
        phase = (f / 4) % 1
        features.extend((peak, main, entropy, pitch, min(phase, 1 - phase)))
    return np.array(features, dtype=np.float64)


def analyse(image):
    if (
        not isinstance(image, Image.Image)
        or image.mode != "RGB"
        or min(image.size) < 1
        or image.width * image.height > MAX
        or max(image.size) > 16384
    ):
        raise ValueError("Use a light RGB print of at most 16 megapixels")
    mask = np.asarray(image.convert("L")) < 144
    y, x = axis(mask), axis(mask.T)

    def ratio(a, b):
        return min(a, b) / max(a, b, 1e-12)

    cross = [
        ratio(x[11], y[11]),
        ratio(x[16], y[16]),
        ratio(x[0], y[0]),
        np.sqrt(x[8] * y[8]),
    ]
    return np.concatenate((x, y, cross)), gaps(mask.any(axis=1))


def spread(image, corridors):
    if len(corridors) < 2:
        return image, None
    # On a light but nonwhite background *adding* rows is always invertible.
    # Preserve even very faint grey strokes and JPEG noise.
    width, height = image.size
    cuts = [(left + r) // 2 for left, r in corridors if r - left >= 3]
    if len(cuts) < 2:
        return image, None
    delta = int(np.clip(np.rint(np.median(np.diff(cuts)) / 4), 2, 32))
    h = height + len(cuts) * delta
    if h * width > MAX or h > 16384:
        return image, None
    steps = np.zeros(height, dtype=np.int64)
    steps[cuts] = delta
    new_rows = np.arange(height) + np.cumsum(steps)
    source = np.asarray(image)
    out = np.empty((h, width, 3), dtype=np.uint8)
    out[new_rows] = source
    for y in cuts:
        i = new_rows[y]
        # Inherit the paper colour at the break, never clone text.
        out[i - delta : i] = np.median(source[y], axis=0).astype(np.uint8)
    result = Image.fromarray(out)
    projection = page_phase.Projection(
        width,
        height,
        tuple((i, i) for i in range(width)),
        tuple(enumerate(new_rows.tolist())),
        result.size,
        page_phase._sha(image),
        page_phase._sha(result),
    )
    return result, projection


def change(image, corridors):
    if sum(r - left >= 3 for left, r in corridors) < 2:
        return image, None, "unchanged"
    # Flow erases only completely white columns. A shaded photograph may have
    # no such columns. Distinguish the two cases before moving a single line.
    raw = np.asarray(image)
    paper = (raw == 255).all(axis=2)
    if (
        paper.mean() >= 0.45
        and sum(3 <= b - a < 32 for a, b in gaps(~paper.all(1))) >= 2
    ):
        changed, inverse = page_phase.project(image, "flow")
        mode = "flow"
    else:
        changed, inverse = spread(image, corridors)
        mode = "added" if inverse else "unchanged"
    if changed.width * changed.height > MAX or max(changed.size) > 16384:
        return image, None, "unchanged"
    if inverse is not None and inverse.recover(changed).tobytes() != image.tobytes():
        raise ArithmeticError("Reconstruction failed")
    return changed, inverse, mode


@dataclass(frozen=True)
class Model:
    centre: tuple[float, ...]
    scale: tuple[float, ...]
    weight: tuple[float, ...]
    intercept: float

    def __post_init__(self):
        for v in (self.centre, self.scale, self.weight):
            if len(v) != SIZE or not all(isfinite(x) for x in v):
                raise ValueError("Expected finite coefficients")
        if min(self.scale) <= 0 or not isfinite(self.intercept):
            raise ValueError("Invalid normalisation")

    @classmethod
    def load(cls, path, expected):
        state = Path(path).read_bytes()
        if sha256(state).hexdigest() != expected:
            raise ValueError("Wrong layout state")
        d = json.loads(state)
        return cls(
            *(tuple(d[k]) for k in ("centre", "scale", "weight")), d["intercept"]
        )

    def score(self, features):
        x = np.asarray(features, dtype="float64")
        if x.shape != (SIZE,) or not np.isfinite(x).all():
            raise ValueError("Wrong visual features")
        return float(((x - self.centre) / self.scale) @ self.weight + self.intercept)

    def read(self, image):
        features, corridors = analyse(image)
        logit = self.score(features)
        photo, inverse, mode = (
            change(image, corridors) if logit > 0 else (image, None, "unchanged")
        )
        return (
            photo,
            inverse,
            dict(
                margin=logit,
                positive=logit > 0,
                view=mode,
                original=list(image.size),
                size=list(photo.size),
            ),
        )
