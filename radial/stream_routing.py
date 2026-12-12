"""First decide whether a scan is an upright dictionary plate in any orientation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from .stream_folio import size_ok, Folio
from .stream_plate import PageReader, capture

SIDE = 192
WIDTH = 16 * 16 * 3 + 48 * 4 + 2


def preview(image):
    if not isinstance(image, Image.Image) or not size_ok(*image.size):
        raise ValueError("Expected bounded input")
    if "A" in image.getbands() or image.mode == "P":
        image = Image.alpha_composite(
            Image.new("RGBA", image.size, (255, 255, 255, 255)), image.convert("RGBA")
        )
    g = cv2.resize(np.asarray(image.convert("L")), (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    lo, mid, hi = np.percentile(g, [0.2, 50, 99.8])
    if hi - lo < 8:
        lo, hi = g.min().item(), g.max().item()
    ink = np.clip((g.astype("f4") - float(lo)) / max(float(hi - lo), 12.0), 0, 1)
    if hi - lo < 6:
        ink.fill(0)
    elif mid > (lo + hi) / 2:
        ink = 1 - ink
    ratio = np.clip(np.log(image.width / image.height), -1.6, 1.6)
    return ink, float(ratio)


def summary(g, ratio):
    def pool(s):
        return cv2.resize(np.asarray(s, "f4"), (16, 16), interpolation=cv2.INTER_AREA).ravel()

    def profile(axis):
        row = g.mean(axis).reshape((48, -1))
        return (row.mean(1), row.max(1))

    dx = np.abs(g[:, 1:] - g[:, :-1])
    dy = np.abs(g[1:] - g[:-1])
    return np.concatenate((pool(g), pool(dx), pool(dy), *profile(0), *profile(1), [ratio, 1.0]))


def views(plane, ratio):
    return np.stack(
        [summary(np.ascontiguousarray(np.rot90(plane, j)), ratio * (-1) ** j) for j in range(4)]
    )


def orient(image, turns):
    if type(turns) is not int or not 0 <= turns < 4:
        raise ValueError("Unknown page rotation")
    if turns == 0:
        return image
    return image.transpose(
        (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)[turns - 1]
    )


@dataclass(frozen=True)
class Vote:
    scores: tuple[float, ...]
    turns: int
    accepted: bool

    @property
    def strength(self):
        return self.scores[self.turns]


@dataclass(frozen=True)
class SpecimenPage:
    vote: Vote
    plane: Image.Image
    items: tuple
    cells: Folio

    @property
    def active(self):
        return self.vote.accepted and len(self.items) >= 2


class PageGate:
    def __init__(self, w, threshold):
        self.w = np.asarray(w, dtype=np.float64)
        self.threshold = float(threshold)
        if self.w.shape != (WIDTH,) or not np.isfinite(self.w).all() or not 0 < self.threshold < 1:
            raise ValueError("Invalid routing model")

    @classmethod
    def load(cls, path, expected):
        raw = Path(path).read_bytes()
        if not expected or hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Unverified routing model")
        with np.load(BytesIO(raw), allow_pickle=False) as z:
            return cls(z["weights"], float(z["threshold"]))

    def __call__(self, image):
        pred = views(*preview(image)) @ self.w
        probs = 1 / (1 + np.exp(np.clip(-pred, -700.0, 700.0)))
        which = int(np.argmax(pred))
        return Vote(tuple(map(float, probs)), which, bool(probs[which] >= self.threshold))


class BookReader:
    """A rejected photograph goes on to another visual reader without loss."""

    def __init__(self, gate: PageGate, detector: PageReader):
        self.gate = gate
        self.detector = detector

    def read(self, image):
        vote = self.gate(image)
        work = orient(image, vote.turns) if vote.accepted else image
        rows = self.detector.read(work) if vote.accepted else ()
        cells = capture(work, rows)
        return SpecimenPage(vote, work, rows, cells)

    def __call__(self, image):
        page = self.read(image)
        return page if page.active else None
