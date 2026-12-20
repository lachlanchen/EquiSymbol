"""Read a focused, originally anonymous patch against printed headword shapes.

The compact thumbnails nominate candidates. Only full-size evidence with a
margin can supply a name. No OCR of surrounding words or answer rows.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256

import cv2
import numpy as np
from PIL import Image, ImageOps
from . import ink

W, H = 28, 36
PAD = 7
MIN_SCORE = 0.82
MIN_GAP = 0.017
TRIALS = (-4, -2, 0, 2, 4)


def grey(image):
    if image.mode == "RGBA":
        bg = Image.new("RGB", image.size, "white")
        bg.paste(image, mask=image.getchannel("A"))
        image = bg
    return image.convert("L")


def patch(image, x, y, margin=0):
    w, h = W // 2 + margin, H // 2 + margin
    image = grey(image)
    x, y = round(x), round(y)
    if x < w or y < h or x + w > image.width or y + h > image.height:
        if not (-4 <= x < image.width + 4 and -4 <= y < image.height + 4):
            raise ValueError("Point outside photograph")
        image = ImageOps.expand(image, border=w + h, fill=255)
        x += w + h
        y += w + h
    return 255 - np.asarray(image.crop((x - w, y - h, x + w, y + h)))


def thumbnail(x):
    return cv2.resize(x, (10, 12), interpolation=cv2.INTER_AREA).reshape(-1)


def features(x):
    x = x.astype(np.float32)
    x -= x.mean(1, keepdims=True)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1)


def printed(names):
    """Enumerate shapes from the font, independently of which questions are asked."""
    for name in names:
        seen = set()
        for serif in (False, True):
            try:
                g = ink.letter(name, serif)
            except ValueError:
                continue
            a = patch(g.original(), g.width / 2, g.height / 2)
            if int(a.max()) and a.tobytes() not in seen:
                seen.add(a.tobytes())
                yield name, serif, a


@dataclass(frozen=True)
class Reading:
    title: str | None
    score: float
    runner_up: float
    serif: bool
    x: int
    y: int
    nominees: int


@dataclass(frozen=True)
class Alphabet:
    names: tuple
    face: np.ndarray
    shapes: np.ndarray
    keys: np.ndarray
    aliases: frozenset

    @classmethod
    def make(cls, names, face, shapes):
        if (
            len(names) < 2
            or shapes.shape != (len(names), H, W)
            or shapes.dtype != np.uint8
            or face.shape != (len(names),)
            or face.dtype != np.bool_
            or not all(len(n) == 1 for n in names)
        ):
            raise ValueError("Invalid optical alphabet")
        counts = {}
        collisions = set()
        for i, (c, t) in enumerate(zip(names, shapes, strict=True)):
            digest = sha256(t).digest()
            j = counts.setdefault(digest, i)
            if names[j] != c:
                collisions.update([i, j])
        keys = features(np.stack([thumbnail(t) for t in shapes]))
        return cls(tuple(names), face, shapes, keys, frozenset(collisions))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as ar:
            return cls.make(
                tuple(map(chr, ar["names"].tolist())), ar["face"], ar["shapes"]
            )

    def shortlist(self, view):
        small = features(
            np.stack(
                [
                    thumbnail(view[PAD + y : PAD + y + H, PAD + x : PAD + x + W])
                    for y in TRIALS
                    for x in TRIALS
                ]
            )
        )
        scores = self.keys @ small.T
        # Allow each displacement to nominate its own near neighbours.
        k = min(5, len(self.names))
        return np.unique(np.argpartition(scores, -k, axis=0)[-k:])

    def read(self, image, x, y):
        u, v = round(x), round(y)
        view = patch(image, u, v, PAD)
        if view.max() < 48:
            return Reading(None, 0.0, 0.0, False, u, v, 0)
        inds = self.shortlist(view)
        candidates = {}
        for i in inds:
            score = cv2.matchTemplate(view, self.shapes[i], cv2.TM_CCOEFF_NORMED)
            _, best, _, (a, b) = cv2.minMaxLoc(score)
            # Only distinct names compete. Multiple styles of a letter can agree.
            name = self.names[i]
            info = (-float(best), int(i), int(a), int(b))
            if name not in candidates or info < candidates[name]:
                candidates[name] = info
        (_, i, a, b), name = min((rec, n) for n, rec in candidates.items())
        best = -candidates[name][0]
        second = max((-r[0] for n, r in candidates.items() if n != name), default=0.0)
        accept = (
            i not in self.aliases and best >= MIN_SCORE and best - second >= MIN_GAP
        )
        return Reading(
            name if accept else None,
            best,
            second,
            bool(self.face[i]),
            u + a - PAD,
            v + b - PAD,
            len(inds),
        )
