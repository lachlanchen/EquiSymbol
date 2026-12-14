"""Count ink crossings in a full image before accepting it as one sign.

A single negative test preserves the full camera path for typographic pages.
The gate never supplies character values to the visual stream.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import cv2
import numpy as np
from PIL import Image

from .glyph_input import GlyphInput
from .stream_folio import Glyph, Folio
from .stream_one_sign import AutoInput, Sensor, original


def tail(counts):
    """Integer ceiling of the mean of the largest eighth, including ties by rank."""
    v = np.asarray(counts)
    if v.ndim != 1 or not v.size or v.dtype.kind not in "ui" or v.min() < 0:
        raise ValueError("Use a nonempty scan count vector")
    k = (len(v) + 7) // 8
    s = int(np.partition(v, len(v) - k)[-k:].sum(dtype=np.int64))
    return (s + k - 1) // k


def ink_extent(mask):
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or not mask.size:
        raise ValueError("Expected a binary image")
    return max(
        tail(np.count_nonzero(mask[:, 1:] != mask[:, :-1], axis=1)),
        tail(np.count_nonzero(mask[1:] != mask[:-1], axis=0)),
    )


def crossings(gray):
    if not isinstance(gray, np.ndarray) or gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size:
        raise ValueError("Use original 8-bit grayscale samples")
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return ink_extent(binary)


def count_image(im):
    if im.mode != "RGBA":
        raise ValueError("Expected an oriented RGBA image")
    gray = Image.new("L", im.size, 255)
    gray.paste(im.convert("L"), mask=im.getchannel("A"))
    return crossings(np.asarray(gray))


def ranked(scores):
    """The inclusive calibration limit for 99.5% nominal single-sign coverage."""
    x = np.asarray(scores)
    if x.ndim != 1 or not x.size or x.dtype.kind not in "ui" or x.min() < 0:
        raise ValueError("Use nonnegative integer measurements")
    rank = min(len(x), (199 * (len(x) + 1) + 199) // 200)
    return int(np.partition(x, rank - 1)[rank - 1])


@dataclass(frozen=True)
class Choice:
    score: float
    proposed: bool
    crossings: int | None
    kept: bool


def decide(eye: Sensor, limit: int, im: Image.Image) -> Choice:
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
        raise ValueError("Expected an integer calibration limit")
    p = eye.probability(im)
    if p <= eye.threshold:
        return Choice(p, False, None, False)
    n = count_image(im)
    return Choice(p, True, n, n <= limit)


class Capture(AutoInput):
    def __init__(self, sensor, limit, **options):
        super().__init__(sensor, **options)
        self.limit = limit

    def part(self, value):
        if not isinstance(value, bytes):
            return super().part(value)
        im = original(value)
        choice = decide(self.sensor, self.limit, im)
        if choice.kept:
            w, h = im.size
            page = Folio((Glyph.from_image(im),))
            index = dict(
                kind="image",
                mode="whole",
                source=sha256(value).hexdigest(),
                size=(w, h),
                turns=0,
                skew=0.0,
                boxes=((0, 0, w, h),),
                origins=(0,),
            )
        else:
            # Bypass the old single-image branch even on a high network score.
            page, index = GlyphInput.part(self, value)
        return page, dict(
            **index,
            whole_probability=choice.score,
            whole_threshold=self.sensor.threshold,
            whole_model=self.sensor.weight_sha,
            whole_crossings=choice.crossings,
            whole_limit=self.limit,
            whole_veto=choice.proposed and not choice.kept,
        )
