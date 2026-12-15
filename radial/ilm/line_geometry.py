"""Normalize horizontal bands while retaining an invertible map to source coordinates."""

from __future__ import annotations
from dataclasses import dataclass
from math import ceil
import numpy as np
from PIL import Image, ImageOps

HEIGHT = 32
ACTIVE = 26
MARGIN = 12
LIMIT = 32768


def bands(image):
    """Separate horizontal lines using common paper. Join detached accents conservatively."""
    if image.mode != "L":
        raise ValueError("Supply positive ink")
    m = np.asarray(image)
    lo, hi = image.getextrema()
    if hi - lo < 8:
        return ()
    live = m > lo + max(5, int((hi - lo) * 0.16))
    n = live.sum(1)
    mask = n >= max(1, int(n.max() * 0.007))
    edges = np.diff(np.r_[False, mask, False].astype("i1"))
    starts = np.nonzero(edges > 0)[0].tolist()
    stops = np.nonzero(edges < 0)[0].tolist()
    # Keep narrow accents separated from the main body by a few white rows.
    height = np.array([b - a for a, b in zip(starts, stops, strict=True)])
    if not len(height):
        return ()
    large = height[height >= height.max() * 0.35]
    gap = max(1, int(0.19 * np.median(large)))
    out = []
    for a, b in zip(starts, stops, strict=True):
        if out and a - out[-1][1] <= gap:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return tuple((a, b) for a, b in out if b - a >= 2)


def ink(page):
    """Choose polarity by the background along the outside of a page."""
    if page.mode != "RGBA" or not (0 < page.width * page.height <= 32_000_000):
        raise ValueError("Use a bounded RGBA page")
    gray = Image.new("L", page.size, 255)
    gray.paste(page.convert("L"), mask=page.getchannel("A"))
    a = np.asarray(gray)
    if np.median(np.concatenate((a[0], a[-1], a[:, 0], a[:, -1]))) >= 127:
        gray = ImageOps.invert(gray)
    return gray


@dataclass(frozen=True)
class Band:
    picture: Image.Image
    box: tuple[int, int, int, int]
    scale: float

    def place(self, x):
        return (x - self.box[0]) * self.scale + MARGIN

    def source(self, u):
        return (u - MARGIN) / self.scale + self.box[0]


def normalize_line(image, top, bottom, *, width=None):
    if image.mode != "L" or not (0 <= top < bottom <= image.height):
        raise ValueError("A measured horizontal ink band is required")
    if width is not None and not (2 * MARGIN < width <= LIMIT):
        raise ValueError("Invalid width")
    strip = image.crop((0, top, image.width, bottom))
    lo, hi = strip.getextrema()
    if hi - lo < 8:
        raise ValueError("No visible line")
    active = np.flatnonzero(np.asarray(strip).max(0) > lo + max(5, int((hi - lo) * 0.16)))
    left = int(active[0])
    right = int(active[-1]) + 1
    n = max(1, round((right - left) * ACTIVE / (bottom - top)))
    if width is None:
        width = ceil((n + 2 * MARGIN) / 8) * 8
        if width > LIMIT:
            raise ValueError("Image band exceeds limit")
    n = min(n, width - 2 * MARGIN)
    cropped = strip.crop((left, 0, right, strip.height))
    pic = Image.new("L", (width, HEIGHT))
    pic.paste(
        ImageOps.autocontrast(cropped).resize((n, ACTIVE), Image.Resampling.BILINEAR),
        (MARGIN, (HEIGHT - ACTIVE) // 2),
    )
    return Band(pic, (left, top, right, bottom), n / (right - left))
