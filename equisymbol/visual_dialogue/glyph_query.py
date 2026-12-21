"""Physical inputs for a photograph and a short visual query. No character names."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

SIDE = 640
H, W = 32, 128
COUNT = 96


def gray(photo):
    if not isinstance(photo, Image.Image) or min(photo.size) < 1:
        raise ValueError("Use a nonempty image")
    if photo.mode not in ("RGB", "L"):
        layer = photo.convert("RGBA")
        paper = Image.new("RGB", photo.size, "white")
        paper.paste(layer, mask=layer.getchannel("A"))
        photo = paper
    return np.asarray(photo.convert("L"))


def scale(x, w, h):
    if x.ndim != 2 or min(x.shape) < 1:
        raise ValueError("Empty raster")
    interpolation = cv2.INTER_AREA if x.size > w * h else cv2.INTER_LINEAR
    return cv2.resize(x, (w, h), interpolation=interpolation)


def view(x, side=SIDE):
    if not 256 <= side <= 2048 or side % 32:
        raise ValueError("Expected a multiple of 32")
    height, width = x.shape
    if min(width, height) <= 0 or x.dtype != np.uint8:
        raise ValueError("Empty photograph")
    k = side / max(width, height)
    w, h = max(1, round(width * k)), max(1, round(height * k))
    u, v = (side - w) // 2, (side - h) // 2
    raster = np.full((side, side), 127, dtype=np.uint8)
    raster[v : v + h, u : u + w] = scale(x, w, h)
    return raster, (u, v, w, h)


def word(x, box):
    left, top, right, bottom = box
    h, w = x.shape
    if not 0 <= left < right <= w or not 0 <= top < bottom <= h:
        raise ValueError("Invalid region")
    return scale(x[top:bottom, left:right], W, H)


def printed(x):
    """Remove only blank outer borders of a black-on-white glyph query."""
    if x.ndim != 2 or x.dtype != np.uint8:
        raise ValueError("Expected a grayscale strip")
    left, top, w, h = cv2.boundingRect(cv2.compare(x, 238, cv2.CMP_LT))
    if min(w, h) <= 0:
        return None
    crop = x[top : top + h, left : left + w]
    return np.pad(scale(crop, W - 8, H - 4), ((2, 2), (4, 4)), constant_values=255)


def marks(strip):
    """Compose the actual cells. Labels, confidence, positions and token IDs have no input."""
    if strip is None or len(strip.cells) == 0:
        return None
    if (
        len(strip.cells) > 8192
        or sum(m.width * m.height for m in strip.cells) > 32 << 20
    ):
        raise ValueError("Query too large")
    raw = [gray(m.original()) for m in strip.cells]
    height = max(a.shape[0] for a in raw)
    width = sum(a.shape[1] for a in raw)
    if height * width > 32 << 20:
        raise ValueError("Query too wide")
    x = np.full((height, width), 255, dtype=np.uint8)
    j = 0
    for a in raw:
        h, w = a.shape
        y = (height - h) // 2
        x[y : y + h, j : j + w] = a
        j += w
    return printed(x)
