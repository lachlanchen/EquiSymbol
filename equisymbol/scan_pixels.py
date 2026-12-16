"""An image in coarse coordinates, and local samples from its original ink.

All boxes have half-open edges. Scales on the two axes account for pixel rounding.
No transcription or crop hint is accepted in either direction.
"""

from hashlib import sha256
import io
import struct

import cv2
import numpy as np
from PIL import Image, ImageOps


SIDE = 1024
STEP = 4
GRID = SIDE // STEP
TEXT = 24
W = 128
SLOTS = 64
CAP = 32
PAD = 8
ALPHABET = "".join(chr(k) for k in range(33, 127))


def picture(source):
    """Bound a single grayscale work buffer. Leave cropping to the vision model."""
    if isinstance(source, bytes):
        with Image.open(io.BytesIO(source)) as opened:
            return picture(opened)
    if not isinstance(source, Image.Image) or not 0 < source.width * source.height <= 64_000_000:
        raise ValueError("One complete image of up to 64 million pixels expected")
    original = ImageOps.exif_transpose(source)
    if "A" in original.getbands() or "transparency" in original.info:
        fg = original.convert("RGBA")
        original = Image.new("RGB", fg.size, "white")
        original.paste(fg, mask=fg.getchannel("A"))
    return np.ascontiguousarray(255 - np.asarray(original.convert("L")))


def dimensions(ink):
    if not isinstance(ink, np.ndarray) or ink.ndim != 2 or ink.dtype != np.uint8 or not ink.size:
        raise ValueError("Require nonempty uint8 ink")
    h, w = ink.shape
    s = SIDE / max(h, w)
    return max(1, round(w * s)), max(1, round(h * s))


def fingerprint(ink):
    dimensions(ink)
    h = sha256(struct.pack(">II", *ink.shape))
    h.update(np.ascontiguousarray(ink))
    return h.hexdigest()


def view(ink):
    w, h = dimensions(ink)
    image = np.zeros((SIDE, SIDE), dtype=np.uint8)
    mode = cv2.INTER_AREA if max(ink.shape) > SIDE else cv2.INTER_LINEAR
    image[:h, :w] = cv2.resize(ink, (w, h), interpolation=mode)
    return image


def factor(ink):
    w, h = dimensions(ink)
    return np.array([w / ink.shape[1], h / ink.shape[0]] * 2, dtype=np.float64)


def restore(ink, boxes):
    """Turn grid coordinates into nonempty original image rectangles and a validity mask."""
    adjusted = np.asarray(boxes, dtype=np.float64) / factor(ink)
    if adjusted.ndim != 2 or adjusted.shape[1] != 4 or not np.isfinite(adjusted).all():
        raise ValueError("Need finite scan locations")
    upper = np.array([ink.shape[1], ink.shape[0]] * 2)
    rounded = np.rint(adjusted.clip(0, upper)).astype(np.int32)
    keep = (rounded[:, 2:] > rounded[:, :2]).all(1)
    return rounded, keep


def resize(x0, y0, x1, y1):
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Empty sample")
    return min(W - 2 * PAD, max(1, round(TEXT * (x1 - x0) / (y1 - y0))))


def bands(ink, boxes):
    """Crop word fields on original ink, with the same sampler for training and serving."""
    dimensions(ink)
    b = np.asarray(boxes)
    if (
        b.ndim != 2
        or b.shape[1] != 4
        or b.dtype.kind not in "iu"
        or (b[:, :2] < 0).any()
        or (b[:, 2:] > [ink.shape[1], ink.shape[0]]).any()
        or (b[:, 2:] <= b[:, :2]).any()
    ):
        raise ValueError("Invalid original rectangles")
    result = np.zeros((len(b), 32, W), np.uint8)
    for i, (left, top, right, bottom) in enumerate(b.tolist()):
        n = resize(left, top, right, bottom)
        src = ink[top:bottom, left:right]
        mode = cv2.INTER_AREA if src.shape[0] >= TEXT and src.shape[1] >= n else cv2.INTER_LINEAR
        result[i, 4 : 4 + TEXT, PAD : PAD + n] = cv2.resize(src, (n, TEXT), interpolation=mode)
    return result


def votes(boxes):
    """One-based owners of grid cells near box centers. Prefer smaller text at collisions.

    A row consists of (left,top,right,bottom) edges in the coarse image, in pixels.
    The cell center must be inside the target. Keep the central 42% horizontally and
    the central 42% vertically, widening either to at least one grid step.
    """
    b = np.asarray(boxes, np.float64)
    if (
        b.ndim != 2
        or b.shape[1] != 4
        or len(b) > 32767
        or not np.isfinite(b).all()
        or (b < 0).any()
        or (b > SIDE + 1e-4).any()
        or (b[:, 2:] <= b[:, :2]).any()
    ):
        raise ValueError("Invalid detection labels")
    output = np.zeros((GRID, GRID), np.int16)
    if not len(b):
        return output
    a = b / STEP
    center = (a[:, :2] + a[:, 2:]) * 0.5
    size = a[:, 2:] - a[:, :2]
    radius = np.minimum(np.maximum(size * 0.21, 0.5), size * 0.5)
    start = np.ceil(center - radius - 0.5).astype(int).clip(0, GRID)
    stop = np.ceil(center + radius - 0.5).astype(int).clip(0, GRID)
    # Stable ties retain the earliest annotation.
    order = np.argsort(size.prod(1), kind="stable")
    for k in order[::-1]:
        x, y = start[k]
        r, d = stop[k]
        output[y:d, x:r] = k + 1
    return output
