"""The line camera's visible alphabet. IDs order physical cells, not character codes."""

from functools import lru_cache
from hashlib import sha256

EMPTY = 0
UNREGISTERED = 96
CLASSES = 97
HEIGHT = 32
WIDTH = 768
BOUND = 1536
STRIDE = 4
MARGIN = 8


@lru_cache(maxsize=1)
def glyphs():
    from . import visual_terms as vis

    chars = "".join(chr(i) for i in range(32, 127))
    items = sorted(
        (
            (vis.key(g), c, g)
            for c, g in zip(chars, vis.paint(chars).cells, strict=True)
        ),
        key=lambda r: r[0],
    )
    if len(set(k for k, _, _ in items)) != 95:
        raise ValueError("Duplicate visual symbols")
    return tuple(items)


def alphabet_sha():
    return sha256(b"".join(k for k, _, _ in glyphs())).hexdigest()


def codes():
    return {c: i for i, (_, c, _) in enumerate(glyphs(), 1)}


def fit_ink(src, limit=WIDTH, *, height=24, scale=1.0):
    """Return a horizontally padded scanline and the exact resized ink width."""
    import cv2
    import numpy as np

    if (
        not 1 <= height <= HEIGHT
        or src.ndim != 2
        or min(src.shape) < 1
        or src.dtype != np.uint8
    ):
        raise ValueError("Expected positive byte-valued ink")
    width = min(
        max(1, round(src.shape[1] * height * scale / src.shape[0])), limit - 2 * MARGIN
    )
    resized = cv2.resize(
        src,
        (width, height),
        interpolation=cv2.INTER_AREA if src.shape[0] > height else cv2.INTER_LINEAR,
    )
    top = (HEIGHT - height) // 2
    return np.pad(resized, ((top, HEIGHT - top - height), (MARGIN, MARGIN))), width
