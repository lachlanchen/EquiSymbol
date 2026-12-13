"""Two views of an unidentified mark. Never modify the input cell."""

import numpy as np
from .stream_typebank import rectangle
from .stream_atlas import luminance


def ink(gray):
    if gray.dtype != np.uint8 or gray.ndim != 2 or not gray.size:
        raise ValueError("One byte plane required")
    edge = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    n = gray.size
    dark = np.median(edge) > 127
    # The background estimate is insensitive to sparse spots at the border.
    lower, upper = np.partition(gray.reshape(-1), [n // 100, n - 1 - n // 100])[
        [n // 100, n - 1 - n // 100]
    ].astype("f")
    bg = upper if dark else lower
    x = (bg - gray.astype("f")) if dark else (gray.astype("f") - bg)
    return np.rint(x.clip(0) * (255 / max(upper - lower, 32))).clip(0, 255).astype(np.uint8)


def panel(gray):
    """Return foreground in a fixed field and a tight view for stroke identity."""
    x = ink(gray)
    return rectangle(x.astype("f") / 255.0, False), rectangle(x.astype("f") / 255.0, True)


def glyph_views(cell):
    return panel(luminance(cell))


def coarse(full):
    if full.dtype != np.uint8 or full.ndim != 3 or full.shape[1:] != (48, 48):
        raise ValueError("Use 48 by 48 ink fields")
    # A coarse outline retains the baseline, case and small punctuation.
    return ((full.reshape(-1, 16, 3, 16, 3).sum(axis=(2, 4), dtype=np.uint16) + 4) // 9).astype(np.uint8)
