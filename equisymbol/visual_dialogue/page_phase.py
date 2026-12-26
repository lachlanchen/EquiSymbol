"""Reversible spacing for densely printed pages. Counts exact white gaps only."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Projection:
    width: int
    height: int
    # Ordered injections into the source and destination on each axis.
    columns: tuple[tuple[int, int], ...]
    rows: tuple[tuple[int, int], ...]
    size: tuple[int, int]
    source: str
    rendered: str

    def recover(self, image):
        if (
            image.mode != "RGB"
            or image.size != self.size
            or _sha(image) != self.rendered
        ):
            raise ValueError("Viewed pixels changed")
        if self.width <= 0 or self.height <= 0 or self.width * self.height > 16_000_000:
            raise ValueError("Out of range source page")
        sx, dx = _validate(self.columns, self.width, image.width)
        sy, dy = _validate(self.rows, self.height, image.height)
        raw = np.full((self.height, self.width, 3), 255, dtype=np.uint8)
        src = np.asarray(image)
        raw[np.ix_(sy, sx)] = src[np.ix_(dy, dx)]
        answer = Image.fromarray(raw)
        if _sha(answer) != self.source:
            raise ValueError("Original pixels did not survive")
        return answer


def _sha(view):
    h = sha256(f"RGB/{view.width}/{view.height}/".encode())
    h.update(view.tobytes())
    return h.hexdigest()


def _validate(pairs, w, u):
    a, b = zip(*pairs, strict=True)
    for seq, bound in ((a, w), (b, u)):
        if any(
            not isinstance(x, int) or isinstance(x, bool) or x < 0 or x >= bound
            for x in seq
        ) or any(i >= j for i, j in zip(seq, seq[1:])):
            raise ValueError("Invalid line order")
    return a, b


def _axis(active, offset, shrink, spread):
    """Map each stroke-bearing line and kept gaps without splitting a stroke."""
    start = 0
    dest = offset
    pairs = []
    while start < len(active):
        end = start + 1
        while end < len(active) and active[end] == active[start]:
            end += 1
        keep = n = end - start
        if not active[start] and 3 <= n < 32:
            if shrink:
                keep = 2
            elif spread and start and end < len(active):
                dest += 8
        pairs.extend((start + j, dest + j) for j in range(keep))
        dest += keep
        start = end
    return tuple(pairs), (1 + (dest - offset + 31) // 32) * 32


VIEWS = ("origin", "patch", "merge", "tight", "lines", "flow")


def project(image, view="flow"):
    """Return an encoder-ready image and a reversible map. Never remove grey."""
    if not isinstance(image, Image.Image) or image.mode != "RGB":
        raise ValueError("Use an RGB page")
    if (
        view not in VIEWS
        or min(image.size) < 1
        or image.width * image.height > 16_000_000
    ):
        raise ValueError("Unsupported view or page dimensions")
    src = np.asarray(image)
    active = (src != 255).any(axis=2)
    offset = {"patch": 8, "merge": 16}.get(view, 0)
    xx, w = _axis(active.any(0), offset, view in ("tight", "flow"), False)
    yy, h = _axis(active.any(1), offset, False, view in ("lines", "flow"))
    if w * h > 44_000_000:
        raise ValueError("Projected page too large")
    dst = np.full((h, w, 3), 255, np.uint8)
    sx, dx = _validate(xx, image.width, w)
    sy, dy = _validate(yy, image.height, h)
    dst[np.ix_(dy, dx)] = src[np.ix_(sy, sx)]
    out = Image.fromarray(dst)
    meta = Projection(
        image.width, image.height, xx, yy, out.size, _sha(image), _sha(out)
    )
    return out, meta
