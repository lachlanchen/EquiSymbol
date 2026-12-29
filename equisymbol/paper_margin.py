"""Change of coordinates for an illuminated single column of dark print.

The model sees a photograph on a fixed canvas. All output coordinates refer
to the supplied raster. Neither registration nor projection sees a label.
"""

from dataclasses import dataclass, replace
from itertools import groupby
import numpy as np
from PIL import Image

from . import glyph_measure as gm
from .ink_span import camera

PAPER = 224
HALO = 8


@dataclass(frozen=True)
class Frame:
    image: Image.Image
    box: tuple[int, int, int, int]

    def project(self, boxes):
        """Discard virtual paper, never a predicted site."""
        left, top, right, bottom = self.box
        result = []
        for x, y, r, b in boxes:
            lhs = max(left, x + left - HALO)
            t = max(top, y + top - HALO)
            u = min(right, r + left - HALO)
            v = min(bottom, b + top - HALO)
            if lhs >= u or t >= v:
                raise ValueError("The camera placed a mark outside the sheet")
            result.append((lhs, t, u, v))
        return result


def frame(gray):
    """Canonicalize the masked interior under changes to the pale exterior."""
    a = np.asarray(gray)
    if a.dtype != np.uint8 or a.ndim != 2:
        raise ValueError("Expected a grey page")
    active = a < PAPER
    x = np.flatnonzero(active.any(axis=0))
    if not len(x):
        return None
    y = np.flatnonzero(active.any(axis=1))
    lhs, t, r, b = map(int, (x[0], y[0], x[-1] + 1, y[-1] + 1))
    g = a[t:b, lhs:r]
    z = np.full((b - t + 2 * HALO, r - lhs + 2 * HALO), 255, dtype=np.uint8)
    z[HALO:-HALO, HALO:-HALO] = np.where(g < PAPER, g, 255)
    return Frame(Image.fromarray(z), (lhs, t, r, b))


def crop(gray, boxes):
    """Trim outer horizontal space in linear row work plus two searches per site.

    Within a common strip all positions see the same column mask. Retain
    one pixel on both flanks where possible. Preserve quiet sites verbatim.
    """
    g = np.asarray(gray)
    if g.ndim != 2 or g.dtype != np.uint8:
        raise ValueError("Expected luminance values")
    h, w = g.shape
    result = []
    for (top, bottom), row in groupby(boxes, key=lambda r: (r[1], r[3])):
        cells = list(row)
        if not 0 <= top < bottom <= h or any(
            not 0 <= lhs < r <= w for lhs, _, r, _ in cells
        ):
            raise ValueError("A detected mark lies outside the sheet")
        lo, _, hi, _ = np.asarray(cells, dtype=np.int64).T
        visible = np.flatnonzero((g[top:bottom] < PAPER).any(axis=0))
        if not len(visible):
            result.extend(tuple(box) for box in cells)
            continue
        a, b = np.searchsorted(visible, (lo, hi))
        x = np.maximum(lo, visible[np.minimum(a, len(visible) - 1)] - 1)
        z = np.minimum(hi, visible[np.maximum(b - 1, 0)] + 2)
        for lhs, r in zip(np.where(a < b, x, lo), np.where(a < b, z, hi), strict=True):
            result.append((int(lhs), top, int(r), bottom))
    return result


@dataclass(frozen=True)
class Optics(gm.Optics):
    """Apply only to the adaptive route of a Flow eye. Fixed cells are untouched."""

    canonical: bool = True

    def see(self, net, view):
        if not view.adaptive:
            return super().see(net, view)
        if self.method != "density":
            raise ValueError("Select the integrated camera")
        gray = camera.gray(view.picture)
        if self.canonical:
            layer = frame(gray)
            if layer is None:
                return camera.Sequence(
                    [], net.language.directions[:0], self.eye.basis[:0], []
                )
            seq = gm.scan(net, self.eye, layer.image, self.method)
            boxes = layer.project(seq.boxes)
        else:
            seq = super().see(net, view)
            boxes = seq.boxes
        return replace(seq, boxes=crop(gray, boxes))
