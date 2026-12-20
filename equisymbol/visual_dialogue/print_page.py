"""Character positions on the *original* photograph from the public line reader.

Use the rectified plane for the cut strip, never as the only copy of the page.
No transcript participates in restoring either image.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math

import numpy as np

from . import ink, layout, perception, reading


def project(size, boxes, turns, deskew):
    """Undo clockwise quarter-turns and the earlier open-canvas rotation.

    Corners here are pixel *edges*. OpenCV's pixel centres have coordinates
    half a pixel lower, so the centre is (width / 2, height / 2) on this grid.
    Round only once, outwards, then clip to the original frame.
    """
    w, h = size
    pts = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    x = pts[:, [0, 0, 2, 2]]
    y = pts[:, [1, 3, 1, 3]]
    if not (np.isfinite(pts).all() and math.isfinite(deskew)):
        raise ValueError("Nonfinite character geometry")
    d = turns % 4
    if d == 1:
        x, y = y, h - x
    elif d == 2:
        x, y = w - x, h - y
    elif d == 3:
        x, y = w - y, x
    if deskew:
        a = math.radians(deskew)
        c, s = math.cos(a), math.sin(a)
        u, v = x - w / 2, y - h / 2
        x, y = c * u + s * v + w / 2, c * v - s * u + h / 2
    x = np.clip(x, 0, w)
    y = np.clip(y, 0, h)
    return np.stack(
        (np.floor(x.min(1)), np.floor(y.min(1)), np.ceil(x.max(1)), np.ceil(y.max(1))),
        axis=1,
    ).astype(np.int64)


def positions(size, capture):
    """Cut source rectangles in the recognizer's order, including unfamiliar ink."""
    if capture is not None:
        cells = [g for g in capture.folio.cells if g.box is not None]
        view = capture.view
        if 0 < len(cells) <= layout.LIMIT:
            boxes = project(
                size, [g.box for g in cells], view.orientation.turns, view.deskew
            )
            found = []
            area = 0
            for g, corners in zip(cells, boxes, strict=True):
                x, y, r, b = map(int, corners)
                if x < r and y < b:
                    area += (r - x) * (b - y)
                    found.append(
                        layout.Place((x, y, r, b), g.line, g.confidence or 0.0)
                    )
            if found and area <= ink.MAX_PIXELS:
                return tuple(found)
    # The whole photograph is one editable picture when there is no reliable cut.
    return (layout.Place((0, 0, *size), 0, 0.0),)


@dataclass(frozen=True)
class MeasuredPage(layout.Page):
    """A transient observation belongs to this page, never to a global image cache."""

    scan: perception.Observation = field(compare=False, repr=False)


class Camera(perception.Camera):
    def ingest(self, raw):
        image = ink.photo(raw)
        probe = reading.take(layout.Page.take(image, ()))
        seen = super().observe(probe)
        capture = seen.inspection.capture if seen.inspection else None
        page = layout.Page.take(image, positions(image.size, capture))
        if page.render().tobytes() != image.tobytes():
            raise ArithmeticError("Inverse character projection changed pixels")
        # A replacement creates an ordinary Page and invalidates the old scan.
        live = MeasuredPage(
            page.paper, page.words, page.places, replace(seen, item=None)
        )
        return reading.take(live)

    def observe(self, item):
        if isinstance(item.page, MeasuredPage):
            return replace(item.page.scan, item=item)
        return super().observe(item)


def take(value, detector, camera):
    if isinstance(value, bytes) and isinstance(camera, Camera):
        return camera.ingest(value)
    return reading.take(value, detector)
