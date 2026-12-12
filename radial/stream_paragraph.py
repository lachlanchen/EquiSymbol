"""Joint optical reading with lossless interleaved local pictures.

The returned alphabet combines CTC hypotheses rendered with the fixed palette,
cells the line recognizer could not read, and original RGB(A) illustrations.
The unmodified page and the complete original reading stay reachable.
"""

from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
import math
import cv2
import numpy as np
from PIL import Image, ImageOps

from radial.stream_folio import Folio, Glyph
from radial.stream_inline import Paragraph, extract
from radial.stream_capture import Capture
from radial.stream_vision import image_from


def original_bounds(seen: Capture, image: Image.Image):
    """Back-project rectified half-open boxes into an EXIF-upright source."""
    w, h = image.size
    turns = seen.view.orientation.turns % 4
    skew = float(seen.view.deskew)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), skew, 1.0) if skew else None
    for cell in seen.folio.cells:
        if cell.box is None:
            yield None
            continue
        x, y, r, b = cell.box
        if turns == 1:
            x, y, r, b = y, h - r, b, h - x
        elif turns == 2:
            x, y, r, b = w - r, h - b, w - x, h - y
        elif turns == 3:
            x, y, r, b = w - b, x, w - y, r
        if m is not None:
            pts = np.array([(x, y, 1), (r, y, 1), (x, b, 1), (r, b, 1)]) @ m.T
            x, y = map(math.floor, pts.min(0))
            r, b = map(math.ceil, pts.max(0))
        x, y = max(0, min(w - 1, x)), max(0, min(h - 1, y))
        yield x, y, min(w, max(x + 1, r)), min(h, max(y + 1, b))


def overlap(a, b):
    x, y, r, s = a
    u, v, p, q = b
    return max(0, min(p, r) - max(x, u)) * max(0, min(s, q) - max(y, v))


@dataclass(frozen=True, slots=True)
class Run:
    page: Image.Image
    raw: Capture
    surface: Folio
    boxes: tuple
    # Indices into surface, ordered as inserted, each exactly once.
    positions: tuple
    # Zero-based raw CTC cell address. None for an independent picture.
    origins: tuple

    @property
    def illustrations(self):
        return self.surface.take(self.positions)

    def verify(self):
        if not len(self.surface) == len(self.boxes) == len(self.origins):
            raise ValueError("unmapped reading")
        if tuple(i for i, k in enumerate(self.origins) if k is None) != self.positions:
            raise ValueError("missing inline reading")
        for i in self.positions:
            g = self.surface.cells[i]
            if g.box != self.boxes[i] or g.rgba != self.page.crop(g.box).convert("RGBA").tobytes():
                raise ValueError("lossy source path")
        return self


def combine(plane, seen, marks, spelling):
    """Protect detected pictures before the glyph-to-byte conversion.

    Do not label a picture with the nearest CTC estimate. A letter overlapping
    most of the mark, or mostly covered by it, yields to that mark. Original
    separations and the CTC/raw alternative remain in Run.raw.
    """
    image = ImageOps.exif_transpose(plane)
    originals = seen.folio.cells
    boxes = tuple(original_bounds(seen, image))
    drawings = extract(plane, marks)
    # Use the native optical traversal and a fractional rank immediately
    # before, inside or after the nearest letter on the nearest line.
    additions = defaultdict(list)
    removed = set()
    for pic in drawings.cells:
        u, v, p, q = pic.box
        cx, cy = (u + p) / 2, (v + q) / 2
        a = (p - u) * (q - v)
        nearest = None
        options = []
        for i, b in enumerate(boxes):
            if b is None:
                continue
            x, y, r, s = b
            c = overlap(pic.box, b)
            fraction = c / min(a, (r - x) * (s - y))
            vertical = max(y - cy, cy - s, 0)
            horizontal = max(x - cx, cx - r, 0)
            d = 4 * vertical**2 + horizontal**2
            options.append(
                ((d, abs(cy - (y + s) / 2), abs(cx - (x + r) / 2), i), i if cx <= (x + r) / 2 else i + 1)
            )
            if fraction >= 0.42 or x <= cx < r and y <= cy < s:
                removed.add(i)
                key = (c, -i)
                if nearest is None or key > nearest[0]:
                    nearest = (key, i)
        place = nearest[1] if nearest is not None else min(options)[1] if options else 0
        additions[place].append(pic)

    cells = []
    positions = []
    locations = []
    raw = []

    def push(cell, ref, box):
        if ref is None:
            positions.append(len(cells))
        cells.append(cell)
        locations.append(box)
        raw.append(ref)

    for i in range(len(originals) + 1):
        for pic in additions.get(i, ()):
            push(pic, None, pic.box)
        if i >= len(originals) or i in removed:
            continue
        old = originals[i]
        s = old.text
        if s is None and old.method in ("ink", "midpoint"):
            s = old.suggested
        if s is not None:
            cell = spelling.cell(s)
        elif boxes[i] is not None:
            cell = Glyph.from_image(
                image.crop(boxes[i]), box=boxes[i], line=old.line, method="unassigned"
            )
        else:
            cell = old.anonymous()
        push(cell, i, boxes[i])
    if len(positions) != len(marks):
        raise RuntimeError("lost a picture")
    return Run(image, seen, Folio(tuple(cells)), tuple(locations), tuple(positions), tuple(raw)).verify()


class MixedReader:
    def __init__(self, agent, detector: Paragraph):
        self.agent = agent
        self.detector = detector

    def __call__(self, value) -> Run:
        with self.agent.guard:
            image = image_from(value)
            capture = self.agent.camera(image)
            marks = self.detector.candidates(image, floor=self.detector.threshold)
            return combine(image, capture, marks, self.agent.joint.alphabet.spelling)

    def query(self, value, question, history=()):
        reading = self(value)
        return reading, self.agent.see(reading.surface, question=question, history=history)
