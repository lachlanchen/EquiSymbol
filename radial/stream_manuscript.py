"""A detector reads ordered pictures from vertical manuscripts.

Extract the unlabelled surface first. An optional reading from the
font bank is a property of a *copy*, so asking for suggestions never
rewrites a source glyph. There is no dependency on a page transcript.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import ImageOps

from .stream_print_columns import Box, Columns, Policy, positions
from .stream_old_print import OldPrint
from .stream_folio import Folio, Glyph, size_ok


@dataclass(frozen=True, slots=True)
class PictureLine:
    glyphs: Folio
    boxes: tuple[Box, ...]

    def __post_init__(self):
        if len(self.glyphs) != len(self.boxes):
            raise ValueError("Unpaired picture positions")
        last = -1
        for cell, mark in zip(self.glyphs.cells, self.boxes, strict=True):
            if (
                cell.box != mark.rect
                or cell.line != mark.column
                or cell.text is not None
                or cell.suggested is not None
                or not 0 <= mark.confidence <= 1
                or mark.column not in (last, last + 1)
                or mark.column < 0
            ):
                raise ValueError("Unordered or annotated picture layer")
            last = mark.column

    def suggest(self, reference):
        if not len(self.glyphs):
            return self.glyphs
        out = reference.read(self.glyphs)
        if out.fingerprint != self.glyphs.fingerprint or any(g.text is not None for g in out.cells):
            raise ValueError("Reader changed the source images")
        return out


def cut(image, boxes):
    """Crop real source pixels in predicted order, using corner coordinates."""
    marks = tuple(boxes)
    if not size_ok(*image.size) or len(marks) > 4096:
        raise ValueError("Page too large")
    area = 0
    for mark in marks:
        left, t, r, b = mark.rect
        if not (0 <= left < r <= image.width and 0 <= t < b <= image.height):
            raise ValueError("Off-page location")
        area += (r - left) * (b - t)
    if area > 64_000_000:
        raise ValueError("Excessive overlapping pixels")
    cells = Folio(
        tuple(
            Glyph.from_image(image.crop(m.rect), box=m.rect, line=m.column, method="manuscript")
            for m in marks
        )
    )
    return PictureLine(cells, marks)


class Manuscript:
    def __init__(self, detector):
        self.detector = detector

    @classmethod
    def load(cls, path, expected, policy):
        if isinstance(policy, dict):
            policy = Policy(**policy)
        if not isinstance(policy, Policy):
            raise TypeError("Invalid detector settings")
        return cls(Columns.load(None, Path(path), expected, policy))

    @torch.inference_mode()
    def __call__(self, image):
        if not size_ok(*image.size):
            raise ValueError("Expected a bounded document")
        page = ImageOps.exif_transpose(image)
        return cut(page, positions(self.detector.propose(page), page.size, self.detector.policy))


def type_reader(plan, *, root=None):
    layer = OldPrint.restore(None, plan, **({} if root is None else {"root": root}))
    if layer.bank is None:
        raise ValueError("Missing reference font")
    return layer.bank
