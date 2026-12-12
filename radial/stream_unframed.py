"""Recover a single isolated mark or a tightly packed row of them.

No ruler is required. Accept a row only when exact matches in the installed
64-pixel face are independent evidence for the grid. Preserve nonmatching
cells. Real scans outside this condition continue into the page reader.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from PIL import Image
from .stream_outlines import SIDE
from .stream_folio import Folio, Glyph
from .stream_visible import Visible


@dataclass(frozen=True)
class Row:
    folio: Folio
    evidence: tuple[int, ...]


def detect(eyes, value):
    if isinstance(value, bytes):
        if len(value) > 24 * 1024 * 1024 or not value.startswith(b"\x89PNG\r\n\x1a\n"):
            return None
        with Image.open(BytesIO(value)) as img:
            if getattr(img, "is_animated", False):
                return None
            return detect(eyes, img)
    if (
        not isinstance(value, Image.Image)
        or value.height != SIDE
        or value.width % SIDE
        or not 0 < value.width <= 256 * SIDE
    ):
        return None
    sequence = Folio(
        tuple(
            Glyph.from_image(
                value.crop((x, 0, x + SIDE, SIDE)), box=(x, 0, x + SIDE, SIDE), method="row"
            )
            for x in range(0, value.width, SIDE)
        )
    )
    anchors = tuple(i for i, c in enumerate(sequence.cells) if eyes.matches(c))
    if len(anchors) < min(2, len(sequence)) or 2 * len(anchors) < len(sequence):
        return None
    if len(sequence) > 1 and len({sequence.cells[i].rgba for i in anchors}) < 2:
        return None
    return Row(sequence, anchors)


class Reader(Visible):
    def prepare(self, value):
        captured = detect(self.eyes, value)
        return captured.folio if captured else value

    def decode(self, model, value, question=None, **kwargs):
        return super().decode(model, self.prepare(value), self.prepare(question), **kwargs)
