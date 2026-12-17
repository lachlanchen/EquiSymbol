"""Share canonical optical measurements by exact pixels only.

The table stores 128 encoder coordinates and a thumbnail, never the text of
the title or the article. Ink outside the table still uses the camera.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.nn import functional as F

from . import visual_subjects as vs
from .visual_cache import Table, references


OPTICAL = "f14006294251b039424ecaf169d27338a7ca29775c584532f2271c4f3ef7a664"


def measurements(path, *, glyphs=None):
    cells = references() if glyphs is None else tuple(glyphs)
    return Table.restore(cells, Path(path).read_bytes(), OPTICAL)


class Title(vs.Subject):
    """One title reader with an exact-pixel optical table."""

    def __init__(self, original, table):
        super().__init__(original.reader, original.head)
        if (
            self.head.training
            or any(p.requires_grad for p in self.head.parameters())
            or table.signature != OPTICAL
        ):
            raise ValueError("Expected the shared frozen optical table and heading reader")
        self.table = table

    @torch.inference_mode()
    def locate(self, question):
        if not isinstance(question, vs.Folio):
            raise TypeError("Supply visual question ink")
        source = question.strip_labels()
        length = len(source)
        size = vs.width(length)
        device = self.reader.device
        viewed, misses = self.table.lookup(self.reader.eye, source.cells)
        projected = self.reader.layer.encoder.optical(viewed.to(device))
        strip = F.pad(projected, (0, 0, 0, size - 1 - length))[None]
        layout = torch.from_numpy(vs.geometry(length))[None].to(device)
        out = self.head(strip, layout, torch.tensor([length], device=device))
        anchor, delta = divmod(int(out.argmax()), vs.INTERVAL)
        a, b = anchor - 1, anchor + delta
        first, second = out.softmax(-1).topk(2).values[0].tolist()
        if not (0 <= a < b <= length and 0 <= second <= first <= 1):
            raise ArithmeticError("Invalid title span")
        return vs.Span("question", a, b, source.take(range(a, b)), first, second), misses

    def select(self, question):
        return self.locate(question)[0]
