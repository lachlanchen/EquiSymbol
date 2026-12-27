"""Reproduce the physical two-print renderer for supervision and attribution only."""

from functools import lru_cache
from dataclasses import dataclass
import numpy as np
from PIL import Image
from research.twin_print import draw


@lru_cache(maxsize=40000)
def shape(ch, style):
    return np.asarray(draw.tile(ch, style))


@dataclass(frozen=True)
class Mark:
    ch: str
    box: tuple[int, int, int, int]
    role: int
    offset: int

    def site(self):
        a, y, b, _ = self.box
        return y // 32, ((a + b) // 2) // 4


def form(p, q, style):
    canvas = np.full((2560, 1024), 255, dtype=np.uint8)
    marks = []
    x = y = 0
    for j, text in enumerate(("資料：", p, "\n問題：", q, "\n回答：")):
        for i, ch in enumerate(text):
            tile = shape(ch, style)
            w = tile.shape[1]
            if x + w > 1024:
                y += 32
                x = 0
            canvas[y : y + 32, x : x + w] = tile
            if not ch.isspace():
                marks.append(Mark(ch, (x, y, x + w, y + 32), j, i))
            x += w
    return Image.fromarray(canvas[: y + 32]), marks
