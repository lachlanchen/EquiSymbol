"""Mixed answers with evidence followed by the reader's own writing.

Layout carries only pixel coordinates. It has no relation names, strings
from the dictionary or ground-truth readings. Each output mark is an
existing anonymous member of the current page's temporary alphabet.
"""

from dataclasses import dataclass
import numpy as np
from . import prompt


INSTRUCTION = (
    "Read the request in the second image and use the numbered page in the first. "
    "Give each item as the original picture followed by its short name in the language of the request. "
    "For a broad question give the available history in order and the supporting text. "
    "For a specific question give only the requested item. "
    "If I supply a selection, finish naming it."
)


@dataclass(frozen=True)
class Layout:
    width: int
    height: int
    rows: tuple[tuple[int, int, int, int], ...]

    def __post_init__(self):
        end = 0
        if not 1 <= len(self.rows) <= 9:
            raise ValueError("One to nine visible items")
        for x, y, x1, y1 in self.rows:
            if not (0 <= x < x1 <= self.width and end <= y < y1 <= self.height):
                raise ValueError("Invalid row geometry")
            end = y1

    @classmethod
    def measure(cls, page, boxes):
        """Locate ruled bands around alphabet entries, excluding the number column."""
        pixels = np.asarray(page.convert("RGB"))
        # The printed page has a dark line after the header, then grey dividers.
        lines = np.flatnonzero(np.all(pixels[:, 12:-12] == 204, axis=(1, 2)))
        start = np.flatnonzero(np.all(pixels[:, 12:-12] == 0, axis=(1, 2)))
        if len(lines) != len(boxes) or len(start) != 2 or start[1] != start[0] + 1:
            raise ValueError("Missing row separators")
        y0 = int(start[-1]) + 1
        rows = []
        for line, (x, y, right, bottom) in zip(lines, boxes, strict=True):
            if not (76 <= x < right and y0 <= y < bottom <= line):
                raise ValueError("Address outside printed row")
            rows.append((76, y0, right, int(line)))
            y0 = int(line) + 1
        return cls(page.width, page.height, tuple(rows))

    def weights(self, grid):
        """Exact area fractions on the uniform merged grid, rounded once to float32."""
        t, nh, nw = grid
        if t != 1 or nh % 2 or nw % 2 or min(nh, nw) < 2:
            raise ValueError("Need a merged image grid")

        def axis(lo, hi, size, n):
            edges = np.arange(n + 1, dtype=np.int64) * size
            return np.maximum(
                0, np.minimum(hi * n, edges[1:]) - np.maximum(lo * n, edges[:-1])
            )

        result = np.zeros((9, (nh // 2) * (nw // 2)), np.float32)
        for j, (x, y, right, bottom) in enumerate(self.rows):
            u = axis(x, right, self.width, nw // 2)
            v = axis(y, bottom, self.height, nh // 2)
            w = np.outer(v, u).ravel()
            if int(w.sum()) != (right - x) * (bottom - y) * (nh // 2) * (nw // 2):
                raise ArithmeticError("Missing pixels")
            result[j] = w / w.sum()
        return result


def query(proc, question, page):
    ids = prompt.script(
        proc.tokenizer, [None, None, INSTRUCTION], [page.length, question.length]
    )
    return prompt.Prompt(ids, (page, question))
