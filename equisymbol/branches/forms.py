"""A printer shared by the course, the screen and the user desk.

Two white gutters separate adjacent fields on the sheet. The scanner
gets the unmarked raster without these ground-truth coordinates.
"""

from functools import lru_cache
from itertools import chain
import numpy as np
from PIL import Image
from research.twin_print.draw import LAYOUTS, tile

WIDTH = 1024
STEP = 32


def surface(value):
    if not isinstance(value, str):
        raise ValueError("Each field needs text")
    return " ".join(value.split())


@lru_cache(maxsize=30000)
def stencil(ch, face):
    x = np.asarray(tile(ch, LAYOUTS[face]))
    if (
        x.shape[0] != STEP
        or not 0 < x.shape[1] <= WIDTH
        or (not ch.isspace() and x.min() == 255)
    ):
        raise ValueError("Unprintable mark")
    return x


def lengths(fields):
    return [sum(not ch.isspace() for ch in field) for field in fields]


def eligible_text(fields):
    sizes = lengths(fields)
    return (
        4 <= len(fields) <= 8
        and all(n > 0 for n in sizes)
        and max(sizes[1:]) <= 128
        and sum(sizes) + 3 + 2 * (len(fields) - 2) <= 512
    )


def printable(fields):
    for ch in set(chain.from_iterable(fields)):
        stencil(ch, 0)
        stencil(ch, 1)


def print_page(parts, face=0):
    fields = tuple(map(surface, parts))
    if not eligible_text(fields):
        raise ValueError(
            "Expected a short passage, a question and two to six alternatives"
        )
    paper = np.full((STEP * 96, WIDTH), 255, dtype=np.uint8)
    bands = []
    y = 0
    for seq in fields:
        x = 0
        top = y
        for ch in seq:
            st = stencil(ch, face)
            w = st.shape[1]
            if x + w > WIDTH:
                x = 0
                y += STEP
            if ch.isspace() and not x:
                continue
            if y + STEP > len(paper):
                raise ValueError("Page too long")
            paper[y : y + STEP, x : x + w] = st
            x += w
        y += STEP
        if np.all(paper[y - STEP : y] == 255):
            y -= STEP
        bands.append((top, y))
        y += 2 * STEP
    return Image.fromarray(paper[: bands[-1][-1]]), bands
