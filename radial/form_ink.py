"""Print one code point per cell and strip the label before reading the stream.

The matching operand is the visible 32 by 32 raster. No code point, tile
number, private colour, or ranked alias appears in the selector input.
"""

from __future__ import annotations
from collections import defaultdict
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageFont, ImageDraw, ImageOps

from .stream_folio import Folio, Glyph

FACE = ("NotoSerifCJK-Regular.ttc", "NotoSansCJK-Regular.ttc")
NAMES = ("oracle", "bronze", "spring_autumn", "warring_states", "seal", "clerical")
TITLES = "甲金春戰篆隸"
FALLBACK = ("HanaMinA.ttf", "HanaMinB.ttf")
MAXLEN = 320
SIDE = 32


@lru_cache(maxsize=4)
def load_font(name):
    from fontTools.ttLib import TTFont

    path = (
        Path("/usr/share/fonts/opentype/noto") / name
        if name in FACE
        else Path("/usr/share/fonts/truetype/hanazono") / name
    )
    i = 2 if name in FACE else 0
    with TTFont(path, fontNumber=i, lazy=True) as f:
        coverage = frozenset(f.getBestCmap())
    font = ImageFont.truetype(str(path), 26, index=i, layout_engine=ImageFont.Layout.BASIC)
    return font, coverage, path


@lru_cache(maxsize=65536)
def print_cell(c, face=0):
    if not isinstance(c, str) or len(c) != 1 or face not in (0, 1):
        raise ValueError("Require one scalar and a known print face")
    if c == " ":
        return bytes(SIDE * SIDE)
    for name in (FACE[face], *FALLBACK):
        font, coverage, _ = load_font(name)
        if ord(c) in coverage:
            x, y, u, v = font.getbbox(c)
            tile = Image.new("L", (SIDE, SIDE), 0)
            if max(u - x, v - y) > SIDE:
                continue
            # Centre the physical box, without changing its aspect or writing a marker.
            ImageDraw.Draw(tile).text(((SIDE - u - x) // 2, (SIDE - v - y) // 2), c, font=font, fill=255)
            if tile.getbbox() is not None:
                return tile.tobytes()
    raise ValueError("Missing print face for " + repr(c))


def text_folio(text, face=0):
    if not text or len(text) > MAXLEN:
        raise ValueError("Need 1–320 pictured cells")
    return Folio(tuple(as_glyph(print_cell(c, face)) for c in text))


def as_glyph(ink):
    return Glyph.from_image(ImageOps.invert(Image.frombytes("L", (SIDE, SIDE), ink)))


def visible(g):
    image = Image.new("RGB", (g.width, g.height), "white")
    rgba = g.original()
    image.paste(rgba, mask=rgba.getchannel("A"))
    gray = ImageOps.invert(image.convert("L"))
    if gray.size != (SIDE, SIDE):
        gray = ImageOps.pad(gray, (SIDE, SIDE), method=Image.Resampling.LANCZOS, color=0)
    return gray.tobytes()


def cells(folio):
    if not 1 <= len(folio) <= MAXLEN:
        raise ValueError("Need 1–320 pictured cells")
    return tuple(visible(g) for g in folio.cells)


def stack(inks):
    n = len(inks)
    if not n or any(len(t) != SIDE**2 for t in inks):
        raise ValueError("Expected full cells")
    return np.frombuffer(b"".join(inks), np.uint8).reshape(n, SIDE, SIDE)


def addressed_picture(png):
    # Kept lossless through the larger response cell. Never resize on the return path.
    with Image.open(BytesIO(png)) as image:
        return Glyph.from_image(image)


class Directory:
    """Accept a unique whole-cell match. An ambiguity carries no projection."""

    def __init__(self, entries):
        rows = defaultdict(set)
        for i, ink in entries:
            if i < 0 or len(ink) != SIDE**2:
                raise ValueError("Invalid directory cell")
            if any(ink):
                rows[ink].add(i)
        self.ambiguous = {k: tuple(sorted(v)) for k, v in rows.items() if len(v) > 1}
        self.values = {k: next(iter(v)) for k, v in rows.items() if len(v) == 1}

    def find(self, ink):
        return self.values.get(ink)

    def first(self, visible_cells):
        for j, t in enumerate(visible_cells):
            i = self.find(t)
            if i is not None:
                return j, i
        return None, None
