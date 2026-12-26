"""Typeset a full prompt in fixed and variable advances using the same font file."""

import math
from functools import lru_cache
from pathlib import Path
import unicodedata
import numpy as np
from PIL import ImageFont, Image, ImageDraw
from fontTools.ttLib import TTFont
from research.visual_dialogue import common as c

FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
DIGEST = "b76b0433203017ca80401b2ee0dd69350349871c4b19d504c34dbdd80541690a"
LAYOUTS = ("fixed_cells", "proportional")


@lru_cache(None)
def font(style):
    path = c.check(FONT, DIGEST)
    with TTFont(path, fontNumber=2) as tt:
        letters = frozenset(tt.getBestCmap())
    return ImageFont.truetype(
        str(path), 26 if style == LAYOUTS[0] else 24, index=2
    ), letters


@lru_cache(30000)
def tile(char, style):
    if style not in LAYOUTS:
        raise ValueError("Unknown layout")
    face, letters = font(style)
    fixed = style == LAYOUTS[0]
    size = face.getlength(char) if not char.isspace() else face.getlength(" ")
    width = 32 if fixed else max(1, math.ceil(size))
    image = Image.new("L", (width, 32), 255)
    if not char.isspace():
        if ord(char) not in letters or unicodedata.category(char).startswith("C"):
            raise ValueError("unsupported")
        im = Image.new("L", (width + 32, 64), 255)
        d = ImageDraw.Draw(im)
        d.text(
            (16 + (32 - size) / 2 if fixed else 16, 42),
            char,
            fill=0,
            font=face,
            anchor="ls",
        )
        b = np.asarray(im) < 128
        if not b.any():
            raise ValueError("unreadable")
        start = 16
        if not fixed:
            cols = np.flatnonzero(b.any(0))
            if cols[-1] - cols[0] + 1 > width or b[:16].any() or b[48:].any():
                raise ValueError("outside advance")
            # Fit a bearing overhang inside the same advance without cropping ink.
            start = min(cols[0], max(16, cols[-1] + 1 - width))
        image = Image.fromarray(
            np.where(b[16:48, start : start + width], 0, 255).astype(np.uint8)
        )
        if not (np.asarray(image) < 128).any():
            raise ValueError("unreadable")
    return image


def page(passage, question, style, paint=True):
    text = f"資料：{passage}\n問題：{question}\n回答："
    if not question.strip() or not passage.strip() or "<|" in text:
        raise ValueError("empty or internal")
    cells = []
    x = y = 0
    for ch in text:
        t = tile(ch, style)
        if x + t.width > 1024:
            y += 32
            x = 0
        cells.append((t, (x, y)))
        x += t.width
    if y + 32 > 2560:
        raise ValueError("overflow")
    if not paint:
        return y + 32
    img = Image.new("L", (1024, y + 32), 255)
    for t, pos in cells:
        img.paste(t, pos)
    return img.convert("RGB")
