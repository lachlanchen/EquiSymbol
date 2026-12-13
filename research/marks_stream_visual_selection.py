"""Font-side preparation for the reading experiment. No evaluation labels here."""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import unicodedata
from pathlib import Path

from fontTools.ttLib import TTFont
from PIL import Image, ImageFont

from radial.stream_folio import Folio, Glyph
from research.stream_legend import sha

FONTS = Path("/usr/share/fonts/opentype/noto")
REGULAR = (
    "NotoSerifCJK-Regular.ttc",
    "93069d8e9e45d515cc421c971a79e6a5777704b348e36a9ef86578bf58adef77",
)
TEACH = ("NotoSansCJK-Medium.ttc", "197d5e1e019faca33a4d55931c7d68b8056f3b97cb862049f5cb8de9efdfb8ce")
KINDS = ("typed", "mixed", "print")


def digest(value):
    return sha256(value.encode()).hexdigest()


class Face:
    def __init__(self, kind):
        if kind not in ("teach", "eval"):
            raise ValueError("Use a registered source")
        filename, pin = REGULAR if kind == "eval" else TEACH
        path = FONTS / filename
        if sha(path) != pin:
            raise ValueError("Physical font file changed")
        with TTFont(path, fontNumber=2, lazy=True) as ft:
            self.vocab = {i for i, g in ft.getBestCmap().items() if ft.getGlyphID(g)}
        self.font = ImageFont.truetype(str(path), 28, index=2, layout_engine=ImageFont.Layout.BASIC)
        self.cell = lru_cache(maxsize=16000)(self.draw)

    def draw(self, c):
        """Different dimensions prevent the independent codebook from silently reading a test cell."""
        im = Image.new("L", (33, 33), 255)
        if not c.isspace():
            if ord(c) not in self.vocab or unicodedata.category(c) in {"Cc", "Cf", "Cs", "Co"}:
                return None
            mask = self.font.getmask(c, mode="L")
            if min(mask.size) == 0:
                return None
            image = Image.frombytes("L", mask.size, bytes(mask))
            box = image.getbbox()
            if box is None:
                return None
            # Preserve natural baseline for light marks, avoiding clipped descenders.
            full = image.crop(box)
            if max(full.size) > 31:
                full.thumbnail((31, 31), Image.Resampling.LANCZOS)
            raw = self.font.getbbox(c)
            y = min(32 - full.height, max(1, raw[1] + box[1] - 5))
            im.paste(0, ((33 - full.width) // 2, y), full)
        return Glyph.from_image(im)


def mixed(key, c):
    return not c.isspace() and int(digest("visual-selection/mixed/" + key + "/" + c)[:12], 16) % 3 == 0


def paint(tape, face, key, mode, text):
    if mode not in KINDS:
        raise ValueError("Unknown display")
    p = tape.alphabet.spelling
    visible = tuple(
        face.cell(c) if mode == "print" or (mode == "mixed" and mixed(key, c)) else p.cell(c)
        for c in text
    )
    if None in visible:
        raise ValueError("Unavailable source outline")
    return Folio(visible)
