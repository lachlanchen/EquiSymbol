"""A variable-width single-column printer. Only the grader has the compositor's address book."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import unicodedata as ud

from fontTools.ttLib import TTFont
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from research.stream_legend import sha

FONTS = {
    "en": (
        "LiberationSerif-Regular.ttf",
        0,
        "705903ae1382f0150f115d6f10a30f5b2f3d6ade649c474afe6366c39174fb65",
    ),
    "zh": (
        "NotoSerifCJK-Regular.ttc",
        2,
        "93069d8e9e45d515cc421c971a79e6a5777704b348e36a9ef86578bf58adef77",
    ),
}
WIDTH = 1020
MARGIN = 24
GAP = 44
SIZE = 28
BASE = 32


@dataclass(frozen=True)
class Stamp:
    advance: float
    offset: tuple
    paint: np.ndarray


@dataclass(frozen=True)
class Position:
    x: int
    y: int
    ink: np.ndarray
    center: tuple

    @property
    def visible(self):
        return bool(self.ink.size)

    def mask(self, coverage):
        if not self.visible:
            x, y = self.center
            return bool(coverage[y, x])
        h, w = self.ink.shape
        return (
            2 * (coverage[self.y : self.y + h, self.x : self.x + w] * self.ink).sum() >= self.ink.sum()
        )


class Typesetter:
    def __init__(self, language):
        self.language = language
        name, index, pin = FONTS[language]
        self.path = (
            Path("/usr/share/fonts")
            / ("truetype/liberation" if language == "en" else "opentype/noto")
            / name
        )
        if sha(self.path) != pin:
            raise ValueError("Wrong printing face")
        with TTFont(self.path, fontNumber=index) as face:
            self.codes = set(face.getBestCmap().keys())
        self.font = ImageFont.truetype(str(self.path), SIZE, index=index)

    @lru_cache(maxsize=24000)
    def stamp(self, c):
        if ord(c) not in self.codes or ud.category(c)[0] in "CM" or ud.category(c) in ("Zl", "Zp"):
            return None
        width = self.font.getlength(c)
        if width <= 0:
            return None
        lo, up, rx, by = self.font.getbbox(c, anchor="ls")
        if c.isspace():
            return Stamp(width, (0, 0), np.empty((0, 0), dtype=np.uint8))
        if rx <= lo or by <= up:
            return None
        im = Image.new("L", (rx - lo, by - up), 0)
        ImageDraw.Draw(im).text((-lo, -up), c, font=self.font, anchor="ls", fill=255)
        if not im.getbbox():
            return None
        return Stamp(width, (lo, up), np.asarray(im).copy())

    def supports(self, s):
        return bool(s.strip()) and all(self.stamp(c) is not None for c in s)

    def lines(self, s):
        start = 0
        while start < len(s):
            offset = 0.0
            stop = start
            boundary = None
            while stop < len(s) and offset + self.stamp(s[stop]).advance <= WIDTH:
                offset += self.stamp(s[stop]).advance
                if s[stop].isspace():
                    boundary = stop + 1
                stop += 1
            if stop < len(s) and self.language == "en" and boundary is not None:
                stop = boundary
            if stop <= start:
                raise ValueError("Stamp too wide for the column")
            yield s[start:stop]
            start = stop

    def print(self, s):
        if not self.supports(s):
            raise ValueError("Unprintable paragraph")
        rows = list(self.lines(s))
        image = np.zeros((2 * MARGIN + GAP * len(rows), WIDTH + 2 * MARGIN), dtype=np.uint8)
        positions = []
        for line, row in enumerate(rows):
            x = float(MARGIN)
            top = MARGIN + line * GAP
            for c in row:
                stamp = self.stamp(c)
                left = round(x) + stamp.offset[0]
                y = top + BASE + stamp.offset[1]
                h, w = stamp.paint.shape
                center = (int(x + stamp.advance / 2), top + GAP // 2)
                place = Position(left, y, stamp.paint, center)
                assert left >= 0 and y >= 0 and left + w <= image.shape[1] and y + h <= image.shape[0]
                target = image[y : y + h, left : left + w]
                np.maximum(target, stamp.paint, out=target)
                positions.append(place)
                x += stamp.advance
        assert len(positions) == len(s)
        return Image.fromarray(255 - image), positions
