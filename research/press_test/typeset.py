"""Physical sources. Evaluation positions are never arguments of the reader."""

from functools import lru_cache
from io import BytesIO
import math
import unicodedata

from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont

from radial.stream_folio import Folio, png
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol.reading_on import lens
from equisymbol.ink_span.surface import Surface
from research.twin_print import draw
from . import study as s


@lru_cache(None)
def serif():
    with TTFont(s.SERIF, fontNumber=3) as src:
        assert "TC" in src["name"].getDebugName(1)
        alphabet = set(src.getBestCmap())
    return ImageFont.truetype(str(s.SERIF), 26, index=3), alphabet


@lru_cache(24000)
def mark(ch):
    font, legal = serif()
    if unicodedata.category(ch)[0] == "C" or ord(ch) not in legal:
        return None
    try:
        g = lens.paint(ch)
        original = draw.tile(ch, "fixed_cells")
        if original.size != (32, 32):
            return None
        size = font.getlength(ch)
        if size <= 0 or (not ch.isspace() and not font.getmask(ch).getbbox()):
            return None
        return g
    except ValueError:
        return None


def printable(block):
    return all(mark(ch) is not None for ch in block)


def image(text):
    """Record unrounded horizontal advances. Vertical cells meet halfway between rows."""
    face, _ = serif()
    x, line = 0.0, 0
    offsets = []
    for ch in text:
        advance = face.getlength(ch)
        assert 0 < advance < 880
        if x + advance > 880:
            line += 1
            x = 0.0
        y = line * 38 + 16
        offsets.append((16 + x, y, 16 + x + advance, y + 38))
        x += advance
    paper = Image.new("RGB", (912, (line + 1) * 38 + 32), (250, 249, 246))
    pen = ImageDraw.Draw(paper)
    for ch, (x, y, _, _) in zip(text, offsets, strict=True):
        pen.text((x, y + 29), ch, font=face, anchor="ls", fill=(36, 38, 43))
    return paper, offsets


def smaller(original, positions):
    image = original.resize(
        (round(0.8 * original.width), round(0.8 * original.height)),
        Image.Resampling.BICUBIC,
    )
    io = BytesIO()
    image.save(io, format="JPEG", quality=72)
    dx, dy = image.width / original.width, image.height / original.height
    return io.getvalue(), [[a * dx, b * dy, c * dx, d * dy] for a, b, c, d in positions]


def grid(text):
    glyphs = Folio(tuple(mark(t) for t in text))
    # The physical grid has no margin, separator or label.
    page = Image.new("RGB", (32 * 32, 32 * math.ceil(len(text) / 32)), "white")
    positions = []
    for j, sign in enumerate(glyphs.cells):
        a, b = 32 * (j % 32), 32 * (j // 32)
        page.paste(sign.original().convert("RGB"), (a, b))
        positions.append([a, b, a + 32, b + 32])
    packet = Carrier.make(lexicon(), glyphs)
    return packet.payload, page, positions


def materials(passage):
    proof, area = image(passage)
    compressed, limits = smaller(proof, area)
    packet, cells, boxes = grid(passage)
    # The older reader has its own fixed-cell printer.
    old = Surface.typed(passage, True)
    assert cells.size == old.picture.size
    media = dict(
        glyphs=packet,
        grid=png(cells),
        serif=png(proof),
        jpeg=compressed,
        transfer=png(old.picture),
    )
    areas = dict(typed=boxes, glyphs=boxes, grid=boxes, serif=area, jpeg=limits)
    return media, areas
