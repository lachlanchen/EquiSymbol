"""Typeset a private string into a sequence of anonymous image cells."""

from collections import Counter
from functools import lru_cache
from io import BytesIO
from pathlib import Path

from fontTools.ttLib import TTFont
from PIL import Image, ImageFont, __version__ as pillow_version

from radial.stream_folio import Folio, Glyph
from research.visible_answer.independent import FONT, Typeface
from research.visual_dialogue import common as c

TRUETYPE = Path("/usr/share/fonts/truetype")
NOTO = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc")
# Point size in screen pixels, regular face, fallback, index of the fallback.
FACES = {
    "sans": (23, "dejavu/DejaVuSans.ttf", "arphic/uming.ttc", 0),
    "bold": (26, "liberation/LiberationSerif-Bold.ttf", NOTO, 2),
    "italic": (
        20,
        "liberation/LiberationMono-Italic.ttf",
        "arphic-gbsn00lp/gbsn00lp.ttf",
        0,
    ),
    "thin": (28, "dejavu/DejaVuSansCondensed-Bold.ttf", "hanazono/HanaMinA.ttf", 0),
    "mono": (22, "ubuntu/UbuntuMono-B.ttf", "arphic/ukai.ttc", 0),
    "slanted": (27, "lato/Lato-Italic.ttf", "arphic-gkai00mp/gkai00mp.ttf", 0),
}
TEACH = ("original", "sans", "bold", "italic", "thin")
TEST = ("original", "serif", "mono", "slanted", "mixed")
MOVES = ((-1, 0), (0, 1), (1, -1))


def provenance(training):
    paths = [
        TRUETYPE / path
        for k in (TEACH if training else TEST)
        if k in FACES
        for path in FACES[k][1:3]
    ]
    if not training:
        paths.append(FONT)
    return dict(
        fonts=c.pins(paths),
        pillow=pillow_version,
        freetype=ImageFont.core.freetype2_version,
    )


@lru_cache(maxsize=12)
def face(name, size, index):
    p = TRUETYPE / name
    with TTFont(p, fontNumber=index) as font:
        table = set(font.getBestCmap())
    return ImageFont.truetype(str(p), size, index=index), table


def center(mask, move):
    page = Image.new("L", (32, 32), 255)
    bounds = mask.getbbox()
    if bounds is not None:
        f = mask.crop(bounds)
        f.thumbnail(
            (32 - 2 * abs(move[0]), 32 - 2 * abs(move[1])), Image.Resampling.LANCZOS
        )
        x = (32 - f.width) // 2 + move[0]
        y = (32 - f.height) // 2 + move[1]
        page.paste(0, (x, y, x + f.width, y + f.height), f)
    return page


@lru_cache(maxsize=16384)
def mark(name, ch, phase):
    mixed = name == "mixed"
    if mixed:
        name = ("mono", "slanted")[phase % 2]
    size, first, alt, j = FACES[name]
    move = MOVES[phase % 3] if mixed else (0, 0)
    image = Image.new("L", (32, 32), 255)
    status = "blank" if ch.isspace() else "missing"
    if status != "blank":
        for family, index, grade in ((first, 0, "primary"), (alt, j, "fallback")):
            f, table = face(family, size, index)
            if ord(ch) not in table:
                continue
            mask = f.getmask(ch, mode="L")
            if not mask.size[0] or not mask.size[1]:
                status = "empty"
                continue
            matter = Image.frombytes("L", mask.size, bytes(mask))
            if matter.getbbox() is None:
                status = "empty"
                continue
            image = center(matter, move)
            status = grade
            break
    if mixed:
        buf = BytesIO()
        image.save(buf, format="JPEG", quality=55)
        with Image.open(BytesIO(buf.getvalue())) as f:
            image = f.convert("L")
    return Glyph.from_image(image), status


class Press:
    def __init__(self, views):
        self.views = tuple(views)
        self.counts = {k: Counter() for k in views}
        self.serif = Typeface() if "serif" in views else None

    def print(self, k, original, text):
        if k not in self.counts or len(text) != len(original):
            raise ValueError("Require one known appearance and one cell per position")
        if k == "original":
            self.counts[k]["native"] += len(original)
            return original.strip_labels()
        out = []
        for i, ch in enumerate(text):
            if k == "serif":
                g, state = self.serif.cell(ch)
            else:
                g, state = mark(k, ch, i % 6 if k == "mixed" else 0)
            out.append(g)
            self.counts[k][state] += 1
        return Folio(tuple(out))
