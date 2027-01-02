"""The interface between visual frames and the writer is a packet of visible marks.

The old ink table takes priority. New letters use fixed outlines without a text
field. PairedStrip transmits them through its ordinary unnamed-image path.
"""

from copy import copy
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph
from equisymbol.paired_stream import PairedStrip
from equisymbol.ink_translation.addresses import pixels

from . import alphabet as a

FONT = Path("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf")
EXPECTED = "89c3c497f618fdaa0b2d1e98fef93582f28c71debd2c4a8cdf41f190ced2909d"


def extra_face():
    raw = FONT.read_bytes()
    if sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("Unexpected output font")
    return ImageFont.truetype(BytesIO(raw), 26)


def paint(letter, face):
    canvas = Image.new("L", (40, 40), 255)
    ImageDraw.Draw(canvas).text((20, 29), letter, anchor="ms", font=face, fill=0)
    box = canvas.point(lambda x: 255 - x).getbbox()
    if not box or min(box[:2]) <= 0 or max(box[2:]) >= 40:
        raise ValueError("Invalid glyph boundary")
    return Glyph.from_image(canvas)


class Marks:
    def __init__(self):
        public = lexicon()
        atlas = public.alphabet.spelling
        font = extra_face()
        self.glyphs = {}
        self.readings = {}
        for k in a.SYMBOLS:
            g = atlas.cell(k).anonymous() if k in atlas.tiles.table else paint(k, font)
            key = pixels(g)
            if key in self.readings:
                raise ValueError("Two letters have the same physical reading")
            self.glyphs[k] = g
            self.readings[key] = k

    def show(self, cells, placeholder="\ufffd"):
        return "".join(self.readings.get(pixels(x), placeholder) for x in cells)

    def emit(self, ids, original):
        ids = tuple(ids)
        # For an explicitly unknown detection, keep the true crop on both tracks.
        proposed = Folio(
            tuple(
                self.glyphs[a.SYMBOLS[k - 1]] if 1 <= k <= len(a.SYMBOLS) else raw
                for k, raw in zip(ids, original.cells, strict=True)
            )
        )
        if any(not 1 <= k <= a.OTHER for k in ids):
            raise ValueError("Invalid mark selection")
        return PairedStrip(original, proposed)

    def typed(self, text):
        text = a.tidy(text)
        if not 1 <= len(text) <= 4096:
            raise ValueError("Use up to 4,096 visible marks")
        atlas = lexicon().alphabet.spelling
        line = Folio(
            tuple(
                self.glyphs[k] if k in self.glyphs else atlas.cell(k).anonymous()
                for k in text
            )
        )
        return PairedStrip(line, line)

    def signature(self):
        return sha256(
            b"".join(bytes.fromhex(x.digest) for x in self.glyphs.values())
        ).hexdigest()


@lru_cache(maxsize=1)
def palette():
    return Marks()


def extend_surface(surface, bank):
    ink = copy(surface)
    ink.picture = list(surface.picture)
    ink.names = list(surface.names)
    ink.destination = dict(surface.destination)
    ink.inverse = dict(surface.inverse)
    for k, glyph in bank.glyphs.items():
        key = pixels(glyph)
        if k in surface.destination:
            if surface.destination[k] != surface.inverse.get(key):
                raise ValueError("Disagreement with an earlier glyph")
        else:
            if key in ink.inverse:
                raise ValueError("Ambiguous extra glyph")
            slot = len(ink.names)
            ink.inverse[key] = ink.destination[k] = slot
            ink.names.append(k)
            ink.picture.append(glyph)
    return ink


def extend(original, larger=None):
    """Keep the previous Chinese and English actions and their original numbering."""
    from equisymbol.full_script import alphabet as base

    if larger is None:
        larger = base.expand(original)
    first = len(larger.ink.names)
    ink = extend_surface(larger.ink, palette())
    vocabulary = base.checked(base.DIRECTORY / "tokenizer.json", base.TOKEN)
    rows = base.extra(ink, first, vocabulary, original.bpe)
    table = base.add(larger.abc, rows)
    tape = base.Tape(table, ink, vocabulary)

    def shift(v):
        return tuple(k if k < larger.abc.count else k + len(rows) for k in v)

    if tape.prefix != shift(larger.prefix) or tape.boundary != shift(larger.boundary):
        raise ValueError("A new mark changed the reading prompt")
    if any((k,) not in table.indices for k in range(2, len(ink.names))):
        raise ValueError("Incomplete mark inventory")
    return tape
