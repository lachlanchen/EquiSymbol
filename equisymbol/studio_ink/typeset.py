"""Draw from the keyboard on the same surface as photographed ink.

Use the named repertoire first. A font with a real outline can supply a literal
unnamed image for other printable scalars. A framed hexadecimal tile remains the
explicit last resort. Do not turn its presence into a claimed reading.
"""

from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from unicodedata import category

from PIL import Image, ImageDraw, ImageFont
from radial.ilm.tokens import Pieces, lexicon
from radial.stream_folio import Folio, Glyph
from equisymbol.letter_parts import marks, port
from equisymbol.paired_stream import PairedStrip

ROOT = Path("/usr/share/fonts")
FACES = (
    (
        "truetype/noto/NotoSansEgyptianHieroglyphs-Regular.ttf",
        0,
        "ad50e535500acc88b9582c648cc84ca9a4679c1810a426aa85b7ba8bada8af15",
    ),
    (
        "truetype/noto/NotoSansCuneiform-Regular.ttf",
        0,
        "1138815fabc470753e09876c6deeb4a006219b756e6b2d9bfe0e91aa4bcc21e1",
    ),
    ("truetype/noto/NotoSans-Regular.ttf", 0, marks.EXPECTED),
    (
        "truetype/dejavu/DejaVuSans.ttf",
        0,
        "ae7b7855e115a5966d8b1b3f80f254ccc117ec86f9965e202ee2940453837280",
    ),
    (
        "truetype/noto/NotoSansSymbols-Regular.ttf",
        0,
        "24b615ceb7d50a2c09060664ca9e24a160c9beb6bfca0563e8359369a4bc0993",
    ),
    (
        "truetype/noto/NotoSansSymbols2-Regular.ttf",
        0,
        "876598db5f1e3bef2bc77c4d94c5b0d5d2c1620be4878a06f18fb5434e331688",
    ),
    (
        "opentype/noto/NotoSansCJK-Regular.ttc",
        2,
        "b76b0433203017ca80401b2ee0dd69350349871c4b19d504c34dbdd80541690a",
    ),
    (
        "truetype/hanazono/HanaMinA.ttf",
        0,
        "7ca87559414474848fc513a8d8eb42d5b0f8194c30c2abdfbfedff5398ec88d7",
    ),
    (
        "truetype/hanazono/HanaMinB.ttf",
        0,
        "829543436cdf7b4c6730e2af5806fa406f8ddf0d4b656e0cd49c58d4db1c8d3c",
    ),
)


@lru_cache(maxsize=10)
def load(name, index, expected):
    try:
        from fontTools.ttLib import TTFont

        raw = (ROOT / name).read_bytes()
    except (OSError, ImportError):
        return None
    if sha256(raw).hexdigest() != expected:
        return None
    with TTFont(BytesIO(raw), fontNumber=index, lazy=True) as book:
        table = book.getBestCmap() or {}
        codes = frozenset(
            cp
            for cp, word in table.items()
            if word != ".notdef" and book.getGlyphID(word) > 0
        )
    face = ImageFont.truetype(
        BytesIO(raw), size=32, index=index, layout_engine=ImageFont.Layout.BASIC
    )
    return face, codes


@lru_cache(maxsize=2048)
def physical(ch):
    if category(ch)[0] in ("C", "M", "Z"):
        return None
    for spec in FACES:
        ready = load(*spec)
        if ready is None or ord(ch) not in ready[1]:
            continue
        font = ready[0]
        left, t, r, b = font.getbbox(ch)
        w, h = r - left, b - t
        if min(w, h) <= 0 or max(w, h) > 128:
            continue
        image = Image.new("L", (w + 6, h + 6), 255)
        ImageDraw.Draw(image).text((3 - left, 3 - t), ch, font=font, fill=0)
        box = image.point(lambda v: 255 - v).getbbox()
        if (
            box is None
            or min(box[:2]) == 0
            or box[2] >= image.width
            or box[3] >= image.height
        ):
            continue
        image.thumbnail((46, 46), Image.Resampling.LANCZOS)
        canvas = Image.new("L", (48, 48), 255)
        canvas.paste(image, ((48 - image.width) // 2, (48 - image.height) // 2))
        g = Glyph.from_image(canvas)
        if port.meaning(g) is None:
            return g
    return None


def literal(text):
    if not isinstance(text, str) or not 1 <= len(text) <= 4096 or not text.strip():
        raise ValueError("Use 1 to 4,096 characters, including one visible mark")
    text.encode("utf-8")
    atlas = lexicon().alphabet.spelling
    bank = marks.palette().glyphs
    cells = []
    for ch in text:
        if ch in bank:
            g = bank[ch]
        elif ch in atlas.tiles.table:
            g = atlas.cell(ch).anonymous()
        else:
            g = physical(ch) or atlas.cell(ch).anonymous()
        cells.append(g)
    ink = Folio(tuple(cells))
    return PairedStrip(ink, ink)


def typed(obj):
    if isinstance(obj, Path) and obj.suffix.lower() in (".txt", ".json"):
        if not 0 < obj.stat().st_size <= port.MAX:
            raise ValueError("Check the input file size")
        raw = obj.read_bytes().decode("utf-8")
        if obj.suffix.lower() == ".txt":
            return raw
        obj = json.loads(raw)
        if not isinstance(obj, list):
            raise ValueError("Expected an array of native token IDs")
    if isinstance(obj, (list, tuple)):
        return Pieces.native(obj).text
    return obj if isinstance(obj, str) else None


def describe(text, doc, drawn):
    if text is None:
        return None
    atlas = lexicon().alphabet.spelling
    # A read-back is independent of the text originally supplied.
    stream = PairedStrip.loads(doc.eqr)
    cells = stream.reading.cells
    names = tuple(map(port.meaning, cells))
    if drawn and len(text) != len(cells):
        raise ValueError("Loss of an input address")
    codes = sum(
        v is not None and v not in atlas.tiles.table and g == atlas.cell(v).anonymous()
        for v, g in zip(names, cells, strict=True)
    )
    # Record ambiguous identities among these physical cells without logging names.
    aliases = {}
    if drawn:
        for ch, g in zip(text, cells, strict=True):
            aliases.setdefault(g.digest, set()).add(ch)
    return dict(
        entered=len(text),
        cells=len(cells),
        literal=drawn,
        normalized=not drawn and text != doc.text,
        outlined=names.count(None) if drawn else 0,
        codes=codes,
        collisions=sum(len(v) > 1 for v in aliases.values()),
    )
