"""Address and return untranscribed marks in both planes of a paired table."""

from PIL import Image, ImageDraw
from radial.stream_folio import Folio, Glyph
from equisymbol.paired_stream import PairedStrip
from equisymbol.letter_parts.port import meaning
from equisymbol.studio_ink.typeset import literal
from .study import c

BRONZE = c.BASE / "reusing-ink/answers/10-reading.eqr"


def sample():
    pair = PairedStrip.loads(BRONZE.read_bytes())
    assert len(pair) == 1 and meaning(pair.reading.cells[0]) is None
    return pair


def mark(index):
    """Construct a visibly different key for each of two otherwise parallel records."""

    def paint(height, colour):
        sheet = Image.new("RGBA", (48, height), "white")
        draw = ImageDraw.Draw(sheet)
        draw.polygon(
            [(7, 6), (23, 10 + 20 * index), (42, 6), (24, height - 3)],
            outline=colour,
            width=3,
        )
        draw.line((5, 18 + index * 10, 43, 18 + index * 10), fill=colour, width=3)
        return Glyph.from_image(sheet)

    return PairedStrip(Folio((paint(54, "#135286"),)), Folio((paint(48, "black"),)))


def together(*vals):
    items = [
        literal("A" + x).select(1, 1 + len(x)) if isinstance(x, str) else x
        for x in vals
    ]
    return PairedStrip(
        *(
            Folio(tuple(cell for p in items for cell in getattr(p, plane).cells))
            for plane in ("original", "reading")
        )
    )


def crossing():
    keys = [mark(i) for i in range(2)]
    unknown = sample()
    # This is a transport test with invented labels. The bronze form has no semantic role.
    values = [unknown, together(unknown, unknown)]
    page = together(
        "Reference\tName\tAddress\n1\t",
        keys[0],
        "\t",
        values[0],
        "\n2\t",
        keys[1],
        "\t",
        values[1],
    )
    queries = [together("What is the address of ", k, "?") for k in keys]
    return page, queries, values
