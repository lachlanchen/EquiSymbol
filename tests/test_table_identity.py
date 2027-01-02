import numpy as np
from PIL import Image
from radial.stream_folio import Folio, Glyph
from equisymbol.letter_parts.port import show_pair
from equisymbol.studio_ink.typeset import literal
from equisymbol.studio_ink.strip import interval
from equisymbol.paired_stream import PairedStrip
from equisymbol.reading_tables import pattern, identity


def mark(k):
    image = np.zeros((25, 23, 4), np.uint8)
    image[5:20, 8:k, :] = [40, 155, 145, 255]
    return Glyph.from_image(Image.fromarray(image))


def stream(chars):
    cells = Folio(tuple(chars))
    return show_pair(PairedStrip(cells, cells).eqr, "fixture", None)


def test_colour():
    a, b = mark(12), mark(13)
    assert identity.key(a) != identity.key(b)
    new = identity.addresses(chr(0x20000), {identity.key(a), identity.key(b)})
    assert len(set(new.values())) == 2 and chr(0x20000) not in new.values()
    assert len(pattern.clean("".join(new.values()))) == 2


def test_anonymous():
    a, b = mark(15), mark(18)
    p = stream(
        [
            a,
            *literal("\tFirst\n.").reading.cells[:-1],
            b,
            *literal("\tSecond").reading.cells,
        ]
    )
    q = stream([b])
    page, query, meta = identity.pair_rows(p, q)
    assert meta == {"page": 2, "question": 1, "shapes": 2, "shared": 1}
    assert page[0] != query and page.split("\n")[1][0] == query
    assert p.text[0] == p.text.split("\n")[1][0] == identity.GAP
    assert PairedStrip.loads(interval(p.eqr, 0, 1).eqr).original.cells == (a,)
    assert PairedStrip.loads(q.eqr).reading.cells == (b,)
