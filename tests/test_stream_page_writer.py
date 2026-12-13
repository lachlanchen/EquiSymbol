"""Check insertion through exact visible words, a physical echo and positional aliases."""

from dataclasses import replace
from pathlib import Path
from PIL import Image
import pytest
from radial.stream_actions import Alphabet, Spellings
from radial.stream_codec import StreamCodec, V, END
from radial.stream_raster import Tiles
from radial.stream_tape import Joint
from radial.stream_page_writer import Glyph, Folio, insert, typed, select, packet, PageAnswer, realize


@pytest.fixture(scope="module")
def j():
    codec = StreamCodec.load(Path(__file__).resolve().parents[1] / "models/glyph-stream/bytes.json")
    return Joint(Alphabet.native(Spellings(Tiles.load()), codec))


def glyph(n):
    return Glyph.from_image(Image.new("RGBA", (5, 7), (10, n, 23, 120)), text="水")


def test_many(j):
    f = Folio(tuple(glyph(i) for i in range(254)) + (glyph(192),))
    q = insert(j, "抄一下@的前一个字。", select(f, 192))
    b, bank, inputs = packet(j, f, q)
    assert len(b.positions) == 256 and len(b.objects) == 254
    a = PageAnswer(
        realize(j, bank, (V + 192, END)),
        bank,
        b.prompt,
        b.positions,
        (),
        inputs,
        (),
        False,
        False,
        (),
        len(f),
    )
    assert a.positions() == ((192, 254),) and a.visual.cells == (glyph(192).anonymous(),)
    a = replace(a, result=realize(j, bank, (V + 253, END)))
    assert a.positions() == ((253,),)


def test_paper(j):
    g = typed(j, "水")
    q = insert(j, "Show ￼", g)
    assert j.known(g) is None and len(j.read(j.encode(q)).objects) == 1
    assert g.original().crop((1, 1, 33, 33)).tobytes() == j.alphabet.spelling.cell("水").rgba


def test_invalid(j):
    for i in (-1, False, 1):
        with pytest.raises(ValueError):
            select(Folio((glyph(1),)), i)
    for q in ("@@", "", "a@￼", 4):
        with pytest.raises(ValueError):
            insert(j, q, glyph(1))
    with pytest.raises(ValueError):
        insert(j, "@", j.alphabet.spelling.cell("水"))
