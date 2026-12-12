"""Offline browser and source limits on a complete in-memory book."""

from io import BytesIO
from zipfile import ZipFile
from base64 import b64decode

import pytest
from PIL import Image
from radial.stream_book_input import browse
from radial.stream_exchange import loads
from radial.stream_folio import png
from radial.stream_actions import Alphabet, Spellings
from radial.stream_tape import Joint
from radial.stream_raster import Tiles
from radial.stream_codec import StreamCodec


@pytest.fixture(scope="module")
def objects():
    native = Joint(
        Alphabet.native(Spellings(Tiles.load()), StreamCodec.load("models/glyph-stream/bytes.json"))
    )
    b = BytesIO()
    im = Image.new("RGBA", (6, 5), (200, 31, 0, 0))
    with ZipFile(b, "w") as z:
        z.writestr("META-INF/container.xml", '<container><rootfile full-path="book.opf"/></container>')
        z.writestr(
            "book.opf",
            '<package><manifest><item id="g" href="a.xhtml"/></manifest><spine><itemref idref="g"/></spine></package>',
        )
        z.writestr("img.png", png(im))
        z.writestr(
            "a.xhtml",
            '<body><p>水 text</p><p>水<img alt="private" src="img.png"/>x<img src="img.png"/></p><p>水<img src="oops.png"/></p></body>',
        )
    return native, b.getvalue(), im


def test_indexed_and_unnamed(objects):
    j, book, im = objects
    result = browse(j, book)
    assert (result["index"], result["matches"], result["illustrated"]) == (1, 2, 2)
    pixels = j.read(loads(b64decode(result["eqg"]), j))
    assert pixels.cells.project() == "水\ufffcx\ufffc"
    assert pixels.objects == ((1, 0), (3, 0))
    assert pixels.cells.cells[3].rgba == im.tobytes()
    assert "private" not in str(result)
    assert browse(j, book, term="水", pictures=False)["matches"] == 3
    assert browse(j, book, term="private")["matches"] == 0
    assert browse(j, book, term="TeXT", pictures=None)["index"] == 0
    assert "eqg" not in browse(j, book, start=1)
    assert "unavailable" in browse(j, book, start=1)


@pytest.mark.parametrize(
    "options", [dict(start=True), dict(start=-3), dict(start=20), dict(pictures=1), dict(term="x" * 201)]
)
def test_unsupported_query(objects, options):
    j, book, _ = objects
    with pytest.raises(ValueError):
        browse(j, book, **options)
