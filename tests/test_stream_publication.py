from io import BytesIO
from zipfile import ZipFile
from html import escape

import numpy as np
from PIL import Image
import pytest

from radial.stream_publication import Book, SourceError, xml
from radial.stream_folio import Folio, png

TILE = Image.fromarray(np.arange(32 * 2 * 4, dtype=np.uint8).reshape(2, 32, 4))
BLOB = png(TILE)


class Tiles:
    def tile(self, c):
        return np.full((32, 32), ord(c) % 255, "u1")


def epub(href="../图%20A.png", opts=None):
    raw = BytesIO()
    with ZipFile(raw, "w") as z:
        z.writestr(
            "META-INF/container.xml", '<container><rootfile full-path="Book/book.opf"/></container>'
        )
        z.writestr(
            "Book/book.opf",
            '<package><manifest><item id="ch" href="Text/a.xhtml"/><item id="a" href="b.xhtml"/></manifest><spine><itemref idref="a"/><itemref idref="ch"/></spine></package>',
        )
        z.writestr("Book/图 A.png", BLOB)
        z.writestr("Book/b.xhtml", "<p>First</p>")
        z.writestr(
            "Book/Text/a.xhtml",
            f'<html xmlns="urn:test"><p>a<em> b</em><!--remove-->c<img alt="secret" src="{escape(href)}" />d<br />  e<script>ignore</script>f</p></html>',
        )
        if opts:
            z.writestr(*opts)
    return raw.getvalue()


def test_epub():
    book = Book.epub(epub())
    assert book.entries[0].text == "First"
    block = book.at(1, Tiles())
    assert block.entry.text == "a bc\ufffcd ef"
    (loc,) = block.pictures
    assert loc.index == 4 and loc.file == "Book/图 A.png"
    assert block.surface.cells[4].rgba == TILE.tobytes()
    assert Folio.read(block.surface.framed()).strip_labels() == block.surface.strip_labels()
    assert block.entry.locator == "Book/Text/a.xhtml#block-0"


@pytest.mark.parametrize(
    "addr",
    [
        "https://invalid/no",
        "//elsewhere",
        "file:///no",
        "/%2froot",
        "../../../u",
        "..\\foo",
        "data:,A",
        "bad%00.png",
        "not-there.png",
    ],
)
def test_absent_or_external_resource(addr):
    b = Book.epub(epub(addr))
    with pytest.raises(SourceError):
        b.at(1, Tiles())


def test_html_repeated_originals():
    s = b'<p><img title="hidden" src="pic.png">A&amp;B<img src="pic.png"></p><p>ok'
    b = Book.html(s, {"pic.png": BLOB})
    line = b.at(0, Tiles())
    assert line.entry.text == "\ufffcA&B\ufffc"
    assert line.pictures[0].glyph == line.pictures[1].glyph
    assert [x.index for x in line.pictures] == [0, 4]
    assert all(line.surface.cells[p.index].rgba == TILE.tobytes() for p in line.pictures)
    assert b.entries[1].text == "ok"


def test_error_is_local():
    b = Book.html(
        "<p>bad\ufffc</p><p>yes</p><p><svg/></p><p><img src='x'></p>".encode(), {"x": b"broken"}
    )
    assert b.at(1, Tiles()).entry.text == "yes"
    for k in (0, 2, 3):
        with pytest.raises(SourceError):
            b.at(k, Tiles())
    for k in (-1, True, 4):
        with pytest.raises(IndexError):
            b.at(k, Tiles())


def test_archive_and_xml():
    with pytest.raises(SourceError):
        Book.epub(epub(opts=("../extra", b"x")))
    with pytest.raises(SourceError):
        xml(b'<!DOCTYPE foo [<!ENTITY m "payload">]><foo>&m;</foo>')
    with pytest.raises(SourceError):
        Book.epub(b"bad")
