from io import BytesIO

import pytest
from PIL import Image

from radial import form_ink as fi
from radial.stream_folio import Folio
from research import render_chronicle as r


def test_archive_paint():
    raw = b'<svg width="120" height="40"><g transform="translate(2,0)"><path fill="#000" d="M0 0 H116 V40 H0Z"/></g></svg>'
    info, data = r.paint(raw)
    assert info["view"] == "0 0 120 40"
    assert info["box"] == [2, 42, 126, 86]
    assert Image.open(BytesIO(data)).size == (128, 128)
    g = fi.addressed_picture(data)
    assert g.width == g.height == 128 and g.original().getpixel((64, 64)) == (0, 0, 0, 255)


@pytest.mark.parametrize(
    "elem",
    [
        b'<image href="#unused"/>',
        b"<script/>",
        b'<use href="#x"/>',
        b"<text>meaning</text>",
        b'<path style="fill:url(#ink)"/>',
        b'<path d="M 0 0 L 2 2" onclick="x"/>',
        b"<style/>",
        b"<path/>",
    ],
)
def test_static_only(elem):
    with pytest.raises(r.Unsupported):
        r.paint(b'<svg width="32" height="32">' + elem + b"</svg>")


def test_narrow_alias():
    u = {
        "a": {"kTraditionalVariant": ["A"]},
        "r": {"kTraditionalVariant": ["B", "C"]},
        "Z": {"kSimplifiedVariant": ["z"]},
        "D": {"kSimplifiedVariant": ["d"]},
    }
    assert r.aliases(u, set("ABZDd")) == {"A": ["a"], "Z": ["z"]}


def test_anonymous_print():
    text = "Look at 馬 and 马"
    frame = fi.text_folio(text)
    assert all(g.text is None for g in frame.cells)
    a = fi.print_cell("馬")
    assert a != fi.print_cell("馬", 1)
    deck = fi.Directory([(0, a), (0, fi.print_cell("马")), (1, a)])
    assert deck.find(a) is None and deck.first(fi.cells(frame)) == (len(text) - 1, 0)
    stream = Folio.read(frame.framed())
    assert fi.cells(stream) == fi.cells(frame)
    assert len(set(fi.cells(fi.text_folio(fi.TITLES)))) == 6
    for c in "馬𠮷龍龙é":
        assert max(fi.print_cell(c)) > 0
