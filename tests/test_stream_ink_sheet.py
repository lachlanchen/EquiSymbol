"""The page is the glyphs. The viewer needs no font files, models or vocabulary."""

from base64 import b64decode
from io import BytesIO
from zlib import compress

from PIL import Image
import pytest

from radial import stream_ink_sheet as s
from radial.stream_folio import Folio, Glyph


def drawing():
    return Glyph(2, 1, bytes((31, 245, 240, 0, 0, 10, 43, 255)), text="手", suggested="書")


def test_round_trip_and_collision():
    b = drawing()
    q = Glyph(1, 2, b.rgba, suggested="水")
    pictures = Folio((b, b, q, b.anonymous()))
    page = s.sheet(pictures)
    assert page.count(b"data:image/png") == 2 and page.count(b"<use ") == 4
    assert b"<script" not in page and b".eqg" not in page
    assert not any(k.encode() in page for k in ["手", "書", "水"])
    decoded = s.unpack(page)
    assert decoded.fingerprint == pictures.fingerprint
    assert decoded.cells == (b.anonymous(), b.anonymous(), q.anonymous(), b.anonymous())
    assert s.sheet(decoded) == page
    with Image.open(BytesIO(b64decode(s._IMAGE.search(page)[2]))) as im:
        assert im.mode == "RGBA" and im.tobytes() == b.rgba


def test_no_insertions_or_reordered_markup():
    doc = s.sheet(Folio((drawing(), Glyph(1, 1, b"\0" * 4))))
    for bad in [
        b"",
        doc[:-3],
        doc + b"<script>alert(2)</script>",
        doc.replace(b'href="#g0"', b'href="#g1"'),
        doc.replace(b'height="1"', b'height="2"'),
        doc.replace(b"EquiSymbol", b"example"),
        doc.replace(b"image/png", b"image/svg"),
    ]:
        with pytest.raises(s.InvalidPage):
            s.unpack(bad)
    with pytest.raises(s.InvalidPage):
        s.sheet(Folio(()))


def test_decoder_is_bounded_and_has_no_extra_chunks():
    blob = s._raster(drawing())
    assert s._recover(blob, 2) == drawing().anonymous()
    for b in [
        blob[:-1],
        blob + b"\0",
        s._png(1, 1, compress(b"x" * 2**20)),
        s._png(1, 1, compress(b"\0" * 5) + b"extra"),
        s._png(1, 1, compress(b"\1" * 5)),
        s._png(0, 100, compress(b"\0" * 5)),
        s._png(10000000, 500, compress(b"\0" * 5)),
    ]:
        with pytest.raises(s.InvalidPage):
            s._recover(b, 200)
    with pytest.raises(s.InvalidPage):
        s._recover(blob, 1)


def test_visible_carriage_and_space_roundtrip():
    from radial.stream_raster import special

    def tile(c):
        return Glyph.from_image(Image.fromarray(special()[c]))

    ret = tile("\n")
    blank = tile(" ")
    f = Folio((blank, ret, ret, blank, drawing()))
    assert s.sheet(f).count(b"<br>") == 2
    assert s.unpack(s.sheet(f)).fingerprint == f.fingerprint


def test_bounds_even_on_a_repeated_mark(monkeypatch):
    g = drawing()
    page = s.sheet(Folio((g, g, g)))
    monkeypatch.setattr(s, "MAX_DOCUMENT", 4)
    with pytest.raises(s.InvalidPage):
        s.unpack(page)
