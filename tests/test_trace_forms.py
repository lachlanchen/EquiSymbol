"""Test the public API on a one-entry volume without fitting a reader."""

import json
from dataclasses import replace
from io import BytesIO

from PIL import Image
import pytest

from radial.build_pocket import VOCAB
from radial.form_material import b64, pack, sha
from radial.form_ink import TITLES, print_cell
from radial.form_reader import Answer
from radial.stream_folio import Folio, Glyph, png
from radial.stream_ink_sheet import unpack
from radial.trace_forms import Edition, StreamCodec


def make():
    chars = TITLES + "? 水火"
    data = Image.new("L", (128, 128), 255)
    for i in range(49):
        data.putpixel((i, 30), 0)
    raw = png(data)
    info = dict(png=sha(raw), raster=sha(data.tobytes()))
    volume = dict(
        pins={},
        font=dict(chars=chars, tiles=pack(b"".join(print_cell(v) for v in chars))),
        labels=TITLES,
        book=dict(
            rows=[
                dict(head="水", names=[], fields=[None, 0, None, None, None, None], pron="", meaning="")
            ],
            refs=[info],
            art={sha(raw): b64(raw)},
        ),
    )
    return Edition(volume, StreamCodec.load(VOCAB))


def test_visible_lossless_after_address(tmp_path):
    edition = make()
    folio = edition.text("? 水")
    msg = edition.channel.encode(2, (4, 1, 0))
    original = edition.deliver(folio, packet=msg, typed="? 水")
    path = tmp_path / "r"
    original.save(path)
    assert json.loads((path / "selection.json").read_text())["heading"] == "水"
    assert (
        Folio.read((path / "glyphs.png").read_bytes())
        == unpack((path / "glyphs.html").read_bytes())
        == original.reply
    )
    assert len(original.reply) == 5 and original.reply.cells[3].width == 128
    assert [k["source"] is None for k in original.detail["fields"]] == [True, False, True]
    assert edition.codec.decode(original.detail["reading"]["ids"]) == "水"
    with pytest.raises(FileExistsError):
        original.save(path)
    with pytest.raises(ValueError):
        edition.deliver(folio, packet=msg[:-1])
    damaged = int.from_bytes(msg, "little") ^ ((1 << 79) - 1)
    damaged ^= sum(1 << (319 + 7 * k) for k in range(7))
    anonymous = edition.deliver(folio, packet=damaged.to_bytes(46, "little"))
    assert anonymous.detail["channel"]["corrected"] == [79] + [1] * 7
    assert original.reply == anonymous.reply and anonymous.detail["reading"] is None


def test_wrong_label_and_unknown_image():
    edition = make()
    ink = Glyph.from_image(Image.new("RGBA", (23, 24), (91, 131, 220, 0)), text="水", suggested="火")
    folio = Folio((ink,))

    class Spy:
        def predict(self, board, items):
            assert items == folio.strip_labels() and items.cells[0].text is None
            return Answer(0, None, (), True, None)

    edition.reader = Spy()
    blank = edition.deliver(folio, typed="水")
    assert blank.reply == folio.strip_labels()
    assert all(blank.detail[k] is None for k in ("heading", "authority", "reading", "exact_plate"))
    assert blank.detail["position"] == 0
    real = edition.text("水")
    assert edition.deliver(real, packet=blank.packet, typed="火").detail["reading"] is None
    pictured = Folio((replace(real.cells[0], text="火"),))
    assert edition.deliver(pictured, packet=blank.packet).detail["heading"] == "水"


def test_frame_and_unique_plate():
    e = make()
    q = e.text("? 水")
    photo, info = e.photo(Image.open(BytesIO(q.framed())))
    assert info["route"] == "frame" and photo == q
    image = Image.open(BytesIO(e.art(e.refs[0]["png"]))).convert("RGBA")
    shot, how = e.photo(image)
    assert how["route"] == "digital" and shot.cells[0].rgba == image.tobytes()
    got = e.deliver(shot, packet=e.channel.encode(0, (1,)))
    assert got.detail["exact_plate"]["stage"] == 1
    assert got.detail["heading"] is None and got.reply == shot
    image.putpixel((0, 0), (255, 255, 255, 254))
    assert e.identify(Glyph.from_image(image)) is None
    pick, info = e.photo(image, "single")
    assert pick.cells[0].rgba == image.tobytes()
    e.book["art"][e.refs[0]["png"]] = b64(b"another")
    with pytest.raises(ValueError):
        e.deliver(q, packet=e.channel.encode(2, (1,)))
