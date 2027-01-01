"""Digital and unencoded inputs use precisely the same marks across the public interface."""

import json

import pytest
from PIL import Image

from equisymbol import glass_stream as gs, glyphs, paragraph_png as png
from equisymbol.day import reading_room as room, read_cells, paragraphs
from radial.stream_folio import Folio, Glyph, PAPER


def never():
    raise AssertionError("No camera for a digital or already segmented input")


def test_colour_is_part_of_the_address():
    im = Image.new("RGBA", (10, 3), PAPER)
    im.putpixel((0, 0), (255, 0, 0, 255))
    im.putpixel((2, 0), (0, 130, 0, 255))
    im.putpixel((4, 0), (255, 0, 0, 255))
    im.putpixel((6, 0), (255, 0, 0, 254))
    assert im.convert("L").getpixel((0, 0)) == im.convert("L").getpixel((2, 0))
    rects = [(0, 0, 1, 1), (2, 0, 4, 3), (4, 0, 5, 2), (6, 0, 7, 3), (7, 1, 8, 3)]
    assert gs.concordance([("a", (im, rects)), ("b", (im, rects[:1]))]) == dict(
        a=[1, 2, 1, 3, 0], b=[1]
    )


def test_unencoded_and_repeated_ink(tmp_path, monkeypatch):
    monkeypatch.setattr(room, "camera", never)
    im = Image.new("RGBA", (39, 29), PAPER)
    im.putpixel((24, 3), (36, 120, 221, 200))
    g = Glyph.from_image(im, text="A")
    src = Folio((g, g))
    eye = read_cells.Eye()
    original = eye.read(src)
    assert original.observed.text is None and original.proposed.ids is None
    assert original.observed.ink == src.strip_labels()
    assert original.record["same_shape"] == {"page": [1, 1], "answer": [1, 1]}
    original.save(tmp_path / "opaque")
    with pytest.raises(FileExistsError):
        original.save(tmp_path / "opaque")
    assert original.page and png.load(original.page) == original.proposed.ink
    for s in (
        original.page,
        original.proposed,
        original.observed.eqg,
        tmp_path / "opaque/observed.eqg",
    ):
        other = eye.read(s)
        assert (
            other.proposed.eqg == original.observed.eqg
            and not other.record["camera_used"]
        )
    assert eye.desk.engine is None


def test_four_ways(monkeypatch, tmp_path):
    monkeypatch.setattr(room, "camera", never)
    eye = read_cells.Eye()
    expected = eye.read("Have 水")
    assert expected.observed.text == "Have 水" and expected.proposed.ids
    assert expected.observed.eqg == expected.proposed.eqg
    for source in (list(expected.proposed.ids), expected.observed.eqg, expected.page):
        z = eye.read(source)
        assert z.record["changed"] == [] and z.proposed.eqg == expected.observed.eqg
    assert eye.desk.engine is None
    root = tmp_path / "letters"
    assert read_cells.convert(["--text", "Have 水", "--out", str(root)]) == 0
    meta = json.loads((root / "reading.json").read_bytes())
    assert (root / "proposed.eqg").read_bytes() == expected.observed.eqg
    assert not (root.stat().st_mode & 0o077)
    assert all(
        glyphs.digest((root / k).read_bytes()) == v for k, v in meta["files"].items()
    )


def test_isolation():
    v = room.Desk(first=room.KEY)
    config = v.about()["lens"]
    assert config["default"] == room.KEY
    assert {"across", "linked", "history", "glance", "unified", room.KEY} <= config[
        "readers"
    ].keys()
    assert room.KEY not in paragraphs.Desk().about()["lens"]["readers"]
    with pytest.raises(room.BadInput):
        v.answer(
            {
                "reader": room.KEY,
                "mode": "lens",
                "page": glyphs._input("Read"),
                "question": glyphs._input("Now?"),
            }
        )
    assert v.engine is None
    js = room.assets()["/lens.js"]
    assert js.count("    marks.inspect(ctx,view);") == 1
    assert "inspect:highlight" in js and "function inspect(ctx," not in js
    assert js.count("  boot();") == 1
    assert "delete data.question;" in js and "across.verify" in js
    with pytest.raises(ValueError):
        gs.read("alien", "", never)


def test_reject_packet_drift():
    raw = room.Desk().answer(
        {"mode": "lens", "reader": room.KEY, "page": glyphs._input("100")}
    )
    assert raw["camera_used"] is False and raw["changed"] == []
    with pytest.raises(ArithmeticError):
        read_cells.Cells.receive(dict(raw, changed=[0]))
    with pytest.raises(ValueError):
        read_cells.Cells.receive(dict(raw, reader="across"))
    raw["blobs"][raw["strips"]["page"]["png"]] = "AAAA"
    with pytest.raises(ArithmeticError):
        room.label_matches(raw)


def test_two_visual_streams_one_file(tmp_path, monkeypatch):
    from equisymbol.paired_stream import PairedStrip

    monkeypatch.setattr(room, "camera", never)
    eye = read_cells.Eye()
    a, b = (eye.read(x) for x in ("0米", "O米"))
    assert a.paired is None
    pair = PairedStrip(a.observed.ink, b.proposed.ink)
    r = eye.read(pair.eqr)
    assert r.observed.ink == a.observed.ink and r.proposed.ink == b.proposed.ink
    assert (
        r.record["changed"] == [0]
        and r.record["same_shape"]["answer"][1] == r.record["same_shape"]["page"][1]
    )
    assert r.paired == pair.eqr and not r.record["camera_used"]
    r.save(tmp_path / "saved")
    assert eye.read(tmp_path / "saved/both.eqr").paired == pair.eqr
    assert eye.desk.engine is None


def test_questions_use_right_layer_and_keep_left_crop(monkeypatch):
    from types import SimpleNamespace
    from equisymbol.day import aligned
    from equisymbol.paired_stream import PairedStrip
    from equisymbol.reading_session import _Fixed
    from equisymbol.visible_reply import Carrier
    from radial.ilm.tokens import lexicon

    monkeypatch.setattr(room, "camera", never)
    eye = read_cells.Eye()
    a, b, c, d = (eye.read(x).proposed for x in ("aO", "a0", "Q", "?"))
    src = PairedStrip(a.ink, b.ink)
    q = PairedStrip(c.ink, d.ink)

    class Fake:
        def open(self, incoming):
            assert incoming == b.eqg
            return SimpleNamespace(n=2, photo=False, field=_Fixed(b.ink, b.ink))

        def read(self, paper, question):
            assert question == d.eqg
            ask = Carrier.receive(lexicon(), question).ink
            return None, SimpleNamespace(question=ask, original=paper.field), None

    _, v, cap = aligned.Aligned(Fake()).read(src.observation(), q.observation())
    assert cap.stream(0, 1) == c.ink
    assert v.original.stream(0, 2) == a.ink
    assert v.original.stream(0, 2, proposed=True) == b.ink
    assert v.original.stream(1, 2) == a.select(1, 2).ink
    assert v.original.region(1, 2) == src.observation().region(1, 2)
    row = dict(
        mode="lens",
        reader="unified",
        page=glyphs._input(src.eqr),
        question=glyphs._input(q.eqr),
        previous=None,
    )
    assert aligned.supplied(row)
    assert aligned.supplied(dict(row, page=glyphs._input("text")))
    assert not aligned.supplied(dict(row, reader="history"))
    assert not aligned.supplied(
        dict(row, page=glyphs._input("text"), question=glyphs._input("text"))
    )
    with pytest.raises(room.BadInput):
        eye.desk.answer(dict(row, previous=glyphs._input(c.eqg)))
    with pytest.raises(room.BadInput):
        eye.desk.answer(dict(row, page=glyphs._input(src.eqr[:-1])))
    assert eye.desk.engine is None


def test_keep_browser_compression_of_unnamed_shapes(monkeypatch):
    from pathlib import Path
    from equisymbol.paired_stream import pack

    monkeypatch.setattr(room, "camera", never)
    sample = (
        Path(__file__).resolve().parents[1]
        / "evidence/stream-v1/reopened-answers/desktop.eqg"
    ).read_bytes()
    eye = read_cells.Eye()
    r = eye.read(sample)
    assert r.observed.text is r.proposed.ids is None
    assert r.observed.eqg == r.proposed.eqg == sample
    digital = eye.read("樊樊").proposed.eqg
    for both in (pack(sample, digital), pack(digital, sample), pack(sample, sample)):
        pair = eye.read(both)
        assert pair.paired == both
        assert pair.record["camera_used"] is False
