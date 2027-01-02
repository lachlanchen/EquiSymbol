"""Addressing, optical evidence, and packed records for two interleaved questions."""

from types import SimpleNamespace
import pytest
from PIL import Image
from radial.stream_folio import Folio, Glyph
from equisymbol.paired_stream import PairedStrip
from equisymbol.reading_marks import field
from research.reading_marks import course


def digit(v):
    return Glyph.from_image(Image.new("L", (32, 32), v))


def tape(*values):
    ink = Folio(tuple(map(digit, values)))
    return PairedStrip(ink, ink)


def setup_engine(monkeypatch):
    monkeypatch.setattr(
        field, "name", lambda w, h, rgba: {250: " ", 40: "a"}.get(rgba[0])
    )
    codes = {" ": 1, "a": 2}
    grid = SimpleNamespace(codes=codes, glyphs=[None, digit(250), digit(40)])
    trie = dict(
        keys=[[], [], [], [], [1], [2], [1, 2]], scores=[0, 0, 0, -20, -5, -5, -1]
    )
    return field.Input(grid, trie)


def test_missing_mark_and_own_pixels(monkeypatch):
    engine = setup_engine(monkeypatch)
    page = tape(40, 23, 199, 250)
    q = tape(199, 40)
    row = engine.encode(page, q)
    assert row.keys.tolist() == [0, 2, 2, 0, 0, 1]
    assert (
        row.geometry[0, 8] == 255
        and row.geometry[3, 8] == 0
        and row.geometry[4, 8] == 255
    )
    assert row.unknown[:, 0, 0].tolist() == [56, 232, 56]
    view = engine.batch([row])
    assert view.optics.shape == (1, 6, 384)
    assert float(view.optics[0, 3, 0]) == pytest.approx(232 / 255)
    assert float(view.optics[0, 2, 0]) == pytest.approx(215 / 255)
    assert field.spell(page) == "a\ufffc\ufffc "
    address = field.region(4, 5)
    assert page.select(*field.cut(address, 2, 4)) == tape(199)
    assert field.spell(page.select(2, 3)) == "\ufffc"


def test_tape_limit_and_address():
    for left, right in ((1, 1), (-1, 1), (0, 97), (True, 3)):
        with pytest.raises(field.TooWide):
            field.region(left, right)
    assert field.cut(field.region(64, 160), 64, 96) == (0, 96)
    with pytest.raises(ValueError):
        field.cut(field.region(2, 3), 3, 5)
    with pytest.raises(ValueError):
        field.cut(field.region(5, 9), 3, 5)


def test_packed_layout(monkeypatch):
    engine = setup_engine(monkeypatch)
    page = tape(40, 250, 99, 250, 40)
    rows = [
        (engine.encode(page, tape(40)), 0),
        (engine.encode(page, tape(250, 40, 99)), 192),
    ]
    bits = course.arrays([rows])
    reread = course.load_paired(bits)
    assert len(reread) == 1
    a = engine.batch([r for r, _ in rows])
    b = engine.batch([r for r, _ in reread[0]])
    for x, y in zip(a, b, strict=True):
        assert x.equal(y)
    bits["index"][1, -1] = 0
    with pytest.raises(AssertionError):
        course.load_paired(bits)
    with pytest.raises(field.TooWide):
        engine.encode(tape(*([40] * 958)), tape(40, 40, 40))
