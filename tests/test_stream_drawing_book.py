import json
import sqlite3
from types import SimpleNamespace
import zlib
import numpy as np
import pytest

from radial import stream_drawing_book as book
from radial.stream_example_bank import Observation
from radial.stream_open_sign import pack
from radial.stream_folio import Glyph
from research.stream_drawing_questions import donors, stage_pair, ask


def membership():
    db = sqlite3.connect(":memory:")
    db.execute("create table pages (name text primary key,payload blob) without rowid")
    for k in ["d", "a", "f", "b", "c"]:
        blob = zlib.compress(json.dumps(dict(head=k, sections=[], pictures=[], group="test")).encode())
        db.execute("insert into pages values(?,?)", (k, blob))
    return SimpleNamespace(db=db)


def test_addresses_have_no_literal_labels():
    s = membership()
    try:
        bins = book.addresses(s, ["b", "a", "F", "d", "?", "C"])
        assert np.frombuffer(bins, "<u4").tolist() == [1, 0, 4, 3, book.UNKNOWN, 2]
        payload = book.fetch(s, bins)
        assert [book.Page.from_bytes(p).head if p else None for p in payload] == [
            "b",
            "a",
            "f",
            "d",
            None,
            "c",
        ]
        with pytest.raises(ValueError, match="pointer"):
            book.fetch(s, np.array([506], dtype="<u4").tobytes())
    finally:
        s.db.close()


def test_hypotheses_on_unwritten_drawings():
    s = membership()
    docs = book.fetch(s, book.addresses(s, ["b", "a", "?"]))
    s.db.close()
    z = np.eye(3, 128, dtype=np.float32)
    frozen = SimpleNamespace(training=False)
    b = book.Book(frozen, pack(z).tobytes(), 0.83, docs)

    def signal(v, pp=0.99):
        orig = Glyph(3, 3, b"\x46\x11\x45\x00" * 9)
        return Observation(orig, (0, 0, 3, 3), v, tuple([pp] + [0.0] * 6 + [1.0 - pp, 0.0]))

    assert b.locate(signal(z[1])).page.head == "a"
    assert b.locate(signal(z[0])).page.head == "b"
    assert b.locate(signal(z[0], 0.15)).status == "outside"
    assert b.locate(signal(z[0], 0.55)).status == "low_confidence"
    assert b.locate(signal(z[2])).status == "no_article"
    assert b.locate(signal(None)).status == "blank"
    assert b.locate(signal(z[2])).page is None
    with pytest.raises(ValueError):
        b.page_at(-1)
    b = book.Book(frozen, pack(z[[0, 0, 1]]).tobytes(), 0.0, docs)
    assert b.locate(signal(z[0])).status == "ambiguous"
    with pytest.raises(ValueError):
        book.Book(frozen, pack(z).tobytes(), np.nan, docs)


def test_two_other_periods_in_opposite_orders():
    photos = [{"stage": k} for k in ("oracle", "seal", "clerical")]
    order = stage_pair({"sha": "zero", "stage": 0}, photos)
    assert sorted(order) == [1, 2]
    qs = ask(0, photos, order)
    assert qs[0][1] == qs[1][1][::-1]
    assert "oracle" not in qs[0][0] and "甲骨" not in qs[1][0]
    assert donors([dict(stage=v) for v in (2, 4, 1, 2, 4)]) == [3, 4, 3, 0, 1]
