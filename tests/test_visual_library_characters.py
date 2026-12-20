"""The optional local dictionary does not join or alter the research edition."""

from collections import Counter
from io import BytesIO
import json

import numpy as np
import pytest
from PIL import Image

from equisymbol.visual_dialogue import characters as ch
from research.visual_library import characters as build


def test_mean_cosine():
    rng = np.random.default_rng(312)
    for n in (1, 2, 3, 4, 11, 100):
        bits = rng.integers(0, 256, (n, 128), np.uint8)
        rows = [(i, s.tobytes()) for i, s in enumerate(bits)]
        unpacked = np.unpackbits(bits, axis=1).astype(float)
        unit = unpacked / (np.linalg.norm(unpacked, axis=1)[:, None])
        scores = (unit @ unit.T).mean(axis=1)
        assert scores[build.medoid(rows)] == pytest.approx(
            max(scores), abs=1e-14, rel=0
        )
    assert build.medoid([({}, b"\x01"), ({}, b"\x02")]) == 0
    assert build.medoid([({}, b"\x01"), ({}, b"\x02"), ({}, b"\x03")]) == 2
    with pytest.raises(ValueError):
        build.medoid([({}, b"\x01"), ({}, b"\0")])
    with pytest.raises(ValueError):
        build.medoid([({}, b"\x01"), ({}, b"\x02\x04")])


class Ordinary:
    def lookup(self, head, field="entry"):
        return f"first {head}" if field == "entry" else None

    def picture(self, item):
        return b"original"

    def close(self):
        self.closed = True


def test_extra(tmp_path):
    stat = Counter()
    raw = b"\x04" + bytes(511)
    raw2 = b"\x40" + bytes(127)
    rows = [
        ("禾", "oracle", "Hanziyuan", dict(label="a"), raw2),
        ("禾", "seal", "Hanziyuan", dict(label="b"), raw2),
        ("禾", "oracle", "glyphs/evobc_oracle.parquet", dict(glyph="c"), raw),
    ]
    tiles = tmp_path / "pictures.bits"
    with tiles.open("wb") as out:
        marks = build.pictures(rows, out, stat)
    assert [item["size"] for item in marks["禾"]] == [512, 128]
    index = build.create(tmp_path, {}, marks, stat)
    art = build.file_hash(tiles)
    assert build.verify(tmp_path, index, art, {}, marks) == 2
    record = tmp_path / "edition.json"
    record.write_text(
        json.dumps(
            dict(
                index=index,
                tiles=art,
                format=ch.FORMAT,
                use="private interactive reference",
            )
        )
    )
    pin = build.file_hash(record)
    old = Ordinary()
    book = ch.Characters.open(old, pin, tmp_path)
    assert book.lookup("cold") == "first cold"
    assert book.lookup("禾苗") == "first 禾苗"
    assert book.lookup("方") == "first 方"
    assert book.lookup("禾", "bad") is None
    assert book.picture({"source": "Hanziyuan"}) == b"original"
    page = book.lookup("禾")
    assert page.head == "禾"
    assert page.pictures == tuple(marks["禾"])
    for addr, original in zip(page.pictures, (raw, raw2), strict=True):
        bits = Image.open(BytesIO(book.picture(addr))).tobytes()
        assert bytes(255 - x for x in bits) == original
    book.close()
    assert old.closed
    with pytest.raises(ValueError):
        ch.Characters.open(old, "other", tmp_path)
    tiles.write_bytes(raw2 + raw)
    with pytest.raises(ValueError):
        ch.Characters.open(old, pin, tmp_path)


def test_nonassigned():
    assert not build.eligible(chr(0xE83B))
    assert not build.eligible(" ")
    assert not build.eligible("禾苗")
    assert build.eligible("禾")
