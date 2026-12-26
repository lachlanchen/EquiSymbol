"""Verify support, response units and negative controls without panel access."""

from types import SimpleNamespace
import numpy as np
from PIL import Image
from research.glyph_page import grade, pack, recount, write
from equisymbol.visual_dialogue import layout, fragment_page as f


def test_count_intervening_marks():
    pic = Image.new("RGB", (64, 32), "white")
    for x in range(0, 64, 7):
        pic.putpixel((x, 5), (0, 1, 255))
    page = layout.Page.take(pic, (layout.Place((0, 1, 8, 9), 0, 0.7),))
    stream = f.Stream.extract(page)
    rec = pack.counts(stream, page, pic)
    assert rec["word_area"] == 64 and rec["words"] == 1 and rec["fragments"] >= 2
    assert rec["charge"] <= rec["base"]


def test_both_and_comparison():
    rows = []
    for i in range(9):
        for j in range(2):
            row = dict(family=str(i), slot=j)
            for k, v in enumerate(write.VIEWS):
                row[v] = dict(
                    exact=bool((i + 3 * j * k) % 9 < 6),
                    clean=True,
                    stop="stop",
                    output=str(k),
                )
            rows.append(row)
    table = grade.summarize(rows)
    assert table["counts"]["complete"]["both"] == 6
    assert table["counts"]["words"]["both"] == 3
    assert recount.endpoints(rows, table) < 1e-14
    assert not table["sufficient"]
    assert recount.exact("reading", " 星   空", "close", ["星空"])
    assert recount.exact("book", "ＴIME", "stop", ["time"])
    assert not recount.exact("book", "time", "cap", ["time"])
    assert not recount.exact("reading", "one", "stop", ["ONE"])


def test_geometry_digest(monkeypatch):
    a = []
    model = object()

    def record(x, qs):
        assert x is model and qs == [77]
        a.append(1)
        return "check"

    monkeypatch.setattr(write, "position_digest", record)
    obj = SimpleNamespace(
        spelling=["a"],
        images=["i"],
        asks=["q"],
        turns=[{"variants": {write.MODE: 77}}],
        prompt=lambda x: x,
    )
    out = write.fingerprints(
        SimpleNamespace(model=model), obj, [[SimpleNamespace(i=0, key=write.MODE)]]
    )
    assert out["positions"] == write.digest(["check"]) and a == [1]
    assert write.stamp("a", "words") != write.stamp("a", "remainder")


def test_bootstrap_uses_whole_page():
    a = np.array([1, 1, 0, 1], dtype=bool)
    b = np.array([0, 1, 1, 0], dtype=bool)
    draws = np.array([[0, 3, 0, 3], [2, 2, 2, 2]])
    d = grade.compare(a, b, draws)
    assert d["change"] == 0.25 and d["gains"] == 2 and d["losses"] == 1
    assert d["low"] < 0 and d["high"] > 0
