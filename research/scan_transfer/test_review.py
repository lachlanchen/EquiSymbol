"""Transport fixtures. These identify altered crops, without scoring a learned reader."""

import io
from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image

from equisymbol import scan_review as app, scan_plane as plane, scan_pixels
from equisymbol.scan import Sheet
from equisymbol.whole_page import Page


def example():
    a = np.full((315, 500), 241, "u1")
    a[7:27, 135:143] = a[13:29, 151:163] = 40
    a[13:19, 138:157] = 142
    f = io.BytesIO()
    Image.fromarray(a).save(f, "PNG")
    return f.getvalue()


def known(raw):
    d = plane.Document(
        np.array([2, plane.MISSING]),
        np.zeros((2, 5), dtype=np.int8),
        np.array([[135, 7, 143, 27], [147, 13, 163, 29]]),
        np.array([0, 0]),
    )
    sheet = Sheet(scan_pixels.picture(raw), None, d)
    page = Page(None, "scan", 1.0, sheet)

    def take(q):
        i = 0 if q == "first" else 1
        return dict(
            status="ok",
            stop="interval",
            start=i,
            end=i + 1,
            probability=1.0,
            **sheet.slice(i, i + 1),
        )

    page.ask = take
    return page


def mock(raw, empty=False, count=1):
    def open_image(s):
        if empty:
            raise ValueError("No visible line")
        return known(s)

    return SimpleNamespace(inventory=lambda: dict(parameters=count), open=open_image)


def test_retains_unknown(tmp_path):
    raw = example()
    out = tmp_path / "page"
    r = app.answer(
        mock(raw), "a" * 64, raw, ["first", "<script>alert(1)</script>"], out
    )
    assert r["length"] == 2 and len(r["page"]) == 1
    txt = (out / "index.html").read_text()
    assert (
        txt.count('class="box"') == 2
        and "<script" not in txt
        and "&lt;script&gt;" in txt
    )
    a, b = r["answers"]
    assert a["spelling"]["text"] == plane.NAMES[1]
    assert (out / a["spelling"]["field"]).is_file()
    assert b["spelling"]["text"] is None and "field" not in b["spelling"]
    assert b["source"]["fingerprint"] == b["answer"]["fingerprint"]
    for rec in (a, b):
        assert len(rec["locations"]) == 1
        original = app.field.Folio.read((out / rec["source"]["frames"][0]).read_bytes())
        assert original.cells[0] == plane.glyph(
            scan_pixels.picture(raw), rec["locations"][0]
        )
    assert r["answers"][0]["source"] != r["answers"][0]["answer"]
    with pytest.raises(FileExistsError):
        app.answer(mock(raw), "a" * 64, raw, ["first"], out)


def test_no_page(tmp_path):
    raw = example()
    r = app.answer(mock(raw, True), "a" * 64, raw, ["first"], tmp_path / "empty")
    assert r["length"] == 0 and r["answers"][0]["stop"] == "missing"
    assert set(r["files"]) == {"page.jpg", "index.html"}
    with pytest.raises(ValueError):
        app.coordinates([[0, 0, 501, 20]], (500, 315))
    assert app.coordinates([[0] * 4], (500, 315)) == ""


@pytest.mark.parametrize("q", ["first", "second"])
def test_independent_recovery(tmp_path, q):
    from .seal import recover
    from .emit import c

    raw = example()
    location = tmp_path / "image"
    report = app.answer(mock(raw, count=19_291_863), "a" * 64, raw, [q], location)
    pin = c.sha(location / "result.json")
    info = recover(location, raw, q, "a" * 64, pin)
    assert info["answer"] == report["answers"][0]["spelling"]["text"]
    assert info["unresolved"] == int(q != "first")
    (location / "index.html").write_bytes(b"incorrect label")
    with pytest.raises(ValueError):
        recover(location, raw, q, "a" * 64, pin)


def test_strata():
    from .grade import compare
    from .emit import s

    cases = []
    rows = []
    labels = {}
    previous = {}
    for name, lang, n in s.KINDS:
        for _ in range(n):
            i = len(cases)
            cases.append(dict(dataset=name, index=i, language=lang, id=i))
            labels[i] = ["Friday"]
            for side in s.PICTURES:
                rows.append(
                    dict(
                        index=i,
                        ordinal=len(rows),
                        id=i,
                        side=side,
                        camera="scan",
                        answer="FRIDAY"
                        if side == "original" and lang == "en"
                        else "Saturday",
                        unresolved=0,
                        stop="interval",
                        complete=True,
                        marks=6,
                        seconds=0.1,
                    )
                )
                for key in s.METHODS:
                    previous[i, side, key] = [0, 0.0]
    out, per = compare(rows, cases, previous, labels)
    assert len(per) == 320 and out["english"]["original"]["exact"] == 96
    assert out["english"]["differences"]["displaced"]["delta"]["exact"]["low"] == 1.0
    assert out["ZH_DocVQA"]["original"]["exact"] == 0
