"""Check wire boundaries without any trained model or examples from the corpus."""

from copy import deepcopy
import json

import pytest
from radial.stream_folio import Folio, Glyph
from equisymbol import glyphs
from equisymbol.day import linked_run as app, reader, workbook
from equisymbol.linked_question import marks, packet


def record(q, declined=False):
    forms = workbook.Record()
    forms.add("page", marks("1"))
    forms.add("question", q)
    if not declined:
        forms.add("answer", marks("1"))
    return dict(
        native=True,
        reader=reader.KEY,
        release=reader.PIN,
        offered_previous=False,
        used_previous=False,
        action="declined" if declined else "quote",
        strips=forms.strips,
        blobs=forms.blobs,
        locations=[] if declined else [dict(kind="quote", start=0, stop=1)],
    )


def test_decline_does_not_make_a_new_request(monkeypatch):
    session = app.Reader()
    monkeypatch.setattr(
        session, "ask", lambda *_: pytest.fail("unexpected second reading")
    )
    assert session.follow("next", app.receive(record(marks("Q"), True))) is None
    assert session.desk.engine is None


def test_unknown_strip_is_a_drawing(monkeypatch, tmp_path):
    session = app.Reader()
    unknown = Glyph(2, 1, bytes.fromhex("6a0d20ff00faeaff"))
    strip = packet(Folio((unknown, *marks("水").cells)))
    path = tmp_path / "ink.eqg"
    path.write_bytes(strip)
    monkeypatch.setattr(session, "ask", lambda p, q: app.receive(record(marks(q))))
    later = session.follow("1", path, before="A ", after="?")
    assert later.strips["question"].ink.cells[2] == unknown
    assert later.strips["question"].text is None
    insert = later.record["insert"]
    assert (insert["start"], insert["stop"]) == (2, 4) and insert[
        "answer"
    ] == glyphs.digest(strip)
    root = later.save(tmp_path / "out")
    assert not (root / "question.txt").exists()
    assert (root / "answer.txt").read_text() == "1"
    assert root.stat().st_mode & 0o077 == 0
    assert json.loads((root / "record.json").read_bytes())["insert"] == insert
    with pytest.raises(ValueError):
        session.follow("1", b"this is not an EQG")
    with pytest.raises(ValueError):
        session.follow("1", path, after="x" * 255)


def test_changed_ink_is_rejected(monkeypatch):
    session = app.Reader()
    monkeypatch.setattr(session, "ask", lambda *_: app.receive(record(marks("1"))))
    with pytest.raises(ArithmeticError):
        session.follow("p", packet(marks("2")))


def test_check_every_source():
    data = record(marks("Q"))
    assert app.receive(data).answer.text == "1"
    for change in (dict(release="bad"), dict(used_previous=True), dict(native=False)):
        with pytest.raises(ValueError):
            app.receive({**data, **change})
    with pytest.raises(ArithmeticError):
        app.receive({**data, "locations": [dict(start=0, stop=2, kind="quote")]})
    new = deepcopy(data)
    new["strips"]["page"] = data["strips"]["question"]
    with pytest.raises(ArithmeticError):
        app.receive(new)


def test_no_clobber_and_unambiguous(tmp_path):
    for request in (
        ["--question", "x", "--before", "A"],
        ["--question", "x", "--reuse", "y"],
        ["--reuse", "x", "--then", "p"],
        ["--question", "x", "--then-number", "2"],
        ["--question", "x", "--out", str(tmp_path)],
    ):
        with pytest.raises(SystemExit) as exc:
            app.run(["--out", str(tmp_path / "new"), "--page", "A", *request])
        assert exc.value.code == 2
    assert not (tmp_path / "new").exists()
