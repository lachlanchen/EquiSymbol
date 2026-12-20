"""A visible original, a missing page and a successful decision."""

from dataclasses import replace
import json
import threading
from types import SimpleNamespace
from PIL import Image
import pytest

from equisymbol import ask_books
from equisymbol.visual_dialogue import consult as c, subject, reading as r
from tests.test_consultation import one
from radial.stream_folio import Glyph


def desk(monkeypatch, *, found):
    sheet = c.volume.Table("cloud", (one("sky", "meaning"), one("Latin", "language")))
    head = subject.Head(c.Carrier.make(c.lexicon(), r.take("cloud").glyphs), "cloud")
    q = "Describe cloud"
    eye = SimpleNamespace(first=lambda v: (subject.Point(None, None, None, None), head))
    model = SimpleNamespace(proc=1, detector=2, lock=threading.RLock(), about={})
    active = c.Books.__new__(c.Books)
    active.parent = SimpleNamespace(book=None)
    active.model, active.eye = model, eye
    active.about = {"index": {}}
    monkeypatch.setattr(c.session, "show", lambda p, d, v, limit: v)
    monkeypatch.setattr(
        c.library,
        "read_page",
        lambda b, t: (sheet, "opened") if found else (None, "unavailable"),
    )
    monkeypatch.setattr(c.layout, "read", lambda d, img: c.layout.Page.take(img, ()))
    return active, q


def test_no_guess(monkeypatch):
    reader, question = desk(monkeypatch, found=False)
    discover, answer = reader.ask(question)
    assert answer is None
    rec, b = ask_books.export(reader, discover, answer)
    assert (
        "answer.eqg" not in b and rec["stop"] == "unavailable" and rec["text"] is None
    )
    json.dumps(rec, allow_nan=False)


def test_original_rows(monkeypatch):
    reader, q = desk(monkeypatch, found=True)
    seen = []

    def answer(model, value, **kw):
        seen.append(kw["page"])
        return value

    monkeypatch.setattr(r, "ask", answer)
    opening, reply = reader.ask(q)
    assert reply == r.take(q) and seen == [opening.sheet]
    rec, data = opening.export()
    cells = r.opaque(data["rows.eqg"])
    assert len(cells) == len(rec["rows"]) == 2
    again = r.restore({k[6:]: b for k, b in data.items() if k.startswith("entry/")})
    assert again == opening.sheet
    assert tuple(x.ink for x in opening.table.rows) == cells.cells
    with pytest.raises(ArithmeticError):
        replace(opening, boxes=opening.boxes[::-1]).export()
    with pytest.raises(ValueError):
        replace(opening, status="absent")
    other = Glyph.from_image(Image.new("RGB", (11, 11), "red"))
    with pytest.raises(ValueError):
        opening.table.receive(other)

    def export(model):
        sent = {"page/" + k: v for k, v in opening.sheet.assets().items()}
        return {"model": model.about}, dict(sent, **{"page.png": data["entry.png"]})

    note, allfiles = ask_books.export(
        reader, opening, SimpleNamespace(page=opening.sheet, export=export)
    )
    assert allfiles["reference/rows.eqg"] == data["rows.eqg"]
    assert set(allfiles) == set(note["files"])
    json.dumps(note, allow_nan=False)
