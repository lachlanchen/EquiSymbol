"""Exercise the actual public transport on a synthetic book without loading fitted state."""

from base64 import b64encode
from io import BytesIO
import json
import pytest
from PIL import Image, ImageDraw
from equisymbol import timeline as app
from equisymbol.visual_dialogue import shape_names as s, visual_order as o, volume as v
from research.illustrated_order import browser as web


class Dummy:
    def read(self, image, x, y):
        return s.Reading("Z", 1.0, 0.0, False, 17, 20, 1)


def fixture(monkeypatch):
    slots = []
    for index in range(4):
        image = Image.new("RGB", (21, 22), "white")
        ImageDraw.Draw(image).line((index, 1, index + 4, 17), fill="black", width=3)
        slots.append(
            v.Slot(
                "figure",
                f"Source {index}",
                o.Glyph.from_image(image),
                ({"source": "Fixture"},),
            )
        )
    t = v.Table("Z", tuple(slots))
    monkeypatch.setattr(app.core.library, "read_page", lambda *_: (t, "opened"))
    abc = Dummy()
    reader = app.core.Reader(None, None, abc, {})

    def interpret(image):
        w = o.f.Where(24.0, 18.0, 0.8, 0.6)
        b, g = o.f.extract(image, w.x, w.y)
        return o.Question(
            o.subject.Point(w, b, g, abc.read(image, 0, 0)), (0.6, 0.1, 0.3)
        )

    def view(table):
        return (
            *table.render(),
            o.Sheet(
                ("x",) * 4,
                tuple(z.ink.digest for z in slots),
                ((1.0, 0.0), (-1.0, 5.0), (1.0, 1.0), (1.0, -1.0)),
            ),
        )

    monkeypatch.setattr(reader, "interpret", interpret)
    monkeypatch.setattr(reader, "order", view)
    return reader


def test_pixels(monkeypatch):
    reader = fixture(monkeypatch)
    desk = app.ArchiveDesk(reader, dict(approved=False), None)

    def send(q, m="explicit"):
        return json.loads(
            json.dumps(desk.submit(dict(op="timeline", mode=m, question=q)))
        )

    question = "What came first for Z?"
    item = send({"text": question})
    assert item["record"]["reply"]["rows"] == [4, 1, 3]
    raw = web.check(item, question)
    for q in (
        dict(eqg=item["files"]["question.eqg"]),
        dict(tokens=dict(vocabulary="native", ids=web.vocabulary().encode(question))),
    ):
        web.same(item["record"], send(q)["record"])
    bad = send(dict(text=question), "optical")
    assert "answer.eqg" not in web.check(bad, question)
    b = BytesIO()
    Image.open(BytesIO(raw["question.png"])).convert("RGB").save(b, format="JPEG")
    img = send(dict(image=b64encode(b.getvalue()).decode()))
    assert "focus.png" in web.check(img, b.getvalue())
    img["files"]["answer.eqg"] = item["files"]["focus.eqg"]
    with pytest.raises(AssertionError):
        web.check(img, b.getvalue())


def test_input_limits():
    for value in (
        {},
        {"text": "  "},
        {"text": "hello", "image": ""},
        {"text": "z" * 257},
        {"tokens": {"ids": [0]}},
    ):
        with pytest.raises(ValueError):
            app.feed(value)
