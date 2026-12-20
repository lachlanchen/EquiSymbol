from types import SimpleNamespace
from zipfile import ZipFile
import io

import pytest
from PIL import Image

from test_illustrated_order import table
from research.reading_intention import close as q
from equisymbol.visual_dialogue import chronology as e, intention, visual_order as o


def view(t):
    image, boxes = t.render()
    receipt = o.Sheet(
        ("a", "b", "c"),
        tuple(row.ink.digest for row in t.rows),
        ((1.0, 0.2), (1.0, 0.6), (-1.0, 1.0)),
    )
    return image, boxes, receipt


def test_signed_release_and_raw_ink():
    t = table()
    first = e.write(t, view(t), False)
    second = e.write(t, view(t), True)
    assert first.rows == (2, 1) and second.rows == (1, 2)
    assert first.packet.ink.cells == second.packet.ink.cells[::-1]
    with pytest.raises(ValueError):
        e.write(t.rotated(), view(t), False)
    with ZipFile(io.BytesIO(), "w") as z:
        log = q.Archive(z)
        a = log.record(first)
        b = log.record(second)
        assert a == log.record(first)
        assert log.hits == 3 and len(log.seen) == 2
        assert q.read(a, z).cells == first.packet.ink.cells
        with pytest.raises(ValueError):
            q.read({**b, "marks": a["marks"]}, z)


def test_issue_without_real_subject(monkeypatch):
    mock = [dict(rank="r", group="fresh", subject="H", picture="000", i=0)]
    opened = []

    def book(_, shelf, rank, head, archive):
        opened.append(head)
        return dict(status="opened" if head else "no_title", subject=head, views={})

    monkeypatch.setattr(q, "make", book)
    held = dict(local=None, checked="B")
    arms = {
        k: dict(action="ordinary", reverse=False)
        for k in ("convolution", "photo", "meaning")
    }
    arms["meaning"] = {"action": "reverse", "reverse": True}
    replies, items = q.assemble(
        None, None, mock, [dict(titles=held, actions=arms)], None
    )
    assert opened == [None, "B", "H"] and len(items) == 3
    picks = replies[0]["choices"]
    assert picks["meaning"] == dict(asked=True, reverse=True, slot=1)
    assert picks["photo"]["slot"] == picks["convolution"]["slot"] == 1
    assert not picks["convolution"]["asked"]
    assert picks["local"]["slot"] == 0
    assert replies[0]["supplied"] == 2


def test_exposed_direction_does_not_force_index(monkeypatch):
    from threading import RLock

    model = SimpleNamespace(lock=RLock())
    books = SimpleNamespace(model=model)
    vote = intention.Decision((0.6, 0.1, 0.3))
    head = SimpleNamespace(training=False, decide=lambda _: [vote])
    interp = e.Interpreter(books, head, SimpleNamespace(training=False))
    monkeypatch.setattr(e, "prefix", lambda *_: (None, None))
    assert interp.ask(Image.new("RGB", (128, 80))).state == "ordinary"
    assert (
        interp.ask(Image.new("RGB", (400, 820)), explicit=True).state == "heading_size"
    )
