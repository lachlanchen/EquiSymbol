from threading import Event
from types import SimpleNamespace

import pytest

from equisymbol.day import reader, styles, workbook
from equisymbol.day.desk import BadInput, Cancelled
from research.number_desk import replay


def question(**changes):
    return dict(
        replay.request((None, None, "The page shows 2.", "How many?")), **changes
    )


def test_preserve_earlier_lenses():
    before = styles.Desk().about()["lens"]
    now = reader.Desk().about()["lens"]
    assert before["default"] == now["default"] == "cited"
    assert now["readers"].pop(reader.KEY)["pin"] == reader.PIN
    assert now == before and reader.KEY not in workbook.READERS
    assert "styles" in now["readers"]


def test_neither_hint_nor_history(monkeypatch):
    monkeypatch.setattr(reader, "Unified", lambda *_: pytest.fail("Unexpected restore"))
    desk = reader.Desk()
    for extra in (
        dict(previous={}),
        dict(operation="read"),
        dict(language="zh"),
        dict(question=None),
    ):
        with pytest.raises(BadInput):
            desk.answer(question(**extra))
    stop = Event()
    stop.set()
    with pytest.raises(Cancelled):
        desk.answer(question(), cancel=stop)


def test_answer_boundary_and_release(monkeypatch):
    seen = []

    def load(path, pin):
        assert path == reader.INDEX and pin == reader.PIN
        seen.append(path)

        def respond(page, q, record, cancel):
            assert page == "The page shows 2." and q == "How many?"
            return dict(action="declined")

        return SimpleNamespace(respond=respond)

    monkeypatch.setattr(reader, "Unified", load)
    monkeypatch.setattr(styles, "load", lambda: object())
    events = []
    desk = reader.Desk()
    for _ in range(2):
        reply = desk.answer(question(), events.append)
        assert reply["release"] == reader.PIN and reply["input"] == "text"
        assert reply["action"] == "declined" and "answer" not in reply["strips"]
    assert len(seen) == 1 and events == ["restore", "read", "read"]
    assert desk.load(styles.KEY)
    assert desk.load(reader.KEY) and len(seen) == 2


def test_failed_restore_cannot_reuse_a_different_reader(monkeypatch):
    desk = reader.Desk()
    monkeypatch.setattr(styles, "load", lambda: object())
    assert desk.load(styles.KEY)

    def broken(*_):
        raise ValueError("missing")

    monkeypatch.setattr(reader, "Unified", broken)
    with pytest.raises(ValueError, match="missing"):
        desk.answer(question())
    assert desk.key is desk.engine is None
