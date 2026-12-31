from threading import Event
from types import SimpleNamespace

import pytest

from equisymbol.day import styles, workbook
from equisymbol.day.desk import BadInput, Cancelled
from research.style_camera import replay
from research.style_camera.browser import printed


def request(**changes):
    return dict(
        dict(
            mode="lens",
            reader=styles.KEY,
            page=replay.field("中文"),
            question=replay.field("字？"),
            previous=None,
        ),
        **changes,
    )


def test_register_reader_locally():
    old = workbook.Desk().about()
    desk = styles.Desk()
    book = desk.about()["lens"]
    assert "styles" not in workbook.READERS
    assert book["default"] == old["lens"]["default"] == "cited"
    assert book["readers"]["styles"]["pin"] == styles.VERIFIED
    assert workbook.Desk().about() == old
    assert "七点" in printed()


def test_no_session_or_load_on_bad_input(monkeypatch):
    desk = styles.Desk()
    monkeypatch.setattr(styles, "load", lambda: pytest.fail("model loaded"))
    with pytest.raises(BadInput):
        desk.answer(request(previous=replay.field("wrong channel")))
    with pytest.raises(BadInput):
        desk.answer(request(key=3))
    with pytest.raises(BadInput):
        desk.answer(request(question=replay.field("")))
    stop = Event()
    stop.set()
    with pytest.raises(Cancelled):
        desk.answer(request(), cancel=stop)


def test_replacement_and_reuse(monkeypatch):
    constructed = []

    def restore():
        constructed.append(1)
        return SimpleNamespace(id=len(constructed))

    def respond(name, engine, page, ask, prior, record, cancel):
        assert name == "printed" and engine.id == 1 and prior is None
        return dict(verified_as_fixture=True)

    monkeypatch.setattr(styles, "load", restore)
    monkeypatch.setattr(workbook, "strip_answer", respond)
    monkeypatch.setattr(workbook, "restore", lambda name: SimpleNamespace(id=0))
    state = []
    desk = styles.Desk()
    for _ in range(2):
        out = desk.answer(request(), state.append)
        assert (
            out["native"] and out["verified_as_fixture"] and out["reader"] == "styles"
        )
    assert state == ["restore", "read", "read"]
    assert desk.load("cited") and desk.engine.id == 0
    assert desk.load("styles") and desk.engine.id == 2
    assert not desk.load("styles")


def test_changed_sources_stay_closed(monkeypatch):
    monkeypatch.setattr(styles, "ANSWER", "0" * 64)
    with pytest.raises(ValueError, match="answer model"):
        styles.load()
