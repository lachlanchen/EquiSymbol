"""The quick reader is an explicit action. Never substitute it for a failed call."""

from contextlib import contextmanager
from types import SimpleNamespace as Obj
import sys

import pytest

from tools.ready_studio.runtime import Ready
from tools.ready_studio import install, page


@pytest.fixture()
def service(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "equisymbol.studio_ink.desk",
        Obj(
            MODES=("answer", "read", "work", "translate", "number"),
            LAYOUTS=("rows", "columns", "strokes"),
        ),
    )
    events = []
    active = []

    @contextmanager
    def factory(writer):
        assert not active
        events.append(("create", writer))
        if writer and instance.busy:
            raise ValueError("The project GPU is busy")

        def submit(*args, **kwargs):
            events.append(("use", args[1]))
            return Obj(report={})

        active.append(writer)
        try:
            yield Obj(submit=submit)
        finally:
            assert active.pop() is writer
            events.append(("close", writer))

    def quick(app, p, q, layout):
        events.append(("quote", layout))
        return Obj(report={})

    instance = Ready(factory, "ink", quick)
    instance.busy = False
    yield instance, events
    instance.close()
    assert not active


def test_quick_writer_quick(service):
    outer, events = service
    assert (
        outer.submit("p", "answer", "q", layout="quick-columns").report["path"]
        == "quick"
    )
    assert outer.submit("p", "read").report["writer_loaded"] is False
    assert outer.submit("p", "answer", "q").report["path"] == "writer"
    assert (
        outer.submit("p", "answer", "q", layout="quick-rows").report["path"] == "quick"
    )
    assert outer.submit("p", "translate").report["writer_loaded"]
    assert events == [
        ("create", False),
        ("quote", "columns"),
        ("use", "read"),
        ("close", False),
        ("create", True),
        ("use", "answer"),
        ("quote", "rows"),
        ("use", "translate"),
    ]


def test_conflict_no_replacement(service):
    outer, events = service
    outer.busy = True
    outer.submit("p", "read")
    with pytest.raises(ValueError, match="unavailable"):
        outer.submit("p", "answer", "q")
    assert events == [
        ("create", False),
        ("use", "read"),
        ("close", False),
        ("create", True),
    ]
    assert (
        outer.submit("p", "answer", "q", layout="quick-rows").report["writer_loaded"]
        is False
    )
    outer.busy = False
    outer.submit("p", "number")
    assert events[-1] == ("use", "number")


@pytest.mark.parametrize(
    "operation,question,layout,temp",
    [
        ("answer", None, "quick-rows", False),
        ("translate", "q", "quick-columns", False),
        ("answer", "q", "quick-strokes", False),
        ("answer", "q", "quick-rows", True),
        ("x", None, "rows", False),
        ("answer", None, "rows", False),
        ("answer", "q", [], False),
        ("read", None, "quick-rows", False),
    ],
)
def test_malformed(service, operation, question, layout, temp):
    outer, events = service
    with pytest.raises(ValueError):
        outer.submit("p", operation, question, layout=layout, temporary=temp)
    assert not events


def test_close(service):
    outer, events = service
    outer.submit("p", "work")
    outer.close()
    with pytest.raises(RuntimeError):
        outer.submit("p", "read")
    assert events == [("create", True), ("use", "work"), ("close", True)]


def test_wrong_materials():
    with pytest.raises(ValueError):
        install.launcher(b"unknown")
    with pytest.raises(ValueError):
        page.script(b"unknown")
