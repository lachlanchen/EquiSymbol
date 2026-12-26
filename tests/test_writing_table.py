"""Request isolation and the optional visual writing control."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as Obj
import shutil
import subprocess

import pytest

from equisymbol import writing_table as table


class Alphabet:
    def __init__(self, view, frame):
        self.app = view
        self.spec = {"weights": "012345", "trainable": 12}
        self.model = Obj(mode=frame)
        self.calls = []

    def respond(self, request, **options):
        self.calls.append((request, options))
        return request, True


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr(table.marks, "Reader", Alphabet)
    study = Obj(
        reader=Obj(
            _gate=object(), _desk=object(), columns=None, library=Obj(regular=object())
        ),
        about=dict(components={"base": 20}, parameters=20),
        illustrate=lambda request, **opts: ("usual", request),
        write=lambda: "other",
    )
    return table.Reader(study, "page")


def request(**update):
    return (
        dict(op="write", mode="illustrate", arm="original", alphabet="page", limit=192)
        | update
    )


def test_frame_and_research_library(model):
    assert model.about["parameters"] == 32
    assert model._study.about["parameters"] == 20
    assert model.alphabet.app.library is model._study.reader.library.regular
    assert model.write() == "other"
    assert model.alphabet.app._gate is model._study.reader._gate


def test_exclusive(model):
    options = dict(page=None, caption="spelling", shelf=True)
    packet = object()
    msg = request()

    def send(key, body, callback):
        assert "alphabet" not in body
        assert (
            model.illustrate(packet, arm=body["arm"], limit=body["limit"], **options)
            is packet
        )
        with ThreadPoolExecutor(1) as pool:
            out = pool.submit(model.illustrate, packet, arm="original", limit=128)
            assert out.result() == ("usual", packet)
        return {"answer": {"trace": {"status": "sent"}}}

    result = model.on_request(send, "demo", msg, None)
    assert msg == request()
    assert result["answer"]["arm"] == "Page"
    trace = result["answer"]["trace"]
    assert trace["status"] == "sent"
    assert trace["alphabet"]["limit"] == 96
    assert trace["alphabet"]["fallback"]
    assert model.alphabet.calls == [(packet, dict(options, limit=96))]
    assert model.illustrate(packet, arm="original", limit=256) == ("usual", packet)


def test_recover_after_error(model):
    def fail(*args):
        assert model.illustrate("a", arm="original", limit=16) == "a"
        raise ValueError("aborted reader")

    with pytest.raises(ValueError, match="aborted"):
        model.on_request(fail, "one", request(), None)
    assert model.illustrate("b", arm="original", limit=8) == ("usual", "b")
    assert (
        model.on_request(lambda *args: "hello", "x", {"op": "hello"}, None) == "hello"
    )


@pytest.mark.parametrize(
    "bad",
    [
        dict(arm="ink"),
        dict(op="hello"),
        dict(mode="ask"),
        dict(mode="evidence"),
        dict(autobook=True),
        dict(follow=True),
        dict(alphabet="index"),
        dict(alphabet=True),
        dict(limit=True),
        dict(limit=0),
        dict(limit=513),
        dict(limit=1.2),
    ],
)
def test_bad_turn(model, bad):
    with pytest.raises(ValueError):
        model.on_request(
            lambda *a: pytest.fail("dispatched"), "x", request(**bad), None
        )
    assert model.alphabet.calls == []


def test_surface():
    for enabled in (False, True):
        src = table.controls(table.table.script(enabled))
        assert src.count(b"function alphabetControls(") == 1
        assert src.count(b"alphabet:ui.model.alphabet.frame") == 1
        if shutil.which("node"):
            subprocess.run(["node", "--check"], input=src, check=True)
        with pytest.raises(RuntimeError):
            table.controls(src + src)
