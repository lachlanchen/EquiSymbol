"""A course checkpoint owns its history. Switching back must be explicit."""

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import RLock
from types import SimpleNamespace

import pytest
from equisymbol import glyph_table, learn_pages as lp, lesson_room as room


def test_reader_requires_completion(tmp_path):
    u = lp.Update(lp.State.initial(), "cpu")
    u.op.zero_grad(set_to_none=True)
    (u.z.sin().square().sum()).backward()
    u.finish(["0" * 64])
    s = u.snapshot()
    a, b = tmp_path / "boundary", tmp_path / "end"
    lp.write(a, s, {"completed": False})
    meta = lp.write(b, s, {"completed": True})
    (b / "adam.safetensors").unlink()
    with pytest.raises(ValueError, match="Finish"):
        room.Edition.open(a)
    sig = lp.brief(meta)["receipt"]
    with pytest.raises(ValueError, match="Wrong"):
        room.Edition.open(b, "a" * 64)
    edition = room.Edition.open(b, sig)
    assert edition.steps == 1
    assert set(edition.public()) == {"receipt", "weights", "steps"}
    assert edition.weights == meta["files"]["weights.safetensors"]
    (b / "weights.safetensors").write_bytes(b"test")
    with pytest.raises(ValueError, match="Corrupt"):
        room.Edition.open(b, sig)


@pytest.fixture
def reader(monkeypatch):
    history = []
    support = SimpleNamespace(
        app=object(),
        pins={},
        about={"components": {"backbone": 7}},
        ask=lambda *args, **kwargs: ("original", None),
    )
    model = SimpleNamespace(_writers=support, _lock=RLock())
    edition = room.Edition(Path("irrelevant"), "a" * 64, "b" * 64, 1)

    def identity(app, arm):
        assert arm == "original" and app is support.app
        return app, arm

    @contextmanager
    def personal(m, path, pin=None):
        assert m is model and path == edition.folder and pin == edition.receipt
        history.append("open")
        try:
            yield SimpleNamespace(reader=object())
        finally:
            history.pop()

    class Note:
        def __init__(self, base):
            self.history = None
            self._state = ()

        def ask(self, q, *, sight, mode, follow, page):
            assert sight and mode == "whole" and history == ["open"]
            assert follow == bool(self._state)
            if q == "fail":
                raise ValueError("unreadable source")
            self._state += (q,)
            self.history = self._state if q != "cap" else None
            return self._state

    monkeypatch.setattr(room.reading_recipes, "identity", identity)
    monkeypatch.setattr(room.reading_notebook, "Notebook", Note)
    monkeypatch.setattr(room.lessons, "personal", personal)
    yield room.Writers(model, edition)
    assert not history


def test_weights_and_visible_page(reader):
    v = reader
    assert v.about["parameters"] == 81927 and v.about["local"]["steps"] == 1
    assert v.pins["local"] == "b" * 64
    one, h = v.ask("local", 1, page="image")
    assert one == (1,) and h.arm == "local"
    two, h2 = v.ask("local", 2, history=h, follow=True)
    assert two == (1, 2) and h2.state == (1, 2)
    assert v.ask("local", 3, history=h, follow=False)[0] == (3,)
    with pytest.raises(ValueError, match="same local"):
        v.ask("local", 4, page="altered", history=h, follow=True)
    with pytest.raises(ValueError, match="same local"):
        v.ask("local", 4, history=replace(h, key=("plane",)), follow=True)
    v.edition = replace(v.edition, receipt="c" * 64)
    with pytest.raises(ValueError, match="same local"):
        v.ask("local", 4, history=h, follow=True)
    assert v.ask("plane", 5) == ("original", None)


def test_caps_failures_and_visual_only(reader):
    with pytest.raises(ValueError, match="pictured"):
        reader.ask("local", "x", sight=False)
    with pytest.raises(ValueError, match="unreadable"):
        reader.ask("local", "fail")
    assert reader.ask("local", "cap")[1] is None
    assert reader.ask("local", "new")[0] == ("new",)


def test_interface():
    stock = glyph_table.script(glyph_table.table.script(False))
    script = room.interface(stock)
    assert script.count(b'ui.arm = "local";') == 1
    assert b"lesson.dataset.zh" in script
    assert b"ui.model.local.weights" in script
    with pytest.raises(ValueError):
        room.interface(script)
