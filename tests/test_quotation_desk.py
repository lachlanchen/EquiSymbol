"""Local course and request boundaries, independent of a trained reader."""

from hashlib import sha256
from pathlib import Path
import json

import pytest

from equisymbol.day import quotation as q


def test_owner_input(tmp_path, monkeypatch):
    monkeypatch.setattr(q, "CURRENT", tmp_path)
    (tmp_path / "a.txt").write_text("hello")
    (tmp_path / "b.json").write_text("[32]")
    (tmp_path / "c.png").write_bytes(b"abc")
    assert q.prompt(None, "a.txt") == {"kind": "text", "data": "hello"}
    assert q.prompt(None, "b.json") == {"kind": "ids", "data": "[32]"}
    assert q.prompt(None, "c.png") == {"kind": "pixels", "data": "YWJj"}
    with pytest.raises(FileExistsError):
        q.output("b.json")
    with pytest.raises(ValueError):
        q.prompt(None, "d.png")


def test_check(tmp_path):
    b = b"{}"
    (tmp_path / "fit.json").write_bytes(b)
    pin = sha256(b).hexdigest()
    with pytest.raises(ValueError):
        q.given(tmp_path)
    with pytest.raises(ValueError):
        q.given(tmp_path, "bad")
    desk = q.given(tmp_path, pin)
    assert desk.pin == pin
    lens = desk.about()["lens"]
    assert lens["default"] == q.KEY and not lens["readers"][q.KEY]["can_decline"]
    assert "unified" in lens["readers"]
    (tmp_path / "course.json").write_text(json.dumps(dict(model=pin)))
    assert q.given(tmp_path).pin == pin
    (tmp_path / "fit.json").write_bytes(b"another")
    with pytest.raises(ValueError):
        q.given(tmp_path)


def test_atomic(tmp_path):
    raw = b"abc"
    pin = sha256(raw).hexdigest()
    blobs = {pin: "YWFh"}
    record = dict(strips=dict(answer=dict(packet=pin, png=pin)), blobs=blobs)
    target = Path(tmp_path / "store")
    with pytest.raises(ValueError):
        q.export(record, target)
    assert not target.exists()
    blobs[pin] = "YWJj"
    q.export(record, target)
    assert (target / "answer.eqg").read_bytes() == raw
    assert (target / "answer.png").read_bytes() == raw
    assert "blobs" not in json.loads((target / "reading.json").read_bytes())
    with pytest.raises(OSError):
        q.export(record, target)
