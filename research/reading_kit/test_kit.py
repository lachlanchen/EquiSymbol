"""Byte-level failures on a miniature installation. No training resources needed."""

import json
from pathlib import Path

import pytest

from . import start


@pytest.fixture
def install(tmp_path):
    m = tmp_path / "model.json"
    m.write_bytes(b"{}")
    f = tmp_path / start.INDEX
    f.write_text(
        json.dumps(
            {"edition": 1, "model": m.name, "members": {m.name: {"bytes": 2, "sha256": start.digest(m)}}}
        )
    )
    return tmp_path, start.digest(f)


@pytest.mark.parametrize("event", ["same_size", "missing", "new", "service_link", "foreign_code"])
def test_verify_contents(install, event):
    root, pin = install
    model = root / "model.json"
    ck = root / "__pycache__"
    ck.mkdir()
    (ck / "__main__.cpython-310.pyc").write_bytes(b"")
    assert start.verify(root, pin)[1] == pin
    if event == "same_size":
        model.write_bytes(b"[]")
    elif event == "missing":
        model.unlink()
    elif event == "new":
        (root / "results").write_bytes(b"")
    elif event == "service_link":
        (root / "link").symlink_to(model)
    elif event == "foreign_code":
        (ck / "foreign.pyc").write_bytes(b"")
    with pytest.raises(ValueError):
        start.verify(root, pin)


def test_check_index(install):
    root, pin = install
    path = root / start.INDEX
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="fingerprint"):
        start.verify(root, pin)


def test_inputs():
    assert start.absolute(
        [
            ("frames", '["a.png","/tmp/b.png"]'),
            ("tokens", "[1,2]"),
            ("walsh", "q.walsh"),
            ("text", "x/y"),
            ("image", "i.png"),
        ],
        Path("/tmp/task"),
    ) == [
        ("frames", '["/tmp/task/a.png", "/tmp/b.png"]'),
        ("tokens", "[1,2]"),
        ("walsh", "/tmp/task/q.walsh"),
        ("text", "x/y"),
        ("image", "/tmp/task/i.png"),
    ]
    for bad in ("4", "{}", "[1]"):
        with pytest.raises(ValueError):
            start.absolute([("frames", bad)], Path("."))
