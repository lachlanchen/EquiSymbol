import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from research.reader_kit import install as kit, start


def inventory(tmp, monkeypatch):
    home = tmp / "box"
    origin = tmp / "src"
    origin.mkdir()
    monkeypatch.setattr(kit, "ROOT", origin)
    b = kit.Contents(home)
    (origin / "weights").write_bytes(b"real")
    b.add("weights", "reader", link=True)
    record = dict(
        format=start.FORMAT, files=b.files, fonts={}, packages={}, bytes={"reader": 4}
    )
    manifest = home / "inventory.json"
    manifest.write_text(json.dumps(record))
    return home, start.digest(manifest), record


def test_digest_and_content(tmp_path, monkeypatch):
    home, pin, record = inventory(tmp_path, monkeypatch)
    assert start.verify(home, pin) == record
    assert os.path.samefile(home / "weights", tmp_path / "src" / "weights")
    with pytest.raises(ValueError, match="digest"):
        start.verify(home, "0" * 64)
    extra = home / "saved-replies.json"
    extra.write_text("[]")
    with pytest.raises(ValueError, match="Unexpected file"):
        start.verify(home, pin)
    extra.unlink()
    (home / "weights").write_bytes(b"fake")
    with pytest.raises(ValueError, match="changed"):
        start.verify(home, pin)


def test_scope(tmp_path, monkeypatch):
    home, pin, _ = inventory(tmp_path, monkeypatch)
    origin = tmp_path / "src"
    (home / "weights").unlink()
    (home / "weights").symlink_to(origin / "weights")
    with pytest.raises(ValueError):
        start.verify(home, pin)
    for name in ("../src/weights", str(origin / "weights")):
        with pytest.raises(ValueError):
            start.relative(home, name)
    with pytest.raises(ValueError):
        kit.Contents(home).add("weights", "reader", target="../overwrite")


def test_source_scope():
    files = set(kit.sources())
    for name in (
        "equisymbol/visual_dialogue/web.py",
        "equisymbol/visual_dialogue/__main__.py",
        "equisymbol/history_reader.py",
        "equisymbol/scan_alphabet.py",
        "equisymbol/visual_dialogue/studio/../workspace.py",
    ):
        assert Path(os.path.normpath(name)) in files
    assert {f.stem for f in files if f.parts[0] == "research"} == {
        "stream_runtime",
        "vision_paths",
    }
    assert all(f.suffix == ".py" for f in files)


def test_invocation(tmp_path, monkeypatch):
    monkeypatch.setattr(start, "ROOT", tmp_path / "box")
    e = dict(writer="predict", writing_weights="1" * 64)
    args = [
        "--page-image",
        "image.png",
        "--question",
        "Give a value",
        "--replace",
        "0=a.png",
        "--replace",
        "1=-",
        "--out",
        "reply",
    ]
    o = start.options(args, e, tmp_path)
    assert (
        o.model == "predict"
        and o.out == tmp_path / "reply"
        and o.question_text == args[3]
        and o.expected == "1" * 64
    )
    assert Path(o.page_image) == tmp_path / "image.png" and o.replace == [
        "0=" + str(tmp_path / "a.png"),
        "1=-",
    ]
    with pytest.raises(ValueError):
        start.options(args + ["--model", "untouched"], e, tmp_path)
    with pytest.raises(ValueError):
        start.options(args[:-1] + ["box/output"], e, tmp_path)


def test_release_projection(monkeypatch):
    from equisymbol import history_reader as h

    seen = []
    monkeypatch.setattr(
        kit,
        "read_local",
        lambda p, s: {
            "result.json": dict(trained="a", eligible=True, raw="secret"),
            "fit.json": dict(weights="b", model=dict(base="c")),
            "browser.json": dict(
                combined="d",
                choice="b",
                trained="e",
                result="f",
                recommendation=dict(auto=False, explicit=True),
                raw="secret",
            ),
        }[p.name],
    )
    monkeypatch.setattr(
        h.Edition, "read", lambda a, b: h.Edition("c", "v", "parent", "w", 77, False)
    )
    build = SimpleNamespace(add=lambda p, g, s, **kw: seen.append((p.name, g, s)))
    value = kit.variants(build, "d", "choice", "history")
    assert seen == [
        ("head.safetensors", "choice", "b"),
        ("remove.safetensors", "history", "w"),
    ]
    assert "secret" not in json.dumps(value)
    with pytest.raises(ValueError, match="Different shared"):
        kit.variants(build, "bad", "choice", "history")
