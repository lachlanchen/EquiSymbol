"""Small real file inventories exercise both hard links and the older manifest."""

from hashlib import sha256
import json

import pytest

from tools import field_bundle as ship


def example(directory, monkeypatch):
    src = directory / "source"
    src.mkdir()
    old = directory / "previous"
    old.mkdir()
    path = old / "runtime"
    path.write_bytes(b"old")
    camera = old / "camera"
    camera.write_bytes(b"image")
    common = old / ship.BASE.MANIFEST
    common.parent.mkdir(parents=True)
    common.write_text(
        json.dumps(
            dict(
                format=ship.BASE.VERSION,
                revision="b" * 40,
                base={"snapshot": []},
                fonts={"font": []},
                files={"runtime": ship.BASE.identify(path)},
            )
        )
    )
    extension = old / ship.port.MANIFEST
    extension.parent.mkdir(parents=True)
    extension.write_text(
        json.dumps(
            dict(
                format=ship.port.VERSION,
                previous=sha256(common.read_bytes()).hexdigest(),
                files={"camera": ship.BASE.identify(camera)},
            )
        )
    )
    claim = sha256(extension.read_bytes()).hexdigest()
    monkeypatch.setattr(ship, "PRIOR", claim)
    update = src / "feature"
    update.write_bytes(b"write")
    table = {"feature": ship.BASE.identify(update)}
    monkeypatch.setattr(ship, "table", lambda *a: table)
    return src, old, update, extension, claim


def test_preserve(tmp_path, monkeypatch):
    src, old, file, ext, claim = example(tmp_path, monkeypatch)
    dest = tmp_path / "ready"
    receipt = ship.create(dest, "x", src, old)
    assert receipt["files"] == 5 and receipt == ship.port.verify(dest, external=False)
    assert ship.port.verify(old, external=False)["sha256"] == claim
    assert file.samefile(dest / "feature") and (old / "camera").samefile(
        dest / "camera"
    )
    assert not ext.samefile(dest / ship.port.MANIFEST)
    with pytest.raises(FileExistsError):
        ship.create(dest, "x", src, old)


def test_changed(tmp_path, monkeypatch):
    src, old, file, ext, claim = example(tmp_path, monkeypatch)
    file.write_bytes(b"changed")
    dest = tmp_path / "ready"
    with pytest.raises(ValueError):
        ship.create(dest, "x", src, old)
    assert not dest.exists() and sha256(ext.read_bytes()).hexdigest() == claim


def test_tasks():
    flags = dict(recall=True, paragraph=False, paths=False)
    members = set(ship.files(flags))
    assert ship.NEW_MODEL in members
    assert not any("calculation_paths" in k for k in members)
    flags["paths"] = True
    assert set(ship.files(flags)) > members
    with pytest.raises(ValueError):
        list(ship.files(dict(flags, paragraph=True)))
    assert not any("research/" in k or "evidence/" in k for k in members)
