"""File integrity, script discovery and private hard-link assembly."""

import hashlib
import json
import os
from pathlib import Path
import pytest
from tools import glyph_port as kit


def prepare(tmp_path):
    root = tmp_path / "from"
    (root / kit.MANIFEST).parent.mkdir(parents=True)
    (root / "weight").write_bytes(b"matrix")
    (root / "private_record").write_bytes(b"no")
    data = dict(
        format=kit.VERSION,
        files={"weight": kit.identify(root / "weight")},
        revision="a" * 40,
        base={"body": True},
        fonts={"face": True},
    )
    raw = json.dumps(data).encode()
    (root / kit.MANIFEST).write_bytes(raw)
    return root, hashlib.sha256(raw).hexdigest()


def test_minimum_set(tmp_path):
    src, key = prepare(tmp_path)
    dest = tmp_path / "private"
    report = kit.install(dest, src)
    assert report == kit.verify(dest, expected=key, external=False)
    assert not report["external_checked"] and report["files"] == 1
    assert not (dest / "private_record").exists()
    assert os.path.samefile(dest / "weight", src / "weight")
    with pytest.raises(ValueError):
        kit.install(dest, src)
    (dest / "weight").unlink()
    with pytest.raises(ValueError, match="Missing"):
        kit.verify(dest, external=False)
    assert (src / "weight").read_bytes() == b"matrix"


def test_replaced(tmp_path):
    root, key = prepare(tmp_path)
    with pytest.raises(ValueError, match="version"):
        kit.verify(root, external=False, expected=key[::-1])
    (root / "weight").write_bytes(b"change")
    with pytest.raises(ValueError):
        kit.install(tmp_path / "clean", root)
    assert not (tmp_path / "clean").exists()


@pytest.mark.parametrize("name", ("../other", "/outside", "a/../b", "a//b", "", "."))
def test_names(tmp_path, name):
    with pytest.raises(ValueError):
        kit.item(tmp_path, name)


def test_real_file(tmp_path):
    s = tmp_path / "n"
    s.symlink_to(tmp_path / "new")
    with pytest.raises(ValueError):
        kit.item(tmp_path, "n")


def test_caller_relative(tmp_path, monkeypatch):
    from equisymbol.studio_ink import cli

    monkeypatch.chdir(tmp_path)
    seen = []
    monkeypatch.setattr(kit, "verify", lambda **kw: {})
    monkeypatch.setattr(kit, "check_engine", lambda: None)
    monkeypatch.setattr(cli, "main", lambda x: seen.extend(x))
    kit.start(["--file", "p.png", "--question-file=q.eqr", "--out", "sent"])
    assert seen == [
        "--file",
        str(tmp_path / "p.png"),
        "--question-file=" + str(tmp_path / "q.eqr"),
        "--out",
        str(tmp_path / "sent"),
    ]
    assert Path.cwd() == kit.ROOT
