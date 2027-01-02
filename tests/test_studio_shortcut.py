"""File-resolution, installation and rollback tests without a production model."""

from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from tools import studio_shortcut as shortcut


def test_file_resolution(tmp_path, monkeypatch):
    from equisymbol.glyph_studio.__main__ import workspace

    monkeypatch.chdir(tmp_path)
    cfg = SimpleNamespace(drawing=[Path("mark.png")], out=Path("answer"))
    with pytest.raises(LookupError):
        with workspace(Path("page.png"), "what", cfg) as (p, q):
            assert Path.cwd() == shortcut.ROOT
            assert (p, q) == (tmp_path / "page.png", "what")
            assert (
                cfg.drawing == [tmp_path / "mark.png"]
                and cfg.out == tmp_path / "answer"
            )
            raise LookupError
    assert Path.cwd() == tmp_path


@pytest.fixture
def install(tmp_path):
    root = tmp_path / "a path"
    script = root / "tools" / shortcut.CMD
    script.parent.mkdir(parents=True)
    script.write_bytes(b"#!/bin/sh\n")
    script.chmod(0o755)
    prefix = tmp_path / "x"
    return (
        root,
        prefix,
        prefix / "bin" / shortcut.CMD,
        prefix / "share/applications" / shortcut.DESKTOP,
    )


def test_existing_menu(install):
    root, prefix, cli, menu = install
    menu.parent.mkdir(parents=True)
    old = b"X-EquiSymbol-Source=example\n"
    menu.write_bytes(old)
    with pytest.raises(ValueError):
        shortcut.activate(root, prefix)
    assert not cli.is_symlink() and menu.read_bytes() == old
    assert shortcut.activate(root, prefix, sha256(old).hexdigest())["changed"]
    assert menu.read_bytes() == shortcut.record(root)
    assert cli.readlink() == root / "tools" / shortcut.CMD
    assert not shortcut.activate(root, prefix)["changed"]


def test_conserve_existing_command(install):
    root, prefix, cli, menu = install
    cli.parent.mkdir(parents=True)
    cli.symlink_to("old")
    with pytest.raises(ValueError):
        shortcut.activate(root, prefix)
    assert cli.readlink() == Path("old") and not menu.exists()


def test_fresh_install(install):
    root, prefix, cli, menu = install
    assert shortcut.activate(root, prefix)["changed"]
    assert cli.samefile(root / "tools" / shortcut.CMD)
    assert b'Exec="' in menu.read_bytes()


def test_inventory(tmp_path, monkeypatch):
    data = tmp_path / "check.json"
    info = dict(external_checked=True, sha256="1")
    raw = json.dumps(
        dict(stage="check", installed=info, manifest="1", verified=True)
    ).encode()
    data.write_bytes(raw)
    monkeypatch.setattr(shortcut, "CHECK", data)
    monkeypatch.setattr(
        shortcut.port, "verify", lambda root, expected: dict(info, sha256=expected)
    )
    digest = sha256(raw).hexdigest()
    assert shortcut.checked(digest) == info
    data.write_bytes(raw + b" ")
    with pytest.raises(ValueError):
        shortcut.checked(digest)
