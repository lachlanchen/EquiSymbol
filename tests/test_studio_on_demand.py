"""Test command and menu replacement in a private directory."""

from pathlib import Path

import pytest
from tools import studio_on_demand as stage


def test_round_trip_safeguard(tmp_path, monkeypatch):
    menu = tmp_path / "share/applications" / stage.old.DESKTOP
    cli = tmp_path / "bin" / stage.old.CMD
    menu.parent.mkdir(parents=True)
    cli.parent.mkdir()
    original = tmp_path / "older"
    exe = tmp_path / "newer"
    for f in (original, exe):
        f.write_text("#!/bin/sh\nexit 0\n")
        f.chmod(0o700)
    monkeypatch.setattr(stage.install, "SHELL", original)
    cli.symlink_to(original)

    def record(command):
        return (
            '[Desktop Entry]\nType=Application\nName=Test\nExec="'
            + str(command)
            + '"\n'
        ).encode()

    data = (record(original), record(exe))
    menu.write_bytes(data[0])
    assert not stage.activate(tmp_path, exe, data)["restored"]
    assert cli.readlink() == exe and menu.read_bytes() == data[1]
    assert stage.activate(tmp_path, exe, data, True)["restored"]
    assert cli.readlink() == original and menu.read_bytes() == data[0]
    menu.write_bytes(data[0] + b"Hidden=true\n")
    with pytest.raises(ValueError):
        stage.activate(tmp_path, exe, data)
    assert cli.readlink() == original
    menu.write_bytes(data[0])
    cli.unlink()
    cli.symlink_to(Path("/bin/true"))
    with pytest.raises(ValueError):
        stage.activate(tmp_path, exe, data)
    assert cli.readlink() == Path("/bin/true")


def test_roll_back_if_menu_replacement_fails(tmp_path, monkeypatch):
    menu = tmp_path / "share/applications" / stage.old.DESKTOP
    cli = tmp_path / "bin" / stage.old.CMD
    menu.parent.mkdir(parents=True)
    cli.parent.mkdir()
    old = Path("/bin/true")
    new = Path("/bin/false")
    cli.symlink_to(old)
    monkeypatch.setattr(stage.install, "SHELL", old)
    records = tuple(
        f"[Desktop Entry]\nType=Application\nName=Test\nExec={p}\n".encode()
        for p in (old, new)
    )
    menu.write_bytes(records[0])
    replace = stage.os.replace

    def restricted(src, dst):
        if dst == menu:
            raise OSError("fixture")
        return replace(src, dst)

    monkeypatch.setattr(stage.os, "replace", restricted)
    with pytest.raises(OSError):
        stage.activate(tmp_path, new, records)
    assert menu.read_bytes() == records[0] and cli.readlink() == old
