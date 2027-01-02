"""Release switches are local transactions. Tests use temporary launchers."""

import os
import pytest
from tools import field_edition as ed


def setup_files(tmp_path):
    root = tmp_path / "Mock user"
    menu = root / "share/applications" / ed.DESKTOP
    cli = root / "bin" / ed.CMD
    for p in menu, cli:
        p.parent.mkdir(parents=True, exist_ok=True)
    targets = [tmp_path / name for name in ("old", "recent")]
    for file in targets:
        file.write_text("#!/bin/sh\nexit 0\n")
        file.chmod(0o700)
    records = [
        f'[Desktop Entry]\nName=Visual test\nType=Application\nExec="{file}"\n'.encode()
        for file in targets
    ]
    cli.symlink_to(targets[0])
    menu.write_bytes(records[0])
    return root, menu, cli, targets, records


def test_start_repeat_and_restore(tmp_path):
    root, menu, cli, targets, records = setup_files(tmp_path)
    for index in [1, 1, 0]:
        receipt = ed.switch(root, targets, records, restore=not index)
        assert cli.readlink() == targets[index] and menu.read_bytes() == records[index]
        assert receipt["command"] == ed.digest(cli)


def test_external_edit(tmp_path):
    root, menu, cli, targets, records = setup_files(tmp_path)
    menu.write_bytes(b"edited by user")
    with pytest.raises(ValueError):
        ed.switch(root, targets, records)
    assert cli.readlink() == targets[0] and menu.read_bytes() == b"edited by user"


def test_revert_on_failure(tmp_path, monkeypatch):
    root, menu, cli, targets, records = setup_files(tmp_path)
    replace = os.replace

    def interrupt(source, dest):
        if dest == menu:
            raise OSError("menu locked")
        replace(source, dest)

    monkeypatch.setattr(os, "replace", interrupt)
    with pytest.raises(OSError):
        ed.switch(root, targets, records)
    assert menu.read_bytes() == records[0] and cli.readlink() == targets[0]
