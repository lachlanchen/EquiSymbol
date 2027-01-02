"""Install the on-demand studio after a matched pair of release checks.

Run as python -m tools.studio_on_demand WRITER_SHA [--restore]. The prior
entry and CLI target must match the installation exactly in both directions.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from tools import studio_shortcut as old
from tools.ready_studio import install

TRIAL = install.ROOT / "evidence/stream-v1/ready-studio"
MENU = "53c35daf4ebe8333372182208b48a9976693512a63403c8d4e1c315824eef595"
PLAN = "7193e30dbf6d4292ea87323f622197d895b7194cae0383dc65892d0265792657"


def checked(path, pin):
    data = path.read_bytes()
    if install.digest(data) != pin:
        raise ValueError(f"The verified file changed at {path.name}")
    return data


def qualified(pin):
    exe, layer = install.assemble()
    checked(TRIAL / "protocol.md", PLAN)
    writer = json.loads(checked(TRIAL / "writer.json", pin))
    cpu = json.loads(checked(TRIAL / "cpu.json", writer["prior"]))
    for name, d in (("writer", writer), ("cpu", cpu)):
        if not (
            d["stage"] == name
            and d["verified"]
            and d["closed"]
            and d["overlay"] == layer
            and d["kit"] == install.CHECK
            and d["cuda"] == (name == "writer")
            and 0 < d["first_ready"] < 15
        ):
            raise ValueError("Incomplete release verification")
        for rel, digest in d["bindings"].items():
            checked(install.ROOT / rel, digest)
    if not (
        cpu["prior"] == PLAN
        and cpu["retained"]["passed"]
        and cpu["retained"]["total"] == 96
        and writer["swap"]["retained"]
        and all(
            cpu["quick"][name]["declined_by_writer"]
            and cpu["quick"][name]["reused"] == writer["quick"][name]["reused"]
            for name in ("en", "zh")
        )
    ):
        raise ValueError("Missing busy or free GPU tests")
    old.checked(install.CHECK)
    return exe


def menus(exe):
    original = old.record(install.KIT)
    if install.digest(original) != MENU:
        raise ValueError("This entry belongs to a different workstation")
    if any(x in str(exe) for x in '"$%\n`\\'):
        raise ValueError("Use a plain installation path")
    current = original.replace(bytes(install.SHELL), bytes(exe))
    if original == current or current.count(bytes(exe)) != 2:
        raise ValueError("Unexpected menu format")
    return original, current


def activate(prefix, exe, records, restore=False):
    menu = prefix / "share/applications" / old.DESKTOP
    cli = prefix / "bin" / old.CMD
    commands = (install.SHELL, exe)
    i = 0 if restore else 1
    if menu.is_symlink() or not cli.is_symlink():
        raise ValueError("Keep the installed menu file and command link")
    was = menu.read_bytes()
    previous = cli.readlink()
    if was not in records or previous not in commands:
        raise ValueError("Keep user changes to the menu and command")
    with tempfile.TemporaryDirectory(dir=menu.parent) as a, tempfile.TemporaryDirectory(
        dir=cli.parent
    ) as b:
        trial = Path(a) / menu.name
        staged = Path(b) / cli.name
        trial.write_bytes(records[i])
        trial.chmod(menu.stat().st_mode & 0o777)
        subprocess.run(["desktop-file-validate", trial], check=True)
        staged.symlink_to(commands[i])
        if (
            not os.access(staged, os.X_OK)
            or menu.read_bytes() != was
            or cli.readlink() != previous
        ):
            raise ValueError("Installation changed during validation")
        if previous != commands[i]:
            os.replace(staged, cli)
        try:
            if was != records[i]:
                os.replace(trial, menu)
        except BaseException:
            if previous != commands[i] and cli.readlink() == commands[i]:
                staged.symlink_to(previous)
                os.replace(staged, cli)
            raise
    if menu.read_bytes() != records[i] or not cli.samefile(commands[i]):
        raise RuntimeError("Inconsistent installation")
    return dict(
        desktop=install.digest(records[i]),
        entry=install.digest(cli.read_bytes()),
        restored=restore,
    )


def main():
    os.umask(0o077)
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("writer_sha256")
    arg.add_argument("--restore", action="store_true")
    args = arg.parse_args()
    exe = qualified(args.writer_sha256)
    print(json.dumps(activate(Path.home() / ".local", exe, menus(exe), args.restore)))


if __name__ == "__main__":
    main()
