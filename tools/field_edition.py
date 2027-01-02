"""Promote one previously verified desktop command or put its predecessor back."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from tools import studio_on_demand as previous
from tools.studio_shortcut import CMD, DESKTOP

ROOT = previous.install.ROOT
HERE = ROOT / "evidence/stream-v1/field-studio"
EARLIER = "9599f3b1a41d33fcc17de7487910e35a6a3bf780170754041490bec57913e5af"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def candidates(pin, restore):
    before = json.loads(previous.checked(previous.TRIAL / "installation.json", EARLIER))
    old = previous.qualified(before["writer"])
    current = ROOT / ".local/stream-v1/field-studio" / CMD
    if digest(old) != before["command"]:
        raise ValueError("The earlier local installation changed")
    _, menu = previous.menus(old)
    if sha256(menu).hexdigest() != before["desktop"]:
        raise ValueError("The tested menu changed")
    if not restore:
        doc = json.loads(previous.checked(HERE / "installed.json", pin))
        for key in ("trial", "installed"):
            item = (
                doc
                if key == "installed"
                else json.loads(previous.checked(HERE / "trial.json", doc["trial"]))
            )
            if (
                not item["verified"]
                or item["stage"] != key
                or item["enabled"] != doc["enabled"]
            ):
                raise ValueError("The options were not verified")
            for rel, h in item["bindings"].items():
                previous.checked(ROOT / rel, h)
        state = doc["service"]
        if not (
            state["cuda"]
            and state["closed"]
            and state["local_requests"]
            and any(doc["enabled"].values())
        ):
            raise ValueError("No completed application trial")
        if (
            not current.is_symlink()
            or current.readlink() != ROOT / "tools/ilm-field-studio"
            or digest(current) != doc["command"]
        ):
            raise ValueError("Staged executable changed")
        if not doc["compared"]["checked"] or set(doc["compared"]["checked"]) != set(
            json.loads(previous.checked(HERE / "trial.json", doc["trial"]))["samples"]
        ):
            raise ValueError("The installed version did not replay the same cases")
    changed = menu.replace(bytes(old), bytes(current)).replace(
        bytes(previous.install.KIT), bytes(ROOT)
    )
    if (
        changed.count(bytes(current)) != 2
        or b"\nPath=" + bytes(ROOT) + b"\n" not in changed
    ):
        raise ValueError("Unexpected menu structure")
    return (old, current), (menu, changed)


def switch(prefix, targets, menus, restore=False):
    """Single root, two known states, recoverable after interruption."""
    dest = prefix / "share/applications" / DESKTOP
    command = prefix / "bin" / CMD
    if dest.is_symlink() or not dest.is_file() or not command.is_symlink():
        raise ValueError("Expected the existing application and command")
    original, prev = dest.read_bytes(), command.readlink()
    if original not in menus or prev not in targets:
        raise ValueError("Refusing to replace another installation")
    i = 0 if restore else 1
    with TemporaryDirectory(dir=dest.parent) as a, TemporaryDirectory(
        dir=command.parent
    ) as b:
        staged = Path(a) / DESKTOP
        staged.write_bytes(menus[i])
        staged.chmod(dest.stat().st_mode & 0o777)
        subprocess.run(["desktop-file-validate", staged], check=True)
        link = Path(b) / CMD
        link.symlink_to(targets[i])
        if (
            not os.access(link, os.X_OK)
            or dest.is_symlink()
            or dest.read_bytes() != original
            or command.readlink() != prev
        ):
            raise RuntimeError("Files changed before activation")
        if prev != targets[i]:
            os.replace(link, command)
        try:
            if original != menus[i]:
                os.replace(staged, dest)
        except BaseException:
            if prev != targets[i] and command.readlink() == targets[i]:
                link.symlink_to(prev)
                os.replace(link, command)
            raise
    if dest.read_bytes() != menus[i] or command.readlink() != targets[i]:
        raise RuntimeError("Inconsistent desktop state")
    return dict(command=digest(command), desktop=digest(dest), restored=restore)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("verified")
    p.add_argument("--restore", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            switch(
                Path.home() / ".local",
                *candidates(a.verified, a.restore),
                restore=a.restore,
            )
        )
    )


if __name__ == "__main__":
    main()
