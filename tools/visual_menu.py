"""Switch the signed workstation reader entry. Restore the previous entry with --restore."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
NAME = "equisymbol-glyphs.desktop"
BASE = "13b340f7162b988a70d30b3f2ef516b313baaedab53d11b893a29d5fa2aef6f3"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def entries(root):
    previous = root / "tools/ilm-menu"
    if digest(previous) != BASE:
        raise ValueError("Different edition of the application menu")
    desk = runpy.run_path(str(previous))
    old = desk["make"](root, "glyphs", follow=True, notices=True, paragraphs=True)
    tool = root / "tools/equisymbol"
    if not tool.is_file() or not os.access(tool, os.X_OK):
        raise ValueError("Missing visual reader")
    new = old.replace(f'"{previous}" --open', f'"{tool}"').replace(
        str(previous), str(tool)
    )
    new = new.replace(
        "Actions=NextPage;Notices;", "Actions=Glyphs;NextPage;TwoPages;Notices;"
    )
    new += f"""
[Desktop Action Glyphs]
Name=Read a page into glyphs
Name[zh_CN]=把页面读成字形流
Name[zh_TW]=把頁面讀成字形流
Exec="{tool}" --start transcribe

[Desktop Action TwoPages]
Name=Ask about two English pages
Name[zh_CN]=就两页英文资料提问
Name[zh_TW]=就兩頁英文資料提問
Exec="{tool}" --start across
"""
    if new.count("\nExec=") != 5 or str(previous) in new:
        raise ValueError("Unexpected application command")
    return old.encode(), new.encode()


def verify(root):
    release = root / "evidence/stream-v1/reading-room"
    export = json.loads((release / "export.json").read_bytes())
    path = release / "reader/result.json"
    if export["bindings"][path.relative_to(root).as_posix()] != digest(path):
        raise ValueError("Browser and terminal editions disagree")
    app = json.loads(path.read_bytes())
    if not app["verified"] or set(app["results"]) != {"desktop", "phone"}:
        raise ValueError("Missing paired desktop and phone verification")
    for binds in (export["bindings"], app["bindings"]):
        for name, pin in binds.items():
            if digest(root / name) != pin:
                raise ValueError("The application release has changed")
    runpy.run_path(str(root / "tools/ilm-menu"))["verify_notices"](root)


def switch(root, folder, bin_dir, restore=False, write=False):
    target = folder / NAME
    link = bin_dir / "equisymbol"
    tool = root / "tools/equisymbol"
    old, new = entries(root)
    if (
        not target.is_file()
        or target.is_symlink()
        or target.read_bytes() not in (old, new)
    ):
        raise FileExistsError(f"Preserving an unknown or missing shortcut at {target}")
    if link.is_symlink():
        if link.readlink() != tool:
            raise FileExistsError(f"Preserving your command at {link}")
    elif link.exists():
        raise FileExistsError(f"Preserving your file at {link}")
    prior = target.read_bytes()
    wanted = old if restore else new
    if not restore:
        verify(root)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        temp = Path(tmp) / NAME
        temp.write_bytes(wanted)
        temp.chmod(target.stat().st_mode & 0o777)
        subprocess.run(["desktop-file-validate", str(temp)], check=True)
        if write:
            created = False
            if not restore and not link.is_symlink():
                link.symlink_to(tool)
                created = True
            try:
                if target.is_symlink() or target.read_bytes() != prior:
                    raise FileExistsError("The shortcut changed")
                if prior != wanted:
                    temp.replace(target)
            except BaseException:
                if created and link.is_symlink() and link.readlink() == tool:
                    link.unlink()
                raise
    # Keep the independent terminal command on a menu rollback.
    return dict(
        before=sha256(prior).hexdigest(),
        target=sha256(wanted).hexdigest(),
        active=digest(target),
        previous=sha256(old).hexdigest(),
        terminal=link.is_symlink() and link.readlink() == tool,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--upgrade", action="store_true")
    g.add_argument(
        "--restore", action="store_true", help="Restore the old menu entry only"
    )
    a = p.parse_args()
    apps = (
        Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
        / "applications"
    )
    print(
        json.dumps(
            switch(
                ROOT,
                apps,
                Path.home() / ".local/bin",
                a.restore,
                a.upgrade or a.restore,
            )
        )
    )


if __name__ == "__main__":
    main()
