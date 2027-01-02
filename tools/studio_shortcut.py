"""Publish the workstation shortcut only for the tested Glyph Studio release."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile

if __package__:
    from . import illustrated_port as port
else:
    import illustrated_port as port

ROOT = port.ROOT
KIT = ROOT / ".local/stream-v1/illustrated-port/edition"
CHECK = ROOT / "evidence/stream-v1/illustrated-port/check.json"
CMD = "ilm-glyph-studio"
DESKTOP = "equisymbol-glyph-studio.desktop"


def record(root):
    exe = root / "tools" / CMD
    if (
        not root.is_absolute()
        or not re.fullmatch(r"[\w /.+-]+", str(root))
        or not os.access(exe, os.X_OK)
    ):
        raise ValueError(
            "Choose an absolute installation path with an executable launcher"
        )
    return f"""[Desktop Entry]
Type=Application
Name=EquiSymbol Glyph Studio
Name[zh_CN]=EquiSymbol 字形工作台
Name[zh_TW]=EquiSymbol 字形工作臺
Comment=Ask about a page, select a drawing, translate or write a calculation. Check the original ink before using an answer.
Comment[zh_CN]=阅读网页或截图，提取原文字形、选择插图、翻译或列式计算。使用答案前请核对原图。
Exec="{exe}"
Path={root}
Icon=accessories-dictionary
Categories=Education;Languages;
Keywords=EquiSymbol;ILM;ink;glyph;Chinese;image;read;calculate;drawing;
Terminal=true
X-EquiSymbol-Source={exe}
""".encode()


def checked(pin):
    raw = CHECK.read_bytes()
    receipt = json.loads(raw)
    if (
        sha256(raw).hexdigest() != pin
        or receipt.get("stage") != "check"
        or receipt.get("verified") is not True
    ):
        raise ValueError("Expected the independently tested edition")
    info = port.verify(KIT, expected=receipt["manifest"])
    if info != receipt["installed"] or not info["external_checked"]:
        raise ValueError("External or installed model mismatch")
    return info


def activate(root, prefix, previous=None):
    """Never replace a customized menu or an unrelated executable."""
    menu = prefix / "share/applications" / DESKTOP
    cli = prefix / "bin" / CMD
    script = root / "tools" / CMD
    entry = record(root)
    for p in (menu.parent, cli.parent):
        p.mkdir(mode=0o755, parents=True, exist_ok=True)
    if menu.is_symlink() or (menu.exists() and not menu.is_file()):
        raise ValueError("Unexpected menu type")
    old = menu.read_bytes() if menu.exists() else None
    if old is not None and old != entry:
        if sha256(old).hexdigest() != previous or b"X-EquiSymbol-Source=" not in old:
            raise ValueError("Existing launcher differs. No change made.")
    if cli.is_symlink():
        if cli.readlink() != script:
            raise ValueError("A different command is installed")
    elif cli.exists():
        raise ValueError("The command is in use")
    with tempfile.TemporaryDirectory(dir=menu.parent) as name:
        candidate = Path(name) / DESKTOP
        candidate.write_bytes(entry)
        candidate.chmod(0o644)
        if menu.is_symlink() or (menu.read_bytes() if menu.exists() else None) != old:
            raise ValueError("Menu changed during installation")
        if not cli.is_symlink():
            cli.symlink_to(script)
        if old is None:
            os.link(candidate, menu)
        elif old != entry:
            os.replace(candidate, menu)
    if not cli.samefile(script) or not cli.is_symlink() or menu.read_bytes() != entry:
        raise RuntimeError("Could not verify shortcut")
    return dict(
        command=CMD,
        menu=DESKTOP,
        sha256=sha256(entry).hexdigest(),
        changed=old != entry,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check_sha256")
    parser.add_argument("--previous-menu-sha256")
    a = parser.parse_args()
    info = checked(a.check_sha256)
    print(
        json.dumps(
            dict(
                installation=info,
                **activate(KIT, Path.home() / ".local", a.previous_menu_sha256),
            )
        )
    )


if __name__ == "__main__":
    main()
