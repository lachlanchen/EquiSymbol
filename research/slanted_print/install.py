#!/usr/bin/env python3
"""Install the verified optional reader with automatic correction for tilted print from the offline export."""

import hashlib
from pathlib import Path
import sys
import json
import shutil

HERE = Path(__file__).resolve().parents[2]
E = HERE / "evidence/stream-v1/slanted-print"
R = HERE / ".local/stream-v1/slanted-print"
TITLE = "EquiSymbol-Tilted.html"
SITE = "read-angle.html"
PIN = "10f9e4838067933b0378f4beeec3a0b16c0ad6c5f58cf7055b522c8e1090f5d1"
MENU = """[Desktop Entry]
Type=Application
Version=1.0
Name=EquiSymbol Read · Read tilted print
Name[zh_CN]=EquiSymbol 阅读倾斜文字
Name[zh_TW]=EquiSymbol 閱讀傾斜文字
Comment=Read a tilted paragraph or question. Verify the original marks beside each answer.
Comment[zh_TW]=從傾斜的原圖中選出回答，並查看對應的字形。
Exec="/usr/bin/xdg-open" "{path}"
Icon=accessories-dictionary
Terminal=false
Categories=Education;Languages;
Keywords=EquiSymbol;English;Chinese;Tilt;Glyph;Reading;
"""


def require(value, context):
    if not value:
        raise ValueError(str(context))


def check(path, sha):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == sha, path)


def receipt(kind, sha):
    f = E / (kind + ".json")
    check(f, sha)
    x = json.loads(f.read_text())
    require(x["verified"], kind)
    return x


def place(path, data):
    if path.is_symlink() or path.exists():
        require(not path.is_symlink() and path.read_bytes() == data, path)
        return
    with path.open("xb") as out:
        out.write(data)


def main(dest, offline=R / TITLE):
    b = receipt("browser", PIN)
    site = receipt("site", b["site"])
    require(
        b["passes"]
        and site["eligible"]
        and b["verified_ui"]
        and b["offline"]["online"] == b["offline"]["local"]
        and b["offline"]["online"] == 4
        and b["remote_phone"] == 0,
        "inspection",
    )
    for name, sha in b["example_files"].items():
        check(E / "examples" / name, sha)
    doc = HERE / "docs"
    check(doc / site["spec"]["file"], site["spec"]["sha"])
    if dest == "web":
        check(R / SITE, site["files"][SITE])
        page = doc / SITE
        place(page, (R / SITE).read_bytes())
        check(page, site["files"][SITE])
    elif dest == "desktop":
        require(shutil.which("xdg-open") == "/usr/bin/xdg-open", "xdg-open required")
        check(doc / SITE, site["files"][SITE])
        source = Path(offline).resolve(strict=True)
        check(source, b["offline"]["sha"])
        root = Path.home() / ".local/share"
        page = root / "equisymbol" / TITLE
        page.parent.mkdir(parents=True, exist_ok=True)
        if page.is_symlink():
            require(page.resolve(strict=True) == source, page)
        elif not page.exists() and page != source:
            page.symlink_to(source)
        check(page, b["offline"]["sha"])
        entry = root / "applications/equisymbol-read-angle.desktop"
        require(
            not any(c in str(page) for c in ('"', "%", "$", "\\", "\n", "`")),
            "nonliteral desktop path",
        )
        entry.parent.mkdir(parents=True, exist_ok=True)
        place(entry, MENU.format(path=page).encode())
        print(entry)
    else:
        raise ValueError("web or desktop")
    print(hashlib.sha256(page.read_bytes()).hexdigest(), page)


if __name__ == "__main__":
    main(*sys.argv[1:])
