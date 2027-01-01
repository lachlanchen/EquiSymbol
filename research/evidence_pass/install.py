#!/usr/bin/env python3
"""Install the verified optional reader with a learned support decision from the offline export."""

import hashlib
from pathlib import Path
import sys
import json
import shutil

HERE = Path(__file__).resolve().parents[2]
E = HERE / "evidence/stream-v1/evidence-pass"
R = HERE / ".local/stream-v1/evidence-pass"
TITLE = "EquiSymbol-Checked.html"
SITE = "read-evidence.html"
PIN = "af1b7a52d6430e8605c32fbcf25792bd9373cee1820e3a88e3f21e0b25ed80e5"
MENU = """[Desktop Entry]
Type=Application
Version=1.0
Name=EquiSymbol Read · Check for support
Name[zh_CN]=EquiSymbol 选读原文
Name[zh_TW]=EquiSymbol 選讀原文
Comment=Find quotations and review withheld suggestions. Check the original, especially in Chinese.
Comment[zh_TW]=選取原句或查看被保留的建議。中文結果需格外留意核對。
Exec="/usr/bin/xdg-open" "{path}"
Icon=accessories-dictionary
Terminal=false
Categories=Education;Languages;
Keywords=EquiSymbol;English;Chinese;Evidence;Glyph;Reading;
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
        and b["offline"]["online"]["wire_identical"] == 6
        and b["offline"]["online"]["cell_identical"] == 6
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
        entry = root / "applications/equisymbol-read-evidence.desktop"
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
