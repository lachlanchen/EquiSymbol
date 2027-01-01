#!/usr/bin/env python3
"""Install the verified optional Traditional Chinese reader from the offline export."""

import hashlib
from pathlib import Path
import sys
import json
import shutil

HERE = Path(__file__).resolve().parents[2]
E = HERE / "evidence/stream-v1/script-twins"
R = HERE / ".local/stream-v1/script-twins"
TITLE = "EquiSymbol-Traditional.html"
SITE = "read-traditional.html"
PIN = "7155b84d7b4bdc032a35d62da141f34f68c97fe9d5726e6047562fbdec45efd5"
MENU = """[Desktop Entry]
Type=Application
Version=1.0
Name=EquiSymbol Read · Traditional Chinese
Name[zh_CN]=EquiSymbol 离线繁体阅读
Name[zh_TW]=EquiSymbol 離線繁體閱讀
Comment=Ask about Chinese or English print. Save the original marks and the model's reading. Works offline.
Comment[zh_TW]=讀取中英文原文與問題，並保留原始字形。可離線使用。
Exec="/usr/bin/xdg-open" "{path}"
Icon=accessories-dictionary
Terminal=false
Categories=Education;Languages;
Keywords=EquiSymbol;English;Chinese;Traditional;Glyph;Reading;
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
        and b["offline"]["online"] == b["offline"]["local"] == 4,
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
        entry = root / "applications/equisymbol-read-traditional.desktop"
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
