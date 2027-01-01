"""Two independent publisher faces at the same print size as the prior trial."""

from collections import Counter
from functools import lru_cache
from hashlib import sha1, sha256
from io import BytesIO
from pathlib import Path
import os
import sys
from zipfile import ZipFile

from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(".local/stream-v1/materials/ink-pressure")
GOOGLE = "https://raw.githubusercontent.com/google/fonts/97b86ff6f36da243cc5de16185f9e82eebec2970/ofl/zcoolkuaile/"
SMILEY = "https://github.com/atelier-anchor/smiley-sans/releases/download/v2.0.1/"
K = "ZCOOLKuaiLe-Regular.ttf"
Z = "smiley-sans-v2.0.1.zip"
INPUTS = {
    K: (GOOGLE + K, 1514968, "3cf6cd927ee910d46875de173efdaac4330e84ac"),
    "OFL.txt": (GOOGLE + "OFL.txt", 4398, "fe1432fe7e56b24842d855a8ddbde0911a844d7f"),
    Z: (
        SMILEY + Z,
        5781344,
        "299c0be6c960ae37361762eca76f7d0cd516615435bb96c0d4b98a1e70178a07",
    ),
    "LICENSE": (
        "https://raw.githubusercontent.com/atelier-anchor/smiley-sans/v2.0.1/LICENSE",
        4422,
        "d4511630b94994b2b3eb0c99cec1a11cac804004",
    ),
}
STYLES = ("smiley", "kuaile")


def font(name):
    if name == "kuaile":
        return (ROOT / K).read_bytes()
    if name != "smiley":
        raise KeyError(name)
    with ZipFile(ROOT / Z) as z:
        raw = z.read("SmileySans-Oblique.ttf")
    assert (
        len(raw) == 2629764
        and sha256(raw).hexdigest()
        == "b447d7e781f08bc95c4c9f23ba71ed2b8ebb639aa7184485c71c4ca5afcd25c4"
    )
    return raw


def material(obtain=False):
    out = {}
    for key, (url, size, expected) in INPUTS.items():
        path = ROOT / key
        if path.is_symlink():
            raise ValueError("Unexpected link to a font file")
        new = not path.is_file()
        if obtain and new:
            import requests

            reply = requests.get(url, timeout=(10, 60))
            reply.raise_for_status()
            body = reply.content
        else:
            body = path.read_bytes()
        sha = sha256(body).hexdigest()
        if (
            len(body) != size
            or (
                sha
                if len(expected) == 64
                else sha1(f"blob {size}\0".encode() + body).hexdigest()
            )
            != expected
        ):
            raise ValueError(f"Changed face archive or notice {key}")
        if new:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(body)
            assert path.read_bytes() == body
        out[key] = dict(url=url, sha256=sha, size=size)
    return out


@lru_cache(maxsize=2)
def face(name):
    raw = font(name)
    with TTFont(BytesIO(raw)) as ft:
        keys = {idx for idx, g in ft.getBestCmap().items() if g != ".notdef"}
    return ImageFont.truetype(
        BytesIO(raw), 24, layout_engine=ImageFont.Layout.BASIC
    ), keys


def compose(body, style, lines):
    from research.writing_hands import sheets

    primary, letters = face(style)
    plain, regular = sheets.face("basic")
    layout = []
    counts = Counter()
    x, y = 18, 36
    for c in body:
        if lines and c == "\n":
            x = 18
            y += 37
            layout.append(None)
            continue
        char = " " if c.isspace() else c
        if ord(char) in letters:
            f = primary
        elif ord(char) in regular:
            f = plain
            counts["fallback"] += 1
        else:
            raise ValueError(f"Missing fallback for U+{ord(c):04X}")
        advance = max(1, round(f.getlength(char)))
        tab = lines and c == "\t"
        if tab:
            advance = 4 * advance - (x - 18) % (4 * advance)
        if x + advance > 918:
            x = 18
            y += 37
            if tab:
                advance = 4 * max(1, round(f.getlength(char)))
        layout.append((x, y, char, f))
        counts["cells"] += 1
        x += advance
    return layout, y, counts


def photo(body, name, lines, tally):
    layout, y, counts = compose(body, name, lines)
    im = Image.new("L", (936, y + 22), 255)
    surface = ImageDraw.Draw(im)
    for cell in layout:
        if cell is not None:
            x, y, ch, font = cell
            surface.text((x, y), ch, fill=0, font=font, anchor="ls")
    frame = BytesIO()
    im.save(frame, format="PNG")
    if tally is not None:
        tally.update(counts)
    return frame.getvalue()


def centres(body, style):
    positions = []
    for cell in compose(body, style, True)[0]:
        if cell is None:
            positions.append((0, 0))
        else:
            x, y, ch, font = cell
            i, j, k, v = font.getbbox(ch, anchor="ls")
            positions.append((x + (i + k) / 2, y + (j + v) / 2))
    assert len(positions) == len(body)
    return dict(boxes=positions)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:] != ["--obtain"]:
        raise SystemExit(
            "Use --obtain to verify or fetch the two public faces and notices."
        )
    print({k: v["sha256"] for k, v in material(True).items()})
