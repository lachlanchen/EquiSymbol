"""Freeze the set of font files without rasterizing the new marks."""

import json
import string
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from fontTools.ttLib import TTFont

ROOT = Path("/usr/share/fonts")
HOME = Path("evidence/stream-v1/ilm/book/address/style/set")
SOURCE = HOME / "panels.json"
FIT = HOME.parent / "fit.json"
SIZES = (19, 27, 35)
COUNTS = (4, 8, 16, 26)


def digest(f):
    return sha256(Path(f).read_bytes()).hexdigest()


def require(flag, reason):
    if not flag:
        raise ValueError(reason)


def family(path):
    for name in ("FreeMono", "FreeSans", "FreeSerif"):
        if path.stem.startswith(name):
            return name
    return path.stem.split("-")[0]


def commitment(pin, fit):
    require(pin == digest(HOME / "protocol.md") and fit == digest(FIT), "Plan or model")
    old = set(json.loads(FIT.read_bytes())["bindings"]["fonts"].values())
    faces = []
    for pattern in ("opentype/tlwg/*.otf", "truetype/freefont/*.ttf", "opentype/urw-base35/*.otf"):
        for f in sorted(ROOT.glob(pattern)):
            if f.stem in ("D050000L", "StandardSymbolsPS"):
                continue
            with TTFont(str(f), lazy=True) as tt:
                index = tt.getBestCmap()
                require(
                    all(index.get(ord(ch)) not in (None, ".notdef") for ch in string.ascii_lowercase),
                    "Typeface coverage",
                )
            d = digest(f)
            require(d not in old, "Training face")
            faces.append(dict(file=f.relative_to(ROOT).as_posix(), family=family(f), sha256=d))
    require(len(faces) > 0 and len(faces) == len(set(p["sha256"] for p in faces)), "Roster")
    return dict(
        fit=fit,
        protocol=pin,
        code=digest(__file__),
        sizes=list(SIZES),
        counts=list(COUNTS),
        families=Counter(f["family"] for f in faces),
        faces=faces,
    )


def accepted(pin):
    require(digest(SOURCE) == pin, "Panel")
    rows = json.loads(SOURCE.read_bytes())
    require(rows == commitment(rows["protocol"], rows["fit"]), "Changed roster")
    return rows


if __name__ == "__main__":
    rows = commitment(*sys.argv[1:])
    with SOURCE.open("x") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    print(digest(SOURCE), len(rows["families"]), len(rows["faces"]))
