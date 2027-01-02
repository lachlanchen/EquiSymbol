"""Build the reference projection using only the physical alphabet and installed type."""

from pathlib import Path
from io import BytesIO
import sys

import numpy as np
from fontTools.ttLib import TTFont
from PIL import ImageFont

from equisymbol.reading_tables.forms import han, crop, encode
from radial.ilm.tokens import lexicon
from . import study as s
from .study import c

ROOT = Path("/usr/share/fonts")
FACES = [
    (f"opentype/noto/Noto{family}CJK-Regular.ttc", idx)
    for family in ("Sans", "Serif")
    for idx in (3, 2)
]
FACES += [
    ("truetype/arphic-bsmi00lp/bsmi00lp.ttf", 0),
    ("truetype/arphic/uming.ttc", 0),
    ("truetype/arphic-bkai00mp/bkai00mp.ttf", 0),
    ("truetype/droid/DroidSansFallbackFull.ttf", 0),
]


def references(labels):
    code = []
    faces = []
    shapes = []
    records = []
    for order, (name, index) in enumerate(FACES):
        raw = (ROOT / name).read_bytes()
        with TTFont(BytesIO(raw), fontNumber=index, lazy=True) as book:
            cmap = book.getBestCmap()
            supported = [
                ch
                for ch in labels
                if ord(ch) in cmap and book.getGlyphID(cmap[ord(ch)]) > 0
            ]
        font = ImageFont.truetype(
            BytesIO(raw), size=40, index=index, layout_engine=ImageFont.Layout.BASIC
        )
        n = len(code)
        for ch in supported:
            mask = font.getmask(ch, mode="L")
            shape = crop(np.asarray(mask, dtype=np.uint8).reshape(mask.size[::-1]))
            if shape is None:
                continue
            code.append(ord(ch))
            faces.append(order)
            shapes.append(encode(shape))
        records.append(
            dict(file=name, sha256=c.digest(raw), index=index, covered=len(code) - n)
        )
        print(order, name, index, len(code) - n, flush=True)
    return (
        np.asarray(code, np.uint32),
        np.asarray(faces, np.uint8),
        np.stack(shapes),
        records,
    )


def main(pin):
    assert pin == s.PLAN
    t, b, _ = s.begin(
        "forms",
        [
            s.A / "optics.md",
            s.R / "forms.py",
            s.E / "forms.py",
            "radial/ilm/tokens.py",
            "models/glyph-stream/tiles/manifest.json",
        ],
    )
    atlas = lexicon().alphabet.spelling
    labels = sorted(ch for ch in atlas.tiles.table if han(ch))
    code, face, shapes, records = references(labels)
    target = s.W / "forms.npz"
    assert not target.exists()
    fn = c.install(
        target, lambda f: np.savez_compressed(f, code=code, face=face, shapes=shapes)
    )
    with np.load(target, allow_pickle=False) as q:
        assert (
            np.array_equal(q["shapes"], shapes)
            and np.array_equal(q["code"], code)
            and np.array_equal(q["face"], face)
        )
    distinct = len(set(code.tolist()))
    s.finish(
        "forms",
        t,
        b,
        {target.name: fn},
        alphabet=len(labels),
        classes=distinct,
        rows=len(code),
        fonts=records,
        bytes=target.stat().st_size,
        projected=len(code) * shapes.shape[1],
        size=40,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
