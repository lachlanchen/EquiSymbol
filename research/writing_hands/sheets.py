"""Two unfamiliar Chinese fonts on actual two-question passages, without supplying boxes."""

from collections import Counter
from functools import lru_cache
import io
from zipfile import ZipFile
import sys
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont

from research.paired_type import material as m, emit as e
from research.stream_brush_fonts import font, RECEIPT
from . import study as s
from .study import c

STYLES = ("kai", "long")
FONTS = {"kai": m.FACES[4], "long": (font("LongCang"), 0), "basic": m.FACES[0]}
ZIP = "sheets.zip"
LOG = "pages.jsonl.gz"


@lru_cache(None)
def face(name):
    path, index = FONTS[name]
    with TTFont(path, fontNumber=index) as ft:
        letters = set(ft.getBestCmap())
    return ImageFont.truetype(
        str(path), 24, index=index, layout_engine=ImageFont.Layout.BASIC
    ), letters


def paint(body, style):
    primary, keys = face(style)
    plain, base = face("basic")
    layout = []
    x = 18
    baseline = 36
    counts = Counter()
    for symbol in e.clean(body):
        if ord(symbol) in keys:
            cur = primary
        elif ord(symbol) in base:
            cur = plain
            counts["fallback"] += 1
        else:
            counts["missing"] += 1
            symbol = "□"
            cur = plain
        delta = max(1, round(cur.getlength(symbol)))
        if x + delta > 918:
            x = 18
            baseline += 37
        layout.append((x, baseline, symbol, cur))
        x += delta
    result = Image.new("L", (936, baseline + 22), 255)
    draw = ImageDraw.Draw(result)
    for x, y, v, f in layout:
        draw.text((x, y), v, fill=0, font=f, anchor="ls")
    out = io.BytesIO()
    result.save(out, format="PNG")
    return out.getvalue(), dict(
        width=result.width,
        height=result.height,
        characters=len(body),
        fallback=counts["fallback"],
        missing=counts["missing"],
    )


def sources():
    return [
        c.check(e.data.s.path("source"), s.ROSTER),
        e.data.s.R / "reserve.py",
        e.s.R / "emit.py",
        s.R / "sheets.py",
        "research/stream_brush_fonts.py",
        RECEIPT,
        *[x[0] for x in FONTS.values()],
    ]


def main(pin):
    if pin != s.PLAN:
        raise ValueError(pin)
    t, b = s.begin("sheets", *sources())
    docs = e.records(s.ROSTER)
    meta = []
    counts = {name: Counter() for name in STYLES}
    with ZipFile(s.W / ZIP, "x") as z:
        seen = set()
        for item in docs:
            if item["key"][:2] != "zh":
                continue
            for style in STYLES:
                page, stats = paint(item["passage"], style)
                key = c.digest(page)
                if key not in seen:
                    z.writestr(key, page)
                seen.add(key)
                meta.append(
                    dict(source=key, ordinal=item["ordinal"], style=style, **stats)
                )
                counts[style].update(
                    {
                        k: v
                        for k, v in stats.items()
                        if k in {"characters", "fallback", "missing"}
                    }
                )
    assert len(meta) == 256
    files = {LOG: c.rows(s.W / LOG, meta), ZIP: c.sha(s.W / ZIP)}
    s.finish(
        "sheets",
        t,
        b,
        files=files,
        faces=len(STYLES),
        pages=len(meta),
        originals=len(docs),
        counts=counts,
        distinct=len(seen),
    )


def read(report, docs, rebuild=False):
    table = {}
    with ZipFile(s.file(report, ZIP)) as z:
        for row in s.rows(report, LOG):
            i, name = row["ordinal"], row["style"]
            blob = z.read(row["source"])
            assert c.digest(blob) == row["source"] and (i, name) not in table
            if rebuild:
                again, stats = paint(docs[i]["passage"], name)
                assert again == blob and all(v == row[k] for k, v in stats.items())
            table[i, name] = blob
        assert len(z.infolist()) == report["distinct"]
    assert set(table) == {
        (v["ordinal"], name) for v in docs if v["key"][:2] == "zh" for name in STYLES
    }
    return table


if __name__ == "__main__":
    main(sys.argv[1])
