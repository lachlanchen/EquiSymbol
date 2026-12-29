"""Reproduce the full published prefix before taking new printed articles."""

from collections import Counter
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
from PIL import Image, ImageFont, ImageDraw
from fontTools.ttLib import TTFont
from radial.stream_folio import png
from research.press_test import typeset
from . import study as s
from .study import c, cmrc

FACE = Path("/usr/share/fonts/truetype/arphic/uming.ttc")
PIN = "fe952e55617275142d9cefd4d79eade4df446517b0478b2567d9bc7df49f70e2"


@lru_cache(None)
def face():
    with TTFont(c.check(FACE, PIN), fontNumber=0) as f:
        ok = set(f.getBestCmap())
    return (
        ImageFont.truetype(str(FACE), 25, index=0),
        ImageFont.truetype(str(cmrc.s.SERIF), 25, index=3),
    ), ok


@lru_cache(16000)
def tile(ch):
    fonts, ok = face()
    idx = int(ord(ch) not in ok)
    font = fonts[idx]
    width = font.getlength(ch)
    assert width > 0
    pad = 12
    temp = Image.new("L", (64, 52))
    ImageDraw.Draw(temp).text((pad, 36), ch, font=font, anchor="ls", fill=255)
    bounds = temp.getbbox()
    if bounds is None:
        assert ch.isspace()
        return width, None, idx
    assert bounds[0] > 0 and bounds[2] < 64 and bounds[1] > 0 and bounds[3] < 52
    return width, (temp.crop(bounds), bounds[0] - pad, bounds[1] - 36), idx


def proof(text, stats):
    rows = [[]]
    x = 0
    for ch in text:
        advance, box, other = tile(ch)
        stats["glyphs"] += 1
        stats["fallback"] += other
        if x + advance > 762:
            rows.append([])
            x = 0
        rows[-1].append((box, advance))
        x += advance
    page = Image.new("RGB", (798, 28 + 34 * len(rows)), (243, 247, 242))
    area = []
    ink = (49, 49, 49)
    for j, row in enumerate(rows):
        y = 14 + 34 * j
        u = 18.0
        extra = (762 - sum(w for _, w in row)) / len(row) if j + 1 < len(rows) else 0.0
        for box, width in row:
            if box is not None:
                alpha, dx, dy = box
                page.paste(
                    ink,
                    (
                        round(u + extra * 0.5) + dx,
                        y + 26 + dy,
                        round(u + extra * 0.5) + dx + alpha.width,
                        y + 26 + dy + alpha.height,
                    ),
                    alpha,
                )
            v = u + width + extra
            area.append([u, y, v, y + 34])
            u = v
    assert len(area) == len(text)
    return png(page), area


def main():
    with cmrc.edition() as front:
        predecessor, known = front.inputs(s.old.QUESTIONS)
        assert len(known) == s.N == front.LIMIT
        t, b = s.begin(
            "reservation",
            s.R / "reserve.py",
            front.R / "typeset.py",
            front.R / "reserve.py",
            front.path("reservation"),
            c.check(FACE, PIN),
            "equisymbol/reading_on/lens.py",
            "research/twin_print/draw.py",
            c.check(typeset.draw.FONT, typeset.draw.DIGEST),
            *(c.check(path, k) for path, k in front.CHECKS.items()),
        )
        old = front.LIMIT
        try:
            front.LIMIT = 2 * s.N
            found, census, report = cmrc.enroll()
        finally:
            front.LIMIT = old
        tally = Counter()
        ids = set()
        source = []
        addressed = []

        def write(f):
            with ZipFile(f, "w") as archive:
                for i, (article, page, two) in enumerate(found):
                    text = page["context"]
                    image, left = typeset.image(text)
                    smaller, zoom = typeset.smaller(image, left)
                    _, grid, boxes = typeset.grid(text)
                    book, area = proof(text, tally)
                    physical = dict(
                        grid=png(grid), serif=png(image), jpeg=smaller, book=book
                    )
                    layout = dict(grid=boxes, serif=left, jpeg=zoom, book=area)
                    media = {k: front.add(archive, ids, d) for k, d in physical.items()}
                    questions = [dict(id=v["id"], q=v["q"]) for v in two]
                    if i < old:
                        case = known[i]
                        assert (case["passage"], case["id"], case["questions"]) == (
                            text,
                            page["id"],
                            questions,
                        )
                        assert all(case["media"][k] == media[k] for k in s.old.FORMS)
                    key = s.PANELS[i // old]
                    source.append(
                        dict(
                            i=i,
                            id=page["id"],
                            panel=key,
                            questions=questions,
                            media=media,
                        )
                    )
                    addressed.append(
                        dict(
                            i=i,
                            id=page["id"],
                            panel=key,
                            article=article["id"],
                            passage=text,
                            areas=layout,
                            questions=two,
                        )
                    )
                    if i % 24 == 23:
                        print(
                            i + 1,
                            tally["glyphs"],
                            round(c.cost(t)["wall_s"], 1),
                            flush=True,
                        )

        files = {s.IMAGES: c.install(s.W / s.IMAGES, write)}
        assert (
            len(found) == len(source) == len(addressed) and s.N <= len(found) <= s.N * 2
        )
        assert len({x["id"] for x in source}) == len(found)
        assert len({q["id"] for x in source for q in x["questions"]}) == 2 * len(found)
        with ZipFile(s.W / s.IMAGES) as archive:
            assert len(archive.namelist()) == len(ids) == len(source) * len(s.FORMS)
            for key in ids:
                with Image.open(BytesIO(front.take(archive, key))) as picture:
                    picture.verify()
        files[s.SOURCE] = c.rows(s.W / s.SOURCE, source)
        files[s.GOLD] = c.rows(s.W / s.GOLD, addressed)
        assert s.rows(dict(files=files), s.SOURCE) == source
        assert [r["id"] for r in s.rows(dict(files=files), s.GOLD)] == [
            r["id"] for r in addressed
        ]
        assert len(predecessor["files"]) >= 3
        s.finish(
            "reservation",
            t,
            b | c.pins([report]),
            original=s.old.QUESTIONS,
            populations=dict(repeated=old, additional=len(source) - old),
            eligible=len(source) >= s.N + 48,
            images=len(ids),
            questions=2 * len(found),
            extra=tally,
            census=census,
            files=files,
        )


if __name__ == "__main__":
    main()
