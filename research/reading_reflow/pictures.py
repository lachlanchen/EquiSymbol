"""Authenticate previously used pages, then rewrap the same ink into a new column."""

import io
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageFont
from fontTools.ttLib import TTFont

from equisymbol.window_reader import windows
from research.answer_transfer.printer import Typesetter, Position
from research.reading_windows import pictures as earlier
from research.visual_reading import reserve as printing

from . import study as s
from .study import c, old

WITNESS = "b62b4d67e4a565583b845ba98663100e92c4875c08330e23bf2015a3b8819ee8"
FACES = {
    "en": (
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        0,
        "8f2c103bfa3fd5de71f1b92b18f21906b5a26871fb7e19a9a4c9af539c3cc7ab",
    ),
    "zh": (
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        2,
        "93069d8e9e45d515cc421c971a79e6a5777704b348e36a9ef86578bf58adef77",
    ),
}
BOOK = "images.zip"
INDEX = "index.gz"


class Other(Typesetter):
    def __init__(self, language):
        self.language = language
        name, ix, h = FACES[language]
        self.path = c.check(Path(name), h)
        self.font = ImageFont.truetype(str(self.path), 25, index=ix)
        with TTFont(self.path, fontNumber=ix) as f:
            self.codes = set(f.getBestCmap())
        self.prior = printing.Print(language)

    def stamp(self, x):
        a = super().stamp(x)
        return self.prior.stamp(x) if a is None else a

    def render(self, text):
        assert text and self.supports(text)
        advances = [self.stamp(x).advance for x in text]
        runs = []
        start = 0
        while start < len(text):
            used = 0.0
            spaces = 0
            pos = start
            while pos < len(text) and used + advances[pos] <= 754.0:
                used += advances[pos]
                pos += 1
                if text[pos - 1].isspace():
                    spaces = pos
            if pos < len(text) and spaces > start and self.language == "en":
                pos = spaces
            assert start < pos
            runs.append(text[start:pos])
            start = pos
        assert "".join(runs) == text
        canvas = np.zeros((48 + 40 * len(runs), 802), np.uint8)
        places = []
        missing = 0
        for j, row in enumerate(runs):
            cursor = 24.0
            for char in row:
                item = self.stamp(char)
                missing += int(super().stamp(char) is None)
                x = round(cursor) + item.offset[0]
                y = 54 + j * 40 + item.offset[1]
                h, w = item.paint.shape
                area = canvas[y : y + h, x : x + w]
                np.maximum(area, item.paint, out=area)
                mid = (int(cursor + item.advance * 0.5), 44 + 40 * j)
                places.append(Position(x, y, item.paint, mid))
                cursor += item.advance
        # Pale ivory, equal optical density in all channels.
        image = Image.fromarray(
            np.uint8(
                np.rint((1.0 - canvas[:, :, None] / 255.0) * np.array([252, 249, 235]))
            )
        )
        assert image.mode == "RGB"
        return image, places, missing


def sheets(font, extra, text):
    basic, bx = font.print(text)
    serif, locations, count = extra.render(text)
    buf = io.BytesIO()
    serif.save(buf, format="PNG")
    return {
        "clean": (printing.encode(basic, "clean"), basic.size, bx, 0),
        "jpeg": (printing.encode(basic, "jpeg"), basic.size, bx, 0),
        "serif": (buf.getvalue(), serif.size, locations, count),
    }


def main(enrolled, pre):
    a = [c.check(fn, h) for fn, _, h in FACES.values()]
    t, b = s.begin(
        "pictures",
        s.R / "pictures.py",
        s.R / "reserve.py",
        s.path("reserve"),
        s.path("preflight"),
        old.path("pictures"),
        *earlier.paths(),
        *a,
    )
    book = s.read("reserve", enrolled)
    assert s.read("preflight", pre)["strips"] == c.sha(s.path("strips"))
    prior = old.read("pictures", WITNESS)
    original = iter(old.rows(prior, earlier.INDEX))
    fonts = {k: (printing.Print(k), Other(k)) for k in s.LANG}
    records = []
    stats = defaultdict(Counter)
    visited = {}

    def pack(f):
        with ZipFile(f, "w") as archive, ZipFile(
            old.file(prior, earlier.PAGES)
        ) as photos:
            for i, r in enumerate(s.rows(book, "sources.gz")):
                panel, lang, group, text, ask = (
                    r[k] for k in ("panel", "language", "group", "passage", "question")
                )
                assert "sites" not in r and "absent" not in r
                count = stats[panel + "/" + lang]
                if group not in visited:
                    media = {}
                    sizes = {}
                    for name, (raw, shape, boxes, fallback) in sheets(
                        *fonts[lang], text
                    ).items():
                        assert len(boxes) == len(text)
                        h = c.digest(raw)
                        if panel == "previous" and name != "serif":
                            assert photos.read(h) == raw
                            count["identical_previous"] += 1
                        archive.writestr(h, raw)
                        media[name] = h
                        sizes[name] = shape
                        count[name + "_fallback"] += fallback
                        count[name + "_pixels"] += shape[0] * shape[1]
                    count["pages"] += 1
                    count["marks"] += len(text)
                    visited[group] = c.digest(text), media, sizes
                h, media, sizes = visited[group]
                assert h == c.digest(text)
                rec = dict(
                    **r,
                    index=i,
                    windows=len(windows(len(text), len(ask))),
                    images=media,
                    sizes=sizes,
                )
                if panel == "previous":
                    x = next(original)
                    assert x["images"] == {k: media[k] for k in earlier.MEDIA}
                    assert all(
                        rec[k] == v for k, v in x.items() if k not in ("size", "images")
                    )
                records.append(rec)
            assert next(original, None) is None
            assert len(records) == book["questions"] == 2 * len(visited)
            assert (
                len(archive.namelist())
                == len(set(archive.namelist()))
                == len(visited) * 3
            )

    files = {BOOK: c.install(s.W / BOOK, pack), INDEX: c.rows(s.W / INDEX, records)}
    s.finish(
        "pictures",
        t,
        b,
        files=files,
        reserve=enrolled,
        preflight=pre,
        stats=stats,
        questions=len(records),
    )


def requests(book, mode):
    with ZipFile(s.file(book, BOOK)) as z:
        for r in s.rows(book, INDEX):
            if mode in ("typed", "general"):
                if r["panel"] != "further":
                    continue
                views = ["typed" if mode == "typed" else "clean"]
            else:
                views = s.VIEWS
            for k in views:
                text = r["passage"]
                raw = text if k == "typed" else z.read(r["images"][k])
                if k != "typed":
                    assert c.digest(raw) == r["images"][k]
                meta = dict(
                    id=r["id"],
                    family=r["group"],
                    kind=r["panel"],
                    language=r["language"],
                    view=k,
                    page=c.digest(text),
                    image=c.digest(raw),
                    question=c.digest(r["question"]),
                    marks=len(text),
                    prompt=len(r["question"]),
                    nominal=r["windows"],
                )
                yield meta, raw, r["question"]


if __name__ == "__main__":
    main(*sys.argv[1:])
