"""Typeset previously unseen articles. No supplied coordinates enter the camera."""

from collections import Counter
from contextlib import ExitStack
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageFont
from fontTools.ttLib import TTFont

from . import study as s, reserve
from .study import c

FACE = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
INDEX = 2
FIELD = 900
LINES = 32
LIMIT = 3200
LEADING = 36
MARGIN = 40
SIZE = (FIELD + 2 * MARGIN, LINES * LEADING + 2 * MARGIN)
MANIFEST = "sheets.jsonl.gz"
IMAGES = "typeset.zip"


class Type:
    def __init__(self):
        self.font = ImageFont.truetype(
            str(FACE), 24, index=INDEX, layout_engine=ImageFont.Layout.BASIC
        )
        with TTFont(FACE, fontNumber=INDEX) as names:
            self.available = set(names.getBestCmap())
        self.symbols = Counter()
        self.unknown = Counter()
        self.empty = Counter()

    @lru_cache(maxsize=32768)
    def cell(self, c):
        advance = round(self.font.getlength(c))
        image, (x, y) = self.font.getmask2(c, mode="L", anchor="ls")
        w, h = image.size
        if w == 0 or h == 0 or image.getbbox() is None:
            return advance, x, y, None
        return advance, x, y, np.asarray(image, dtype="u1").reshape(h, w)

    def lines(self, text):
        first = 0
        while first < len(text):
            i = first
            at = 0
            while i < len(text) and i - first < LIMIT:
                width = self.cell(text[i])[0]
                if at + width > FIELD:
                    break
                at += width
                i += 1
            if i <= first:
                raise ValueError("Incompatible letter width")
            if i < len(text):
                split = text.rfind(" ", max(first, i - 16), i)
                if split >= first:
                    i = split + 1
            yield first, i
            first = i

    def page(self, text, rows):
        page = np.zeros(SIZE[::-1], np.uint8)
        for k, (a, b) in enumerate(rows):
            base = MARGIN + 27 + LEADING * k
            left = MARGIN
            for char in text[a:b]:
                width, x, y, image = self.cell(char)
                self.symbols[char] += 1
                if ord(char) not in self.available:
                    self.unknown[char] += 1
                if image is not None:
                    top, start = base + y, left + x
                    assert start >= 0 and top >= 0
                    region = page[
                        top : top + image.shape[0], start : start + image.shape[1]
                    ]
                    assert region.shape == image.shape
                    np.maximum(region, image, out=region)
                elif char != " ":
                    self.empty[char] += 1
                left += width
            assert left - MARGIN <= FIELD
        raw = BytesIO()
        Image.fromarray(255 - page).save(raw, format="PNG", compress_level=2)
        return raw.getvalue()

    def draw(self, text):
        if reserve.clean(text) != text or not text:
            raise ValueError("Expected a prepared article")
        batch = []
        for a, b in self.lines(text):
            if batch and (len(batch) == LINES or b - batch[0][0] > LIMIT):
                yield batch, self.page(text, batch)
                batch = []
            batch.append((a, b))
        if batch:
            yield batch, self.page(text, batch)


def layout(docs, kind, z):
    clock = perf_counter()
    paths = set()
    total = Counter()
    for pos, doc in enumerate(docs):
        body = doc["body"]
        out = []
        cursor = 0
        for rows, png in kind.draw(body):
            key = c.digest(png)
            if key not in paths:
                z.writestr(key, png)
                paths.add(key)
            assert rows[0][0] == cursor
            for a, b in rows:
                assert 0 <= a < b <= len(body)
            cursor = rows[-1][1]
            out.append(dict(key=key, first=rows[0][0], last=cursor, lines=rows))
        assert cursor == len(body)
        total[doc["language"]] += len(out)
        if pos % 8 == 7:
            print(
                "documents",
                pos + 1,
                "images",
                dict(total),
                "seconds",
                round(perf_counter() - clock, 3),
                flush=True,
            )
            assert (s.W / IMAGES).stat().st_size < 6 << 30
        yield dict(
            language=doc["language"], ordinal=doc["ordinal"], key=doc["key"], fields=out
        )


def check(res, docs):
    with ZipFile(s.file(res, IMAGES)) as z:
        present = set()
        n = Counter()
        max_fields = 0
        for row, doc in zip(s.rows(res, MANIFEST), docs, strict=True):
            assert (
                row["key"] == doc["key"]
                and doc["ordinal"] == row["ordinal"]
                and row["language"] == doc["language"]
            )
            expected = 0
            max_fields = max(max_fields, len(row["fields"]))
            for f in row["fields"]:
                assert f["first"] == expected and f["last"] <= expected + LIMIT
                for x, y in f["lines"]:
                    assert x == expected and y > x
                    expected = y
                assert expected == f["last"]
                data = z.read(f["key"])
                assert c.digest(data) == f["key"]
                with Image.open(BytesIO(data)) as pic:
                    assert pic.mode == "L" and pic.size == SIZE
                    pic.verify()
                present.add(f["key"])
                n[doc["language"]] += 1
            assert expected == len(doc["body"])
        assert set(z.namelist()) == present and len(z.infolist()) == len(present)
    return dict(images=n, distinct=len(present), longest=max_fields)


def main(pin):
    t, b = s.begin(
        "render",
        s.R / "print_pages.py",
        s.R / "reserve.py",
        FACE,
        c.check(s.path("source"), pin),
    )
    inputs = s.read("source", pin)
    docs = list(s.rows(inputs, reserve.DATA))
    typecase = Type()
    with ExitStack() as stack:
        archive = stack.enter_context(ZipFile(s.W / IMAGES, "x", allowZip64=True))
        notes = c.rows(s.W / MANIFEST, layout(docs, typecase, archive))
    missing = "unsupported.json"
    files = {
        MANIFEST: notes,
        IMAGES: c.sha(s.W / IMAGES),
        missing: c.save(
            s.W / missing, dict(unknown=typecase.unknown, empty=typecase.empty)
        ),
    }
    totals = check(dict(files=files), docs)
    summary = {
        name: dict(unique=len(k), positions=sum(k.values()))
        for name, k in (
            ("input", typecase.symbols),
            ("unsupported", typecase.unknown),
            ("empty", typecase.empty),
        )
    }
    s.finish(
        "render", t, b, files=files, source=pin, pixels=SIZE, coverage=summary, **totals
    )
    print(totals, summary, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
