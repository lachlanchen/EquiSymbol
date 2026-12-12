"""Select new unmarked whole pages before the first question fit."""

import argparse
from collections import Counter
from contextlib import closing
import os
import fitz
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

from research.stream_agreement_sources import enrolled
from research.stream_plate_sources import (
    BOOKS,
    PUBLIC,
    PRIVATE,
    WINDOW,
    split,
    source,
    draw,
    signature,
    encode,
    read,
    write,
    hashed,
    sha,
    acquire,
)
from research.annotate_stream_plates import propose
from research.stream_line_data import database
from research.stream_caption_pages import inputs

D = PRIVATE / "whole"
P = PUBLIC.parent / "whole"
SOURCE = P / "sources.json"
ROWS = D / "roster.json"
RAW = D / "proposals.json"
BEFORE = "da481be87efaabd0562d619c9b6fef651011f57a2315d81470ab71fdbebd14f4"
REPLAY = "631fea839b1a45d496a7fbe0f7ded5ec00e302e2319e5b78bf68d9a6a01f21cc"


def earlier():
    from research.stream_pointer_sources import selected

    return selected("5e4d1d718cb9da80bbfb5f3f7b082c000eea181c1b92aec22036344115db07a1")


def links():
    m = PUBLIC / "mount-replay.json"
    if sha(m) != REPLAY:
        raise ValueError("Unexpected camera")
    return {
        str(p): sha(p)
        for p in (
            m,
            PUBLIC.parent / "pointer" / "sources.json",
            "research/stream_whole_questions.py",
            "research/stream_pointer_sources.py",
            P / "plan.md",
            Path("research/stream_whole_sources.py"),
            "research/stream_plate_sources.py",
            "research/stream_agreement_sources.py",
            "research/stream_line_data.py",
            "research/annotate_stream_plates.py",
        )
    }


def reserve():
    if SOURCE.exists() or ROWS.exists():
        raise FileExistsError(SOURCE)
    D.mkdir(parents=True, exist_ok=True)
    records = (
        earlier()
        + list(enrolled(BEFORE))
        + [r for part in ("fit", "dev", "test", "new") for r in inputs(part)]
    )
    used = {r["id"] for r in records}
    rasters = {r["raster"] for r in records}
    rows = []
    books = {}
    for b in BOOKS[:2]:
        lo, hi, _ = WINDOW[b]
        pages = [i for i in range(lo, hi + 1) if split(i) == "fit" and f"{b}/{i}" not in used]

        def rank(i):
            return hashed(f"whole-column/1/{b}/{i}".encode("ascii"))

        with closing(database(b)) as db:
            count = {
                r[0]: r[1]
                for r in db.execute(
                    "select page,count(*) from ocr_reading where trim(text)<>'' group by page"
                )
            }
        path = source(b)
        records = []
        excluded = 0
        with fitz.open(path) as doc:
            for i in sorted(pages, key=rank):
                original = draw(doc, i)
                h = signature(original)
                if h in rasters:
                    excluded += 1
                    continue
                data = encode(original)
                fingerprint = hashed(data)
                f = PRIVATE / "inputs" / (fingerprint + ".png")
                if not f.exists():
                    f.write_bytes(data)
                row = dict(
                    id=f"{b}/{i}",
                    part="follow",
                    book=b,
                    page=i,
                    png=fingerprint,
                    raster=h,
                    rank=rank(i),
                    size=list(original.size),
                    earlier=False,
                    ordinal=len(rows),
                    text_rows=count.get(i, 0),
                )
                assert acquire(row).tobytes() == original.tobytes()
                rows.append(row)
                records.append(row)
                rasters.add(h)
                if len(records) == 32:
                    break
        assert len(records) == 32
        books[b] = dict(
            pdf=sha(path),
            possible=len(pages),
            exact_repeats=excluded,
            pages=len(records),
            earlier_ocr=sum(bool(r["text_rows"]) for r in records),
            text_rows=sum(r["text_rows"] for r in records),
        )
    write(ROWS, rows)
    write(SOURCE, dict(bindings=links(), roster=sha(ROWS), books=books, run=os.getenv("INVOCATION_ID")))
    print(sha(SOURCE), books)


def selected(pin):
    if not pin or sha(SOURCE) != pin:
        raise ValueError("Wrong roster")
    x = read(SOURCE)
    if sha(ROWS) != x["roster"] or x["bindings"] != links():
        raise ValueError("Altered selection")
    records = read(ROWS)
    assert [r["ordinal"] for r in records] == list(range(64))
    return records


def prepare(pin):
    cv2.setNumThreads(1)
    entries = []
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    if RAW.exists():
        raise FileExistsError(RAW)
    for q in selected(pin):
        image = acquire(q)
        p = propose(q, image)
        entries.append(p)
        normalized = image.crop((630, 0, 1080, image.height)).convert("RGB")
        outline = ImageDraw.Draw(normalized)
        for box in p["hits"]:
            a, b, x, y = box["box"]
            outline.rectangle((a - 644, b, x - 645, y - 1), outline="red", width=2)
        k = q["ordinal"]
        if k % 8 == 0:
            sheet = Image.new("RGB", (8 * 180, 710), "white")
        gray = normalized.resize((180, 660), Image.Resampling.LANCZOS)
        sheet.paste(gray, (k % 8 * 180, 46))
        ImageDraw.Draw(sheet).text(
            (k % 8 * 180 + 7, 12), f"{k} ({len(p['hits'])})", font=font, fill="black"
        )
        if k % 8 == 7:
            sheet.save(D / f"review-{k//8}.png")
    write(RAW, entries)
    print(sha(RAW), Counter(len(p["hits"]) for p in entries))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode")
    arg = parser.parse_args()
    if arg.mode == "reserve":
        reserve()
    else:
        prepare(arg.mode)
