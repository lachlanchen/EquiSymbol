"""One uncut page per article. Only source columns are accessible here."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from time import perf_counter
import sys
import os
from zipfile import ZipFile

import numpy as np
from PIL import Image

from research.answer_transfer import printer
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write

from . import data

RULE = "ef2b179c4c8c15e506724b5aa8c705d926414cc8c2a2b00fd30778d0109b3ded"
PATH = data.PRIVATE / "page-inputs.zip"
LEDGER = data.PRIVATE / "page-order.jsonl.gz"
OUT = data.PUB / "paper.json"
SCRIPT = ("research/reading_across_pages/paper.py", "research/answer_transfer/printer.py")


class Press(printer.Typesetter):
    def __init__(self):
        super().__init__("en")
        self.alternate = printer.Typesetter("zh")
        self.ink = data.BookInput("trained").symbols.alphabet.spelling
        self.counts = Counter()

    @lru_cache(maxsize=24000)
    def choice(self, c):
        value = super().stamp(c)
        if value is not None:
            return value, "serif"
        value = self.alternate.stamp(c)
        if value is not None:
            return value, "alternate"
        p = self.ink.cell(c).original().convert("L").resize((28, 28), Image.Resampling.LANCZOS)
        return printer.Stamp(28.0, (0, -25), 255 - np.asarray(p)), "digital"

    def stamp(self, c):
        return self.choice(c)[0]

    def layout(self, title, body):
        """Break each field separately, preserving spaces and even missing marks."""
        for c in title + body:
            self.counts[self.choice(c)[1]] += 1
        lines = list(self.lines(title)) + list(self.lines(body))
        margin, step = printer.MARGIN, printer.GAP
        canvas = np.zeros((2 * margin + step * len(lines), printer.WIDTH + 2 * margin), np.uint8)
        for row, s in enumerate(lines):
            x = float(margin)
            for c in s:
                t = self.stamp(c)
                left = round(x) + t.offset[0]
                top = margin + row * step + printer.BASE + t.offset[1]
                h, w = t.paint.shape
                region = canvas[top : top + h, left : left + w]
                if left < 0 or top < 0 or region.shape != (h, w):
                    raise ArithmeticError("Glyph has left the page")
                np.maximum(region, t.paint, out=region)
                x += t.advance
        return Image.fromarray(255 - canvas)

    def article(self, title, body):
        page = self.layout(title, body)
        raw = BytesIO()
        page.save(raw, "PNG", compress_level=4)
        return raw.getvalue(), list(page.size)


def bindings(source):
    if sha(data.PUB / "inference.md") != RULE or not __debug__:
        raise ValueError("Rendering conditions changed")
    return dict(
        source=source,
        protocol=RULE,
        fonts={k: v[2] for k, v in printer.FONTS.items()},
        implementation={name: sha(name) for name in SCRIPT},
    )


def verify(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Supply the print-panel digest")
    record = read(OUT)
    assert record["binding"] == bindings(record["binding"]["source"])
    assert sha(PATH) == record["archive"] and sha(LEDGER) == record["ledger"]
    rows = list(load_rows(LEDGER, record["ledger"]))
    assert len(rows) == record["questions"] == data.COUNT
    assert {row["rank"] for row in rows} == set(range(data.COUNT))
    assert sum(len(row["images"]) for row in rows) == record["pages"]
    return record, rows


def pictures(z, row):
    out = []
    for rec in row["images"]:
        blob = z.read(rec["member"])
        if sha256(blob).hexdigest() != rec["sha256"]:
            raise ValueError("Page PNG mismatch")
        out.append(blob)
    return out


def requests(meta):
    target = list(load_rows(data.TARGET, meta["validation"]))
    assert len(target) == data.N_DEV
    selected = data.selection([row["id"] for row in target])
    indices = sorted(
        (row["print_order"], row["order"]) for row in target if row["print_order"] is not None
    )
    assert indices == list(enumerate(selected))
    return target


def write_pages(source, meta):
    reserved = requests(meta)
    press = Press()
    rows = []
    shapes = Counter()
    with ZipFile(PATH, "x") as book:
        for r, (key, q, pages, missing) in zip(reserved, data.sources(data.files()[-1:]), strict=True):
            assert r["id"] == key and missing is None and r["source"] == data.fingerprint(q, pages)
            slot = r["print_order"]
            if slot is None:
                continue
            originals = []
            for i, (t, b) in enumerate(pages):
                png, shape = press.article(t, b)
                member = f"{slot:03}/{i:02}.png"
                book.writestr(member, png)
                originals.append(dict(sha256=sha256(png).hexdigest(), member=member, size=shape))
                shapes[shape[1]] += 1
            rows.append(dict(id=key, rank=slot, order=r["order"], source=r["source"], images=originals))
            if len(rows) % 64 == 0:
                print("printed", len(rows), sum(shapes.values()), flush=True)
    rows.sort(key=lambda x: x["rank"])
    receipt = save_rows(LEDGER, rows)
    assert list(load_rows(LEDGER, receipt)) == rows and len(rows) == data.COUNT
    with ZipFile(PATH) as book:
        assert len(set(book.namelist())) == len(book.namelist()) == sum(shapes.values())
        for row in rows:
            for png, record in zip(pictures(book, row), row["images"], strict=True):
                with Image.open(BytesIO(png)) as page:
                    assert list(page.size) == record["size"] and page.mode == "L"
                    page.load()
    return dict(
        binding=bindings(source),
        ledger=receipt,
        archive=sha(PATH),
        questions=len(rows),
        pages=sum(shapes.values()),
        minimum_height=min(shapes),
        maximum_height=max(shapes),
        cells=dict(press.counts),
        bytes=PATH.stat().st_size,
    )


def main(source, protocol):
    start = perf_counter()
    os.umask(0o077)
    root = data.src.bounds(10, False)
    if protocol != RULE or any(p.exists() for p in (OUT, PATH, LEDGER)):
        raise ValueError("Need the registered fresh source panel")
    spec = bindings(source)
    z = write_pages(source, data.verify(source))
    assert spec == z["binding"]
    z["cost"] = data.src.receipt(root, start)
    assert not z["cost"]["swap_bytes"] and z["cost"]["seconds"] < 5400
    write(OUT, z)
    verify(sha(OUT))
    print("terminal", sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
