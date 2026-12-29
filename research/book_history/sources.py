"""Nominate 96 printed openings and prepare their private review sheets."""

import fitz
import cv2
import sys
from PIL import Image, ImageDraw, ImageFont

from research.scan_alphabet import choose as old
from research.annotate_stream_plates import propose
from . import study as h
from .study import ed, c

plates = old.plates
PAIRED = c.BASE / "paired-ink/sources.json"
EARLIER = {
    old.OUT: "d1b212faec54f6fcb1c191627e1d11c0b20b61d99600347c9d6ed208db8e3aa0",
    PAIRED: "9be7938ab96a5dee14fdae9ccde0865cb78f974cc818f0238d2b9585050859fe",
}
PROPOSALS = "proposals.json"


def previous():
    known = old.previous()
    for path, pin in EARLIER.items():
        known += c.read(path, pin)["cases"]
    assert len(known) == 305 + 128
    ids = {(r["book"], r["page"]) for r in known}
    rasters = {r["raster"] for r in known}
    for kind in ("dev", "test"):
        ids.update(plates.existing(kind))

    def collect(tree):
        if isinstance(tree, dict):
            if tree.get("book") in h.BOOKS and isinstance(tree.get("page"), int):
                ids.add((tree["book"], tree["page"]))
            for e in tree.values():
                collect(e)
        elif isinstance(tree, list):
            for e in tree:
                collect(e)

    for path in (plates.RESERVATION, plates.PUBLIC / "routing/references.json"):
        collect(c.read(path))
    return ids, rasters


def chosen():
    known, rasters = previous()
    used = {}
    cases = []
    for book in h.BOOKS:
        a, b, _ = plates.WINDOW[book]

        def rank(i):
            return c.digest(f"HistoryOpening1/{book}/{i}")

        with fitz.open(ed.book(book)) as doc:
            known.update((book, i) for i in ed.choose(book, len(doc)))
            pool = sorted(
                [
                    i
                    for i in range(a, b + 1)
                    if plates.split(i) == "fit" and (book, i) not in known
                ],
                key=rank,
            )
            got = skip = 0
            for page in pool:
                sample = plates.draw(doc, page)
                image = plates.signature(sample)
                if image in rasters:
                    skip += 1
                    continue
                rasters.add(image)
                key = c.digest(plates.encode(sample))
                cases.append(
                    dict(
                        page=page,
                        book=book,
                        id=f"{book}/{page}",
                        ordinal=len(cases),
                        size=list(sample.size),
                        png=key,
                        raster=image,
                        rank=rank(page),
                    )
                )
                got += 1
                if got == h.N:
                    break
            assert got == h.N
            used[book] = dict(
                available=len(pool),
                repeat=skip,
                drawn=got,
                pages=len(doc),
                pdf=c.sha(ed.book(book)),
            )
    return used, cases


def pictures(cases):
    for book in h.BOOKS:
        with fitz.open(ed.book(book)) as doc:
            for row in cases:
                if row["book"] == book:
                    picture = plates.draw(doc, row["page"])
                    assert (
                        c.digest(plates.encode(picture)) == row["png"]
                        and plates.signature(picture) == row["raster"]
                    )
                    yield row, picture


def annotate(cases):
    # The left title and the entire vertical plate are shown to the reviewer.
    # Sampling and the network receive no annotation coordinates.
    cv2.setNumThreads(1)
    records = []
    sheets = []
    n = 6
    for row, page in pictures(cases):
        i = row["ordinal"]
        assert i == len(records)
        record = propose(row, page)
        records.append(record)
        if i % n == 0:
            sheet = Image.new("RGB", (320 * n, 1210), "#eee")
        plain = page.convert("RGB")
        full = plain.crop((0, 0, 680, min(620, page.height))).resize(
            (314, 290), Image.Resampling.LANCZOS
        )
        pen = ImageDraw.Draw(plain)
        for item in record["hits"]:
            pen.rectangle(item["box"], outline="#cb2848", width=2)
        band = plain.crop((622, 0, 1050, page.height)).resize(
            (282, 876), Image.Resampling.LANCZOS
        )
        x = i % n * 320
        sheet.paste(full, (x, 30))
        sheet.paste(band, (x + 16, 325))
        ImageDraw.Draw(sheet).text(
            (x + 4, 3),
            f"{i} / {row['page']}   ({len(record['hits'])})",
            fill="black",
            font=ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 19
            ),
        )
        if i % n == n - 1:
            sheet_path = h.W / f"review-{i//n:02}.png"
            sheets.append(c.install(sheet_path, lambda f: sheet.save(f, format="PNG")))
    assert len(sheets) * n == len(cases)
    return c.save(h.W / PROPOSALS, records), sheets


def main(edition_pin):
    c.check(ed.b.path("editions"), edition_pin)
    tick, bind = h.begin(
        "pages",
        h.R / "sources.py",
        ed.b.path("editions"),
        *EARLIER,
        plates.RESERVATION,
        plates.PUBLIC / "routing/references.json",
        plates.EVIDENCE / "pages.json",
        plates.EVIDENCE / "optical-panel.json",
        "research/scan_alphabet/choose.py",
        "research/annotate_stream_plates.py",
        "research/stream_plate_sources.py",
        "research/stream_whole_sources.py",
        "research/stream_agreement_sources.py",
        "research/stream_line_data.py",
        "research/stream_pointer_sources.py",
    )
    used, cases = chosen()
    pin = c.save(h.W / "sources.json", cases)
    prep, sheets = annotate(cases)
    h.publish(
        "pages",
        tick,
        bind,
        editions=used,
        cases=cases,
        files={
            "sources.json": pin,
            PROPOSALS: prep,
            **{f"review-{i:02}.png": sha for i, sha in enumerate(sheets)},
        },
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
