"""Reserve printed sources. No neural inference or answer data."""

import sys
import cv2
import fitz
from PIL import Image, ImageDraw, ImageFont
from research.history_inquiry import reserve
from research.reading_paths import roster
from research.book_history import sources
from research.book_history.sources import plates, pictures, propose
from research.book_history.study import c, ed
from . import study as s
from .study import h

PROPOSALS = "proposals.json"


def select():
    known, rasters = sources.previous()
    opened = (
        c.read(roster.HISTORY, roster.HISTORY_PIN)["cases"]
        + c.read(s.INQUIRY, s.QPIN)["cases"]
    )
    known.update((r["book"], r["page"]) for r in opened)
    known.update(
        (r["edition"], r["page"]) for r in c.read(reserve.P, reserve.K)["locations"]
    )
    rasters.update(r["raster"] for r in opened)
    used = {}
    cases = []
    for book in h.BOOKS:
        a, b, extra = plates.WINDOW[book]

        def rank(i):
            return c.digest(f"GateOpening1/{book}/{i}")

        with fitz.open(ed.book(book)) as doc:
            known.update((book, i) for i in ed.choose(book, len(doc)))
            known.update((book, i) for i in extra)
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
                if got == s.N:
                    break
            assert got == s.N
            used[book] = dict(
                available=len(pool),
                repeat=skip,
                drawn=got,
                pages=len(doc),
                pdf=c.sha(ed.book(book)),
            )
    return used, cases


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
            sheet_path = s.WORK / f"review-{i//n:02}.png"
            sheets.append(c.install(sheet_path, lambda f: sheet.save(f, format="PNG")))
    assert len(sheets) * n == len(cases)
    return c.save(s.WORK / PROPOSALS, records), sheets


def main(pin):
    assert pin == s.PLAN
    t, b = s.start(
        "openings",
        s.R / "reserve.py",
        roster.HISTORY,
        reserve.P,
        s.INQUIRY,
        h.R / "sources.py",
        ed.b.R / "editions.py",
        "research/history_inquiry/reserve.py",
        "research/reading_paths/roster.py",
        "research/annotate_stream_plates.py",
        *sources.EARLIER,
        plates.RESERVATION,
        plates.PUBLIC / "routing/references.json",
        "research/stream_agreement_sources.py",
        "research/stream_line_data.py",
        "research/stream_pointer_sources.py",
    )
    cv2.setNumThreads(1)
    counts, cases = select()
    assert len(cases) == 2 * s.N
    proposals, sheets = annotate(cases)
    assert len(sheets) == 8
    s.end(
        "openings", t, b, cases=cases, books=counts, proposals=proposals, sheets=sheets
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
