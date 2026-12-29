"""Select fresh printed openings without querying models or transcriptions."""

import sys

import cv2
import fitz
from research.book_history import sources as prior
from research.book_history.study import ed
from research.reading_paths import roster
from . import study as t
from .study import c

P = c.BASE / "reading-paths" / "roster.json"
K = "d48a7dcf75a4d8788520d47f8bf4649ef55fc0bf5f67d2a31e2c56a3fdc77e84"
STAGE = "reservation"
plates = prior.plates


def roster_pages():
    earlier = c.read(roster.HISTORY, roster.HISTORY_PIN)
    queries = c.read(P, K)
    initial, rasters = prior.previous()
    initial.update((x["book"], x["page"]) for x in earlier["cases"])
    initial.update((x["edition"], x["page"]) for x in queries["locations"])
    rasters.update(x["raster"] for x in earlier["cases"])
    records, stats = [], {}
    for book, n in zip(t.BOOKS, (214, 178), strict=True):
        path = ed.book(book)
        old = earlier["editions"][book]
        assert c.sha(path) == old["pdf"]
        lo, hi, extra = plates.WINDOW[book]
        avoid = set(extra) | set(ed.choose(book, old["pages"]))
        avoid.update(i for k, i in initial if k == book)

        def rank(i):
            return c.digest(f"HistoryInquiry1/{book}/{i}")

        pool = sorted(
            (
                i
                for i in range(lo, hi + 1)
                if i not in avoid and plates.split(i) == "fit"
            ),
            key=rank,
        )
        assert len(pool) == n
        skipped = used = 0
        with fitz.open(path) as doc:
            for i in pool:
                pic = plates.draw(doc, i)
                key = plates.signature(pic)
                if key in rasters:
                    skipped += 1
                    continue
                rasters.add(key)
                used += 1
                records.append(
                    dict(
                        page=i,
                        book=book,
                        id=f"{book}/{i}",
                        ordinal=len(records),
                        language="en" if used % 3 == 0 else "zh",
                        size=list(pic.size),
                        png=c.digest(plates.encode(pic)),
                        raster=key,
                        rank=rank(i),
                    )
                )
                if used == t.N:
                    break
        assert used == t.N
        stats[book] = dict(
            available=n, removed_duplicates=skipped, accepted=used, pdf=old["pdf"]
        )
    return records, stats


def main():
    cv2.setNumThreads(1)
    tick, bind = t.begin(
        STAGE,
        t.R / "reserve.py",
        roster.HISTORY,
        P,
        prior.h.R / "sources.py",
        ed.b.R / "editions.py",
        "research/reading_paths/roster.py",
        "research/annotate_stream_plates.py",
        *prior.EARLIER,
        plates.RESERVATION,
        plates.PUBLIC / "routing/references.json",
        plates.EVIDENCE / "pages.json",
        plates.EVIDENCE / "optical-panel.json",
        "research/scan_alphabet/choose.py",
        "research/stream_plate_sources.py",
        "research/stream_whole_sources.py",
        "research/stream_agreement_sources.py",
        "research/stream_line_data.py",
        "research/stream_pointer_sources.py",
    )
    cases, count = roster_pages()
    marks = [prior.propose(row, pic) for row, pic in prior.pictures(cases)]
    assert len(marks) == len(cases) == 48
    files = {"proposals.json": c.save(t.W / "proposals.json", marks)}
    t.publish(STAGE, tick, bind, cases=cases, books=count, files=files)


if __name__ == "__main__":
    assert len(sys.argv) == 1
    main()
