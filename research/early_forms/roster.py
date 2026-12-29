"""Choose distinct original training pages before any new fit."""

from collections import Counter
from research.book_history import sources as prev, directory
from research.reading_library import editions as ed
from equisymbol.document_eye import plate_index as scan

from . import study as t
from .study import c, h, q

plates = prev.plates


def sources():
    a = h.read("pages", t.FIRST)["cases"]
    b = q.read("reservation", t.SECOND)["cases"]
    assert len(a) == 96 and len(b) == 48
    return [
        dict(
            panel=key, **{k: r[k] for k in ("ordinal", "book", "page", "png", "raster")}
        )
        for key, samples in zip(t.TRIALS, (a, b))
        for r in samples
    ]


def main():
    tick, bind = t.begin(
        "roster",
        t.R / "roster.py",
        h.path("pages"),
        q.path("reservation"),
        h.path("directory"),
        h.R / "sources.py",
        h.R / "directory.py",
        "research/stream_plate_sources.py",
        "research/scan_alphabet/choose.py",
        *prev.EARLIER,
        plates.RESERVATION,
        plates.PUBLIC / "routing/references.json",
    )
    index, catalog = directory.get(t.INDEX)
    panels = sources()
    omit, raster = prev.previous()
    address = {(r["book"], r["page"]) for r in panels}
    images = {r["raster"] for r in panels}
    assert len(address) == len(images) == 144
    omit.update(address)
    raster.update(images)
    split = {}
    entries = []
    for name in h.BOOKS:
        a, b, _ = plates.WINDOW[name]
        totals = Counter()
        pdf = ed.book(name)
        c.check(pdf, index["pdf"][name])
        with scan.opened(pdf) as doc:
            omit.update((name, n) for n in ed.choose(name, len(doc)))
            for i in range(a, b + 1):
                if plates.split(i) != "fit" or (name, i) in omit:
                    totals["excluded"] += 1
                    continue
                record = catalog.by_id[name, i]["record"]
                if record["status"] != "ready" or len(record["items"]) < 4:
                    totals["too_short"] += 1
                    continue
                pic = scan.picture(doc, i)
                assert scan.m.pages.identity(pic) == record["raster"]
                key = plates.signature(pic)
                if key in raster:
                    totals["duplicate"] += 1
                    continue
                raster.add(key)
                entries.append(
                    dict(
                        book=name,
                        page=i,
                        raster=key,
                        drawings=len(record["items"]),
                        stream=record["key"],
                    )
                )
                totals["admitted"] += 1
        split[name] = dict(totals)
    assert len(entries) == len(set(r["raster"] for r in entries)) >= 180
    assert not images & {r["raster"] for r in entries}
    c.save(t.W / t.TRAIN, entries)
    c.save(t.W / t.PANELS, panels)
    t.publish(
        "roster",
        tick,
        bind,
        [t.TRAIN, t.PANELS],
        split=split,
        training=len(entries),
        drawings=sum(r["drawings"] for r in entries),
        reserved=len(panels),
        reservation=[t.FIRST, t.SECOND],
        index=t.INDEX,
    )


if __name__ == "__main__":
    main()
