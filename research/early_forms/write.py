"""Collect suggestion streams and controls before opening either answer ledger."""

from zipfile import ZIP_STORED, ZipFile
from time import perf_counter
import sys
import numpy as np
from equisymbol.document_eye import earlier as ink, literal_reading
from research.book_history import directory
from research.reading_library import editions as ed
from . import study as t
from .study import c, h
from .roster import plates, scan

PROBES = ("student", "shuffle", "column", "bank", "uniform")


def add(packet, media, seen):
    row, tape, img = packet
    for name, blob in ((row["encoded"] + ".eqg", tape), (row["image"] + ".png", img)):
        if name not in seen:
            media.writestr(name, blob)
            seen.add(name)
    return row


def answer(candidates, media, seen):
    out = (
        add(ink.render(literal_reading.mark(candidates[0]["text"])), media, seen)
        if candidates
        else None
    )
    return {"suggestions": candidates, "answer": out}


def present(reader, stream, shuffle, archive, seen):
    strip, obs, p = reader.observe(stream)
    candidate = ink.features(p)
    votes = {
        "student": ink._prob(candidate @ reader.weights)
        if p.any()
        else np.zeros(len(reader.names)),
        "shuffle": ink._prob(candidate @ shuffle)
        if p.any()
        else np.zeros(len(reader.names)),
        "column": reader.later(obs),
        "bank": ink.mix(p[2]),
        "uniform": ink.mix(p),
    }
    arms = {k: answer(reader.ranked(v), archive, seen) for k, v in votes.items()}
    packet = ink.render(strip)
    source = add(packet, archive, seen)
    start = perf_counter()
    reply = reader.read(packet[1])
    wall = perf_counter() - start
    assert reply.record["source"] == source
    assert all(reply.record[k] == v for k, v in arms["student"].items())
    if len(strip) == 1:
        single = reader.read(ink.png(strip.cells[0].original()))
        assert single == reply
    return (
        dict(arms=arms, source=source, call_s=wall, packet=reply.record),
        p,
        np.stack(list(votes.values())),
    )


def main(pin):
    tick, bind = t.begin(
        "write",
        t.path("fit"),
        t.R / "write.py",
        t.S / "literal_reading.py",
        t.R / "roster.py",
        h.R / "directory.py",
    )
    model = t.read("fit", pin)
    roster = t.read("roster", model["roster"])
    samples = c.read(t.file(roster, t.PANELS))
    assert len(samples) == 144
    start = perf_counter()
    reader = literal_reading.Reader.load(
        t.file(model, t.MODEL), model["files"][t.MODEL]
    )
    camera = scan.camera()
    index, book = directory.get(t.INDEX)
    setup = perf_counter() - start
    assert reader.column.names == book.names
    shift = t.rotation([(r["panel"], r["book"]) for r in samples])
    shuffle = ink.checked(model["fits"]["shuffle"]["weights"])
    d = len(reader.names)
    # Store each actual optical vote, in the same order as the physical letters.
    laws = np.zeros((len(samples), 2, 3 + len(PROBES) + 1, d), dtype=np.float64)
    rows = []
    seen = set()

    def collect(fd):
        with ZipFile(fd, "w", compression=ZIP_STORED) as media:
            for i, r in enumerate(samples):
                name = r["book"]
                page = r["page"]
                raw, leaf, record = book.originals(
                    camera, c.check(ed.book(name), index["pdf"][name]), name, page
                )
                assert (
                    plates.signature(raw) == r["raster"]
                    and c.digest(plates.encode(raw)) == r["png"]
                )
                active = record["status"] == "ready"
                col = ink.history.column(leaf)
                assert record["key"] == col.fingerprint
                full = (
                    reader.later(reader.column.measure(col)) if active else np.zeros(d)
                )
                original = answer(reader.ranked(full), media, seen)
                widths = {}
                for s in (1, 2):
                    if active and len(col) >= s:
                        out, channels, votes = present(
                            reader, ink.Folio(col.cells[:s]), shuffle, media, seen
                        )
                        laws[i, s - 1, :3] = channels[:, s - 1]
                        laws[i, s - 1, 3:-1] = votes
                    else:
                        out = dict(
                            source=None,
                            arms={k: answer([], media, seen) for k in PROBES},
                            call_s=None,
                            packet=None,
                        )
                    laws[i, s - 1, -1] = full
                    out["arms"]["full"] = original
                    widths[str(s)] = out
                rows.append(
                    dict(
                        sample=r, index=i, record=record, widths=widths, donor=shift[i]
                    )
                )
                if (i + 1) % 24 == 0:
                    print(i + 1, len(samples), "pages", flush=True)
        for i, row in enumerate(rows):
            for s, rec in row["widths"].items():
                rec["arms"]["exchanged"] = rows[shift[i]]["widths"][s]["arms"][
                    "student"
                ]

    c.install(t.W / t.MEDIA, collect)
    c.rows(t.W / t.MARKS, rows)
    c.install(t.W / t.CELLS, lambda fd: np.save(fd, laws, allow_pickle=False))
    t.publish(
        "write",
        tick,
        bind,
        (t.MEDIA, t.MARKS, t.CELLS),
        fit=pin,
        received=len(rows),
        laws=laws.shape,
        media=len(seen),
        setup_s=setup,
        arms=list(t.METHODS),
        durations={
            s: [
                float(v)
                for v in np.quantile(
                    [
                        r["widths"][s]["call_s"]
                        for r in rows
                        if r["widths"][s]["source"]
                    ],
                    [0.5, 0.95],
                )
            ]
            for s in ("1", "2")
        },
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
