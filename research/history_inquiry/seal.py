"""Rebuild original PDF cuts and replay the actual writer before answer access."""

from collections import Counter
from contextlib import ExitStack
from zipfile import ZipFile
import sys

from equisymbol.document_eye import pages, plate_index, book_plates
from equisymbol.visual_dialogue import ink
from research import stream_plate_sources as reservation
from research.book_history import seal as earlier, directory
from research.book_history.study import ed
from research.reading_glance import seal as wide
from . import study as t, questions, write
from .study import c

STAGE = "seal"


def archive(release):
    ledger = t.rows(release, write.LEDGER)
    q = t.read(questions.STAGE, release["questions"])
    roster = t.read("reservation", q["reservation"])["cases"]
    assert len(ledger) == len(roster) == 48
    return ledger, q, roster


def catalog(release):
    _, _, idx, _ = book_plates.plan(release["prior"])
    summary, index = directory.get(c.sha(directory.h.path("directory")))
    assert summary == idx
    return summary, index


def verify_search(photos, row, index):
    k = row["edition"]
    assert set(row["queries"]) == {"standard", "changed"}
    for mode, x in {**row["queries"], "named": row["named"]}.items():
        query, sel = x["proposal"], x["selection"]
        assert query["rgb"] == ink.visual_hash(photos[mode])
        assert list(photos[mode].size) == query["size"]
        assert index.rank(query, k) == sel
        heading = sel["answer"]["page"] if sel["answer"] else None
        if mode == "named":
            assert row["addresses"]["named"] == heading
        else:
            assert x["query"] == pages.identity(photos[mode])
            assert x["heading"] == heading and x["edition"] == k
            if mode == "standard":
                assert all(row["addresses"][key] == x[key] for key in t.RANK)


def verify_sheet(doc, index, i, k, j, physical, archive, used, query, must_write):
    def receive(keys):
        files = {}
        for name in keys:
            member = f"{i}/{j}/{name}"
            assert member not in used
            used.add(member)
            files[name] = archive.read(member)
        return files

    page = plate_index.picture(doc, j)
    meta = index.by_id[k, j]["record"]
    addr = physical["address"]
    assert addr["number"] == j and addr["count"] == len(doc)
    assert pages.identity(page) == meta["raster"]
    assert pages.identity(page.convert("RGB")) == addr["rgb"]
    count = Counter(pages=1)
    packet = physical["plate"]
    if meta["status"] == "ready":
        assert packet["source"] == meta
        assert packet["selection"]["answer"] == {"edition": k, "page": j}
        count.update(earlier.verify_page(receive(packet["sha256"]), packet, meta, page))
        count.update(columns=1)
    else:
        assert packet is None
    a = physical["written"]
    if must_write:
        assert a["question"] == query and a["view"] == addr["rgb"]
        assert a["budget"] == 2560 and a["writer"] == "ink"
        count.update(decisions=wide.replay(a, receive(a["files"])), wide=1)
    else:
        assert a is None
    return count


def authenticate(indexed, source, meta):
    """Both conventions identify these precise pixels, with different headers."""
    assert indexed.mode == "L" and list(indexed.size) == source["size"]
    assert reservation.signature(indexed) == source["raster"]
    assert c.digest(reservation.encode(indexed)) == source["png"]
    assert pages.identity(indexed) == meta["raster"]


def main(pin):
    tick, binding = t.begin(
        STAGE,
        t.R / "seal.py",
        t.path(write.STAGE),
        directory.h.path("directory"),
        "research/stream_plate_sources.py",
        "research/book_history/seal.py",
        "research/book_history/directory.py",
        "research/reading_glance/seal.py",
    )
    w = t.read(write.STAGE, pin)
    ledger, q, roster = archive(w)
    info, index = catalog(w)
    tally, used = Counter(), set()
    with ExitStack() as stack:
        books = {
            k: stack.enter_context(
                plate_index.opened(c.check(ed.book(k), info["pdf"][k]))
            )
            for k in t.BOOKS
        }
        packets = stack.enter_context(ZipFile(t.file(q, questions.PRINT)))
        bundles = stack.enter_context(ZipFile(t.file(w, write.MEDIA)))
        for i, (row, s) in enumerate(zip(ledger, roster, strict=True)):
            k = s["book"]
            assert (
                row["i"] == i == s["ordinal"]
                and row["key"] == s["id"]
                and row["edition"] == k
            )
            photos = {
                mode: questions.read_packet(q, packets, i, mode)
                for mode in questions.FRAMES
            }
            verify_search(photos, row, index)
            a = row["addresses"]
            partner = roster[i - i % 24 + (i + 1) % 24]
            assert (
                a["given"] == s["page"]
                and k == partner["book"]
                and a["exchanged"] == partner["page"]
            )
            assert set(a) == set(t.PRETTY)
            assert set(row["actual"]) == {str(j) for j in a.values() if j is not None}
            page = plate_index.picture(books[k], a["given"])
            authenticate(page, s, index.by_id[k, a["given"]]["record"])
            for j, x in row["actual"].items():
                assert x["address"]["pdf"] == info["pdf"][k]
                tally.update(
                    verify_sheet(
                        books[k],
                        index,
                        i,
                        k,
                        int(j),
                        x,
                        bundles,
                        used,
                        row["queries"]["standard"]["query"],
                        any(a[arm] == int(j) for arm in t.ARMS),
                    )
                )
            tally.update(queries=1, logical=sum(a[arm] is not None for arm in t.ARMS))
        assert len(used) == len(bundles.namelist()) and used == set(bundles.namelist())
    assert all(w[m] == tally[m] for m in ("columns", "logical", "wide"))
    assert w["unique_per_request"] == tally["pages"]
    t.publish(
        STAGE, tick, binding, write=pin, totals=tally, assets=len(used), verified=True
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
