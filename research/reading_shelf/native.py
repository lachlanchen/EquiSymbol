"""Fit nothing on books. Authenticate each volume, then drop its title hint."""

from time import perf_counter
import sys

import numpy as np
import torch
from equisymbol.document_eye import library, runtime, shelf, pages
from research.document_eye import package
from research.document_eye.study import s
from research.reading_library import whole
from . import study as v
from .study import b, c, ed, z

STAGE = "native"
SCORES = "native.npz"
LEDGER = "native.gz"


def restored(eye, base):
    volumes = []
    for key in ed.ALL:
        name = key + ".eqbook"
        book = library.Volume.open(eye, ed.book(key), cache=b.file(base, name))
        assert book.directory["restored"] and book.stamp == base["reader"]
        assert book.pin == base["volumes"][key]["ranker"]
        assert book.directory["source_sha256"] == base["volumes"][key]["source"]
        volumes.append((key, book))
    return shelf.Shelf(volumes)


def run(lib, eye, base, starts, cues, editions):
    previous = {(r["kind"], r["index"]): r for r in b.rows(base, whole.LISTS)}
    assert len(previous) == len(cues) == 456
    global_scores = np.empty((len(cues), 5657), np.float64)
    local = np.zeros_like(global_scores)
    ledger = []
    for i, (q, book) in enumerate(zip(cues, editions, strict=True)):
        orig = previous["question", i] if i < 72 else previous["entry", i - 72]
        own = lib.search(eye, q, book=book)
        assert (
            book == orig["edition"] and (own.order + 1).tolist() == orig["rank"]["full"]
        )
        assert own.entry()["rgb"] == orig["selected"]
        low, high = starts[book]
        local[i, low:high] = own.scores
        result = lib.search(eye, q)
        assert own.question == result.question == orig["question"]
        global_scores[i] = result.scores
        pick = result.entry()
        ledger.append(
            dict(
                i=i,
                query=own.question,
                first=pick,
                seconds=result.seconds,
                local_s=own.seconds,
                work=result.work,
            )
        )
        if (i + 1) % 48 == 0:
            print(i + 1, "queries", flush=True)
    # Independence from a transcribed page name and original digital text.
    seen = set()
    for record in ledger[:72]:
        item = record["first"]
        addr = item["book"], item["page"]
        if addr not in seen:
            book = lib.volumes[lib.names.index(addr[0])]
            assert pages.identity(library.reopen(book.data, addr[1] - 1)) == item["rgb"]
            seen.add(addr)
    return ledger, global_scores, local, len(seen)


def main(pin):
    t, linked = v.begin(
        STAGE,
        v.R / "native.py",
        b.path("books"),
        b.R / "whole.py",
        b.S / "library.py",
        b.S / "volume_store.py",
        b.path("questions"),
        b.path("editions"),
        b.path("fit"),
        z.path("package"),
        *package.contract(),
        gpu=True,
    )
    base, starts, cues, editions = v.books(pin)
    fitted = b.read("fit", base["fit"])
    record = z.read("package", fitted["package"])
    torch.set_float32_matmul_precision("highest")
    before = s.energy()
    start = perf_counter()
    eye = runtime.Reader.load(pin=record["files"][runtime.NAME], device="cuda")
    torch.cuda.synchronize()
    ready = perf_counter()
    lib = restored(eye, base)
    warmed = perf_counter()
    assert lib.directory.ends.tolist() == [starts[k][1] for k in ed.ALL]
    ledger, full, local, seen = run(lib, eye, base, starts, cues, editions)
    measured = s.measure(before)
    files = {
        SCORES: v.pack(SCORES, full=full, local=local),
        LEDGER: c.rows(v.W / LEDGER, ledger),
    }
    v.publish(
        STAGE,
        t,
        linked,
        books=pin,
        files=files,
        reader=eye.about,
        load_s=ready - start,
        restore_s=warmed - ready,
        groups=starts,
        directory_bytes=lib.directory.nbytes,
        verified_queries=len(ledger),
        different_reopened=seen,
        questions=v.timing(ledger[:72]),
        entries=v.timing(ledger[72:]),
        known_book=v.timing(ledger, "local_s"),
        measured=measured,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
