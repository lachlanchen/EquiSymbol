"""Unchanged visual page comparator on the typed, single-subject requests."""

import sys
from time import perf_counter
import torch

from equisymbol.document_eye import library, runtime, postings, shelf
from research.ordered_postings import study as x
from research.document_eye import package
from research.document_eye.study import s
from research.reading_library import study as b
from research.reading_library.study import z
from . import study as h
from .study import ed, c

FILE = "generic.gz"


def main(reference, base_pin, review):
    tick, bind = h.begin(
        "generic",
        h.R / "generic.py",
        h.path("review"),
        x.path("books"),
        b.path("books"),
        z.path("package"),
        b.path("fit"),
        h.S / "library.py",
        h.S / "postings.py",
        h.S / "shelf.py",
        h.S / "volume_store.py",
        h.S / "postings.cpp",
        *package.contract(),
        gpu=True,
    )
    trial = c.read(x.path("books"), reference)
    c.verify(trial["bindings"])
    fast = trial["approved"]
    if fast:
        postings.verify_release()
    base = b.read("books", base_pin)
    trained = b.read("fit", base["fit"])
    release = z.read("package", trained["package"])
    locked = h.read("review", review)
    prompts = list(c.consume(h.W / "test.gz", locked["files"]["test.gz"]))
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    before = s.energy()
    start = perf_counter()
    reader = runtime.Reader.load(pin=release["files"][runtime.NAME], device="cuda")
    entries = []
    for k in h.BOOKS:
        volume = library.Volume.open(
            reader, ed.book(k), cache=b.file(base, k + ".eqbook")
        )
        assert (
            volume.directory["restored"] and volume.pin == base["volumes"][k]["ranker"]
        )
        assert (
            volume.stamp == base["reader"]
            and volume.directory["source_sha256"] == base["volumes"][k]["source"]
        )
        entries.append((k, volume))
    library_class = postings.Books if fast else shelf.Shelf
    table = library_class(entries)
    restored = perf_counter()
    rows = []
    for i, q in enumerate(prompts):
        if q["kind"] != "direct" or q["print"] != "standard":
            continue
        name = q["edition"]
        try:
            out = table.search(reader, q["text"], book=name)
        except ValueError as exc:
            rows.append(dict(i=i, edition=name, rejected=str(exc), order=[]))
        else:
            rows.append(
                dict(
                    i=i,
                    edition=name,
                    order=(out.order + 1).tolist(),
                    rgb=out.question,
                    ties=int((out.scores == out.scores.max()).sum()),
                    time=out.seconds,
                )
            )
        if len(rows) % 48 == 0:
            print(len(rows), flush=True)
    measured = s.measure(before)
    assert len(rows) == sum(d["direct"] // 2 for d in locked["books"].values())
    c.rows(h.W / FILE, rows)
    h.publish(
        "generic",
        tick,
        bind,
        base=base_pin,
        comparison=reference,
        review=review,
        fast=fast,
        calls=len(rows),
        rejected=sum("rejected" in row for row in rows),
        restore_seconds=restored - start,
        measured=measured,
        files=h.seal(FILE),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
