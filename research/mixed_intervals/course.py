"""Recover the supervised intervals from the original mixed-page training material."""

from collections import Counter
import sys
from equisymbol.mixed_intervals import sight
from equisymbol.open_quote.pages import Book
from research.mixed_quotes import course as previous, study as prior
from . import study as s
from .study import c

CODE = [
    *previous.CODE,
    prior.R / "study.py",
    s.R / "course.py",
    c.check(prior.path("teach"), s.TRAIN),
]
TARGETS = "positions.gz"


def adjusted(spans, keep):
    """Convert original text offsets to positions after the other replacements."""
    left, right = spans[keep]
    delta = sum(b - a - 1 for a, b in spans[:keep])
    return left - delta, right - delta


def pair(book, original, doc, tiles, example):
    role = previous.placement(original["key"])
    drawing, keep = original["answers"][role], original["answers"][1 - role]
    spans = original["spans"]
    page, positions, locs = previous.interleave(doc["page"], spans, tiles, keep)
    assert example["positions"] == positions and example["key"] == c.digest(doc["key"])
    assert example["targets"][role] == positions.index(locs[drawing]) + 1
    interval = [None, None]
    p = locs[drawing]
    interval[role] = [p, p + 1]
    assert (
        page.reading.cells[p] == tiles[drawing]
        and page.original.cells[p] == tiles[drawing]
    )
    x, y = adjusted(spans, keep)
    interval[1 - role] = [x, y]
    a, b = doc["questions"][1 - role]["sites"][0]
    assert [a, b] == list(spans[keep]) and y - x == b - a
    assert page.select(x, y) == previous.literal(doc["page"][a:b])
    # Reopen compressed reading and verify the training question addresses.
    observations = []
    for q, old in zip(doc["questions"], example["queries"], strict=True):
        job = sight.Query.from_ids(book, old["ids"], old["before"])
        assert job == sight.Query.open(book, page.eqr, previous.literal(q["ask"]).eqr)
        observations.append(job)
    u = observations[0].blind(book)
    assert u == observations[1].blind(book) == sight.Query.open(book, page.eqr)
    if max(b - a for a, b in interval) > sight.MAX_MARKS:
        return None
    return dict(
        n=original["ordinal"],
        key=example["key"],
        lang=example["lang"],
        role=role,
        interval=interval,
        glyphs=len(page),
        runs=len(u.runs),
    )


def main(pin):
    t, b = s.begin("course", *CODE)
    assert pin == s.TRAIN
    tr = prior.read("teach", pin)
    labelled = {d["n"]: d for d in prior.rows(tr, previous.EXAMPLES)}
    book = Book(previous.marks.extend(previous.structure.tapes()))
    rows = []
    count = Counter()
    for i, (old, doc, _, tiles) in enumerate(previous.examples()):
        if old["ordinal"] not in labelled:
            count["prior"] += 1
            continue
        val = pair(book, old, doc, tiles, labelled.pop(old["ordinal"]))
        if val is None:
            count["length"] += 1
        else:
            rows.append(val)
        if i % 500 == 0:
            print(i, len(rows), flush=True)
    assert (
        not labelled and len(rows) >= 1600 and len(rows) + sum(count.values()) == 3472
    )
    files = {TARGETS: c.rows(s.W / TARGETS, rows)}
    s.finish(
        "course",
        t,
        b,
        source=pin,
        files=files,
        pairs=len(rows),
        examples=2 * len(rows),
        excluded=count,
        languages=Counter(r["lang"] for r in rows),
        glyphs=sum(r["glyphs"] for r in rows),
        runs=sum(r["runs"] for r in rows),
        longest=max(r["glyphs"] for r in rows),
        largest=max(r["runs"] for r in rows),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
