"""Freeze the 96 private readings and both directions of every test pair."""

from collections import Counter
from itertools import pairwise
import sys

from . import study as h, sources, turns
from .study import c
from equisymbol.visual_dialogue import ink

REVIEW = "reviewed.json"
RECORD = "51c5c143385e341259a50dee7b495ed693f44eb2864c9270ade555dfaada498b"
METHOD = "e5e4491d43eec153e6124864c48d4cfc6146768d07eec38994ee008854a2da5e"
TEST = "test.gz"
EXCLUDED = "excluded.json"


def annotations(pages, reviews):
    proposals = c.read(h.file(pages, sources.PROPOSALS))
    for row, orig, notes in zip(pages["cases"], proposals, reviews, strict=True):
        assert row["ordinal"] == notes["ordinal"]
        assert row["png"] == orig["png"] == notes["png"]
        assert orig["page"] == row["id"]
        assert len(notes["head"]) == 1 and notes["eligible"]
        assert ink.supported(notes["head"]) and ink.supported(notes["head"], True)
        assert 1 <= len(notes["labels"]) == len(notes["boxes"]) <= 8
        assert all(isinstance(s, str) and s for s in notes["labels"])
        assert notes["corrected"] == (
            notes["boxes"] != [r["box"] for r in orig["hits"]]
        )
        w, height = row["size"]
        for x, y, u, v in notes["boxes"]:
            assert 0 <= x < u <= w and 0 <= y < v <= height
        assert all(a[3] <= b[1] for a, b in pairwise(notes["boxes"]))
        yield row | notes


def exercise(book, rows, tasks):
    batch = [r for r in rows if r["book"] == book]
    selected = [r for r in batch if r["eligible"]]
    heads = {r["head"] for r in selected}
    assert len(batch) == h.N and len(heads) == len(selected) >= 32
    calls = [r for r in tasks if r["edition"] == book]
    pair = [r for r in calls if r["kind"] == "pair"]
    groups = {(r["pair"], r["language"], r["print"]) for r in pair}
    assert len(groups) == 4 * (len(heads) // 2)
    for j, l, f in sorted(groups):
        a, b = [r for r in pair if (r["pair"], r["language"], r["print"]) == (j, l, f)]
        assert Counter(a["text"]) == Counter(b["text"]) and a["text"] != b["text"]
        assert a["target"] != b["target"] and a["damage"] == b["damage"]
    for r in calls:
        assert 1 <= len(r["text"]) <= 160
        assert ink.supported(r["text"], r["print"] == "camera")
        assert rows[r["target"]]["head"] in r["text"]
        assert rows[r["target"]]["book"] == book
    return dict(
        openings=len(batch),
        eligible=len(selected),
        headings=len(heads),
        changed_boxes_on=sum(r["corrected"] for r in batch),
        drawings=sum(len(r["boxes"]) for r in selected),
        pairs=len(heads) // 2,
        direct=len(calls) - len(pair),
        role=len(pair),
        total=len(calls),
    )


def main(pages_pin):
    c.check(h.A / "method.md", METHOD)
    tick, bind = h.begin(
        "review",
        h.path("pages"),
        h.A / "method.md",
        h.R / "turns.py",
        h.R / "review.py",
        h.R / "sources.py",
    )
    pages = h.read("pages", pages_pin)
    for k in pages["files"]:
        h.file(pages, k)
    rows = list(annotations(pages, c.read(h.W / REVIEW, RECORD)))
    tasks = list(turns.schedule(rows))
    counts = {b: exercise(b, rows, tasks) for b in h.BOOKS}
    excluded = sorted({r["head"] for r in rows})
    files = {
        REVIEW: RECORD,
        TEST: c.rows(h.W / TEST, tasks),
        EXCLUDED: c.save(h.W / EXCLUDED, excluded),
    }
    h.publish(
        "review",
        tick,
        bind,
        files=files,
        books=counts,
        excluded=len(excluded),
        pages=pages_pin,
        reading="One visual model review with annotation proposals. No second or human review.",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
