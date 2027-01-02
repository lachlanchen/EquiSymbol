"""Create model inputs only. Coordinate labels and targets never enter a call."""

from collections import Counter
import sys
from . import study as s
from .study import c
from .panel import tsv
from .selection import text

PANEL = "baa94b72a8624fda313601083a7fd99dfd349ae2374b09d66f767c54c9a2bee9"
SCREENS = "93403e32cbdce3ecf42b4f5a858b6a099d3eb64ebbb5fc5ed35ad40596df5570"
ACTIVE = "22691df7381b6d4462b0f0835dbbe72ace97cccb1abc65abdb58be0d82abc469"
MODES = ("table", "quick", "page")


def change(raw):
    """Turn the order of the body around. Keep headers over their corresponding fields."""
    lines = raw.split("\n")
    return text([r.split("\t")[::-1] for r in [lines[0], *reversed(lines[1:])]])


def book(part="reserve"):
    panel = s.read("panel", PANEL)
    capture = s.read("capture", panel["capture"])
    pages = c.read(s.W / (part + ".json"), capture["files"][part + ".json"])
    drawn = {p["sha"]: tsv(p) for p in pages}
    for q in s.lines(part + "-jobs.jsonl.gz", panel):
        page = drawn[q["picture"]]
        assert c.digest(page) == q["table"] and c.digest(q["request"]) == q["question"]
        yield dict(
            id="h-" + q["id"],
            screen=q["picture"],
            text=page,
            request=q["request"],
            lang=q["lang"],
            collection="hall",
        )
    if part != "reserve":
        return
    screens = s.read("screens", SCREENS)
    selection = s.read("selection", screens["selection"])
    for source, rec in zip(
        s.lines("wiki-dev.jsonl.gz", selection), screens["cases"], strict=True
    ):
        assert source["id"] == rec["id"] and source["sha"] == rec["source"] == c.digest(
            text(source["grid"])
        )
        yield dict(
            id="w-" + str(source["example"]),
            screen=rec["sha"],
            text=text(source["grid"]),
            request=source["prompt"],
            lang="en",
            collection="wiki",
        )


def main(pin):
    t, b, state = s.begin(
        "jobs",
        [
            s.R / "jobs.py",
            s.R / "selection.py",
            s.R / "panel.py",
            c.check(s.path("panel"), PANEL),
            c.check(s.path("screens"), SCREENS),
            c.check(c.BASE / "first-pass/active.json", ACTIVE),
            s.path("selection"),
            s.path("capture"),
        ],
        "lock",
        pin,
    )
    tasks = list(book())
    assert len(tasks) == len(set(q["id"] for q in tasks)) == 352
    assert len(set(q["screen"] for q in tasks)) == 94
    counts = Counter(q["collection"] + "_" + q["lang"] for q in tasks)
    files = {"requests.jsonl.gz": c.rows(s.W / "requests.jsonl.gz", tasks)}
    stamps = {}
    for row in tasks:
        if row["screen"] not in stamps:
            name = row["screen"] + ".png"
            c.check(s.W / name, row["screen"])
            stamps[name] = row["screen"]
    files.update(stamps)
    s.finish(
        "jobs",
        t,
        b,
        files,
        panels=len(stamps),
        requests=len(tasks),
        counts=counts,
        lock=pin,
        views={
            "table": ["picture", "typed", "uncorrected", "permuted_halls"],
            "quick": ["picture", "typed"],
            "page": ["picture", "typed"],
        },
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
