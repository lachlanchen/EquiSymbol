"""Fix both source lists before opening the general model."""

import sys
from . import study as s
from .study import c


def main(reg, words):
    now = s.start("source")
    assert (reg, words) == (s.REG, s.FRAMES)
    b, run, info, cases, archive = s.preceding()
    rows = []
    with s.edition("commons") as book:
        for r, _, _ in s.public(book):
            rows.append(r)
    assert (
        len(rows)
        == len({r["png"] for r in rows})
        == len({r["rgb"] for r in rows})
        == s.SAMPLES["commons"]
    )
    assert not {r["png"] for r in cases} & {r["png"] for r in rows}
    s.finish(
        "source",
        now,
        b,
        requests=rows,
        counts=s.SAMPLES,
        previous=c.sha(archive),
        titles=len(book.entries),
        credits=sum(book.counts.values()),
        selection="history/v1/",
        reader=s.READ,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
