"""Bind the entire selector training schedule, implementation and original sources."""

import sys
from . import study as s
from .study import c
from .lessons import PLAN, SEED


def main(pin):
    fixed = [
        s.E / k
        for k in (
            "__init__.py",
            "layout.py",
            "stream.py",
            "pattern.py",
            "selector.py",
            "forms.py",
            "centres.py",
            "extent.py",
        )
    ]
    loader = [
        s.R / k
        for k in (
            "screen.py",
            "selection.py",
            "lessons.py",
            "measures.py",
            "fit.py",
            "lock.py",
        )
    ]
    t, b, data = s.begin(
        "lock",
        [
            *fixed,
            *loader,
            "tests/test_reading_tables.py",
            "research/train_stream_corpus.py",
            "research/one_field/metrics.py",
            c.check(s.A / "learning.md", PLAN),
        ],
        "lessons",
        pin,
    )
    for k in (
        "edges",
        "panel",
        "forms",
        "shifts",
        "screen",
        "selection",
        "archives",
        "development",
        "screens",
    ):
        s.read(k, c.sha(s.path(k)))
        b.update(c.pins([s.path(k)]))
    assert (
        data["negatives"] == 6049
        and data["rows"] == 42770
        and data["counts"]["wiki"] == 12830
    )
    s.finish(
        "lock",
        t,
        b,
        {},
        lessons=pin,
        seed=SEED,
        rows=data["rows"],
        epochs=12,
        batch=128,
        optimizer="AdamW",
        rate=[0.003, 0.0003],
        clip=2,
        rule="terminal",
        test_optics="edges",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
