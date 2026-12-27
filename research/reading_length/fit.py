"""Estimate the duration law in the same two passes as Follow."""

import sys
from functools import partial
from research.reading_on import fit as shared
from . import setup, study as z
from .study import s


def main(pin):
    t, bound = z.begin(
        "length", z.R / "fit.py", z.path("preflight"), *z.SOURCES, gpu=True
    )
    start = s.energy()
    pre = z.read("preflight", pin)
    assert pre["updates"] == 0
    control, roster, room, lessons = setup.original(pre["parent"])
    net = setup.create(lessons, room)
    assert pre["roster"] == control["roster"] and setup.match(net) == control["initial"]
    shared.fit(
        "length",
        pin,
        t,
        bound,
        start,
        pre,
        roster,
        room,
        lessons,
        net,
        partial(setup.load, room),
        reports=z,
        provenance=dict(parent=pre["parent"]),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
