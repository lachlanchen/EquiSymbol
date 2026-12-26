"""Check a full masked ballot before opening any identities or targets."""

import json
import sys
from . import study as s
from research.visual_dialogue import common as c

CATEGORIES = ("whole", "partial", "unsupported")
BALLOT = s.W / "votes.json"


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate card or field on the ballot")
    return dict(pairs)


def check(reservation, entries):
    if (
        len(entries) != reservation["distinct"]
        or c.digest("".join(sorted(entries))) != reservation["cards"]
    ):
        raise ValueError("Incomplete set of masked cards")
    for h, mark in entries.items():
        if (
            not isinstance(mark, dict)
            or set(mark) != {"grade", "basis"}
            or mark["grade"] not in CATEGORIES
            or not isinstance(mark["basis"], str)
            or not 8 <= len(mark["basis"].strip()) <= 800
        ):
            raise ValueError("Invalid reading for " + h)
    return entries


def load(reservation, digest=None):
    if digest:
        c.check(BALLOT, digest)
    return check(reservation, json.loads(BALLOT.read_bytes(), object_pairs_hook=unique))


def main(pin):
    start = s.begin("review")
    reservation = s.read("mask", pin)
    h = c.sha(BALLOT)
    load(reservation, h)
    s.publish(
        "review",
        start,
        reservation["bindings"] | s.bind(s.path("mask"), s.R / "review.py"),
        mask=pin,
        ballot=h,
        distinct=reservation["distinct"],
        logical=reservation["logical"],
        method="One model reader, shuffled visible evidence. Familiar with the project and methods. No independent human or palaeographic validation.",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
