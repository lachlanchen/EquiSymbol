"""Keep all uncertain grades. Protect the unlabelled vote before computing a direction."""

import json
import sys
from . import study as s
from .study import c

CATEGORIES = ("complete", "partial", "wrong", "unreadable")
BALLOT = s.W / "votes.json"


def unique(entries):
    if len(dict(entries)) != len(entries):
        raise ValueError("Repeated ballot key")
    return dict(entries)


def load(reservation, pin):
    raw = c.check(BALLOT, pin).read_bytes()
    marks = json.loads(raw, object_pairs_hook=unique)
    assert (
        len(marks) == reservation["distinct"]
        and c.digest("".join(sorted(marks))) == reservation["cards"]
    )
    for entry in marks.values():
        if (
            set(entry) != {"basis", "grade"}
            or entry["grade"] not in CATEGORIES
            or not isinstance(entry["basis"], str)
            or not 8 <= len(entry["basis"].strip()) <= 800
        ):
            raise ValueError("Missing an explanation for a vote")
    return marks


def main(pin):
    t = s.start("review")
    q = s.load("mask", pin)
    h = c.sha(BALLOT)
    load(q, h)
    s.publish(
        t,
        "review",
        pin,
        mask=pin,
        ballot=h,
        distinct=q["distinct"],
        logical=q["logical"],
        method="One model reviewer familiar with the study. Shuffled images with question and visible response. No key, method indicator or score. No human assessment.",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
