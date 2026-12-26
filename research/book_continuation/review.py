"""Freeze the private anonymous ratings before any grade aggregation."""

import sys
from . import study as s, mask
from .study import c

CATEGORIES = {
    "coherent",
    "partial",
    "uncertain",
    "repeats",
    "unrelated",
    "broken",
    "unreadable",
    "refusal",
    "explanation",
    "empty",
}
BALLOT = s.W / "votes.json"


def validate(votes, record):
    assert set(votes) == set(record["cards"]) and votes
    for k, v in votes.items():
        if (
            set(v) != {"grade", "basis"}
            or v["grade"] not in CATEGORIES
            or not isinstance(v["basis"], str)
            or not 8 <= len(v["basis"].strip()) <= 800
        ):
            raise ValueError("Need a short, reasoned vote on " + k)


def main(pin):
    t = s.begin("review")
    _, _, record = mask.verified(pin)
    votes = c.read(BALLOT)
    validate(votes, record)
    b = record["bindings"] | s.bind(s.path("mask"), s.R / "review.py")
    s.publish(
        "review",
        t,
        b,
        mask=pin,
        ballot=c.sha(BALLOT),
        distinct=len(votes),
        reader="One model reader, familiar with the project, rubric, titles and possibly some prior wording. Mixed, shuffled, anonymous prefix and reply sheets only. No access to method labels or hidden stops during voting.",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
