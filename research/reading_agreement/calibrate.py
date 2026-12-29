"""Choose two thresholds from earlier panels only. Never trim a tied confidence class."""

import math
from base64 import b64decode
from itertools import groupby, islice
import sys
from . import study as s
from .study import n

Z = 1.959963984540054


def wilson(k, n):
    if not 0 <= k <= n or n < 1:
        raise ValueError("Expected counts")
    p = k / n
    return (
        p + Z * Z / (2 * n) - Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n))
    ) / (1 + Z * Z / n)


def threshold(rows):
    correct = count = 0
    best = None
    for mass, group in groupby(sorted(rows, reverse=True), lambda t: t[0]):
        for _, outcome in group:
            count += 1
            correct += outcome
        lo = wilson(correct, count)
        if count >= 32 and lo > 0.5 and mass > 0:
            best = dict(mass=mass, accept=count, exact=correct, lower=lo)
    return best


def rank(words, rec):
    i, x, y = rec["route"]
    return dict(
        address=(rec["route_prob"], words[i][x:y]),
        pooled=(rec["prob"], s.stream(words, rec)),
    )


def main(pin):
    start, b = s.begin("calibration", s.R / "calibrate.py", s.path("seal"))
    lock, db, _, replies = s.verified(pin)
    count = sum(len(db.panels[k]) for k in n.o.PANELS)
    assert count + len(db.panels["further"]) == len(replies)
    assert all(x["panel"] == "further" for x in db.rows[count:])
    pairs = {k: [] for k in ("address", "pooled")}
    truths = islice(n.records(db.meta, "answers.gz"), count)
    for info, guess, ref in zip(db.rows[:count], replies[:count], truths, strict=True):
        assert info["panel"] in n.o.PANELS and info["id"] == ref["id"] == guess["id"]
        y = b64decode(ref["canonical"], validate=True)
        for label, (mass, reply) in rank(
            info["windows"], guess["arms"]["predict"]
        ).items():
            pairs[label].append((mass, int(db.ink(reply) == y)))
    answer = {k: threshold(v) for k, v in pairs.items()}
    s.publish(
        "calibration",
        start,
        b,
        seal=pin,
        thresholds=answer,
        questions=count,
        roster=db.meta["files"]["answers.gz"],
        panels=list(n.o.PANELS),
        z=Z,
        outputs=lock["outputs"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
