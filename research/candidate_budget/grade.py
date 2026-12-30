"""Paired evaluation without replacing the cost of an inaccessible page."""

import sys
from collections import defaultdict
from statistics import fmean
import numpy as np

from research.reading_evidence import study as u, grade as prior, seal as previous
from . import order, study as s, seal
from .study import c, p

STAGE = "result"
ROWS = "scores.gz"
EVENTS = prior.EVENTS


def totals(rows):
    hits = [x for x in rows if x["covered"]]

    def count(data):
        return {
            k: {ev: sum(x["arms"][k][ev] for x in data) for ev in EVENTS}
            for k in s.ARMS
        }

    return dict(
        n=len(rows),
        possible=sum(x["available"] for x in rows),
        coverage=len(hits),
        raw=count(rows),
        if_present=count(hits),
    )


def distribution(rows, *, books):
    pools = defaultdict(list)
    for i, r in enumerate(rows):
        pools[r["group"]].append(i)
    assert sorted(pools) == list(range(len(pools)))
    rand = np.random.default_rng(s.SEED)
    if books:
        assert {len(v) for v in pools.values()} == {8}
        # Each book keeps all eight draws in each replica.
        return np.concatenate(
            [
                np.array(pools[j])[rand.integers(8, size=(10000, 8))]
                for j in sorted(pools)
            ],
            axis=1,
        )
    return rand.integers(len(pools), size=(10000, len(pools)))


def interval(rows, arm, event, source, draw):
    sides = [(x["arms"][arm][event], x["arms"][source][event]) for x in rows]
    diff = [a - b for a, b in sides]
    if rows[0]["kind"] == "reports":
        diff = [
            fmean(
                delta
                for delta, row in zip(diff, rows, strict=True)
                if row["group"] == g
            )
            for g in sorted({q["group"] for q in rows})
        ]
    low, high = np.percentile(np.array(diff)[draw].mean(axis=1), [2.5, 97.5])
    return dict(
        gain=sum(a and not b for a, b in sides),
        loss=sum(b and not a for a, b in sides),
        mean=fmean(diff),
        low=float(low),
        high=float(high),
    )


def summarize(rows):
    report = totals(rows)
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["group"]].append(row)
    groups = [totals(buckets[g]) for g in sorted(buckets)]
    report["documents"] = len(groups)
    report["equal"] = {
        k: {e: fmean(g["raw"][k][e] / g["n"] for g in groups) for e in EVENTS}
        for k in s.ARMS
    }
    books = rows[0]["kind"] == "books"
    if books:
        report["by_book"] = dict(zip(p.ALL, groups, strict=True))
    draw = distribution(rows, books=books)
    report["versus"] = {
        k: {e: interval(rows, "bounded", e, k, draw) for e in EVENTS}
        for k in ("read", "first", "displaced")
    }
    return report


def decision(report, votes):
    change = report["versus"]
    goals = dict(
        normal_saving=votes["normal"]["saving"] >= 0.4,
        preserves=change["read"]["joint"]["low"] > -0.03,
        ahead=change["first"]["joint"]["low"] > 0,
        question=change["displaced"]["joint"]["low"] > 0,
    )
    if report["documents"] != 9:
        goals["majority"] = (
            report["raw"]["bounded"]["joint"] > report["n"] / 2
            and report["equal"]["bounded"]["joint"] > 0.5
        )
    return dict(criteria=goals, eligible=all(goals.values()))


def inputs(pin):
    release = s.read("seal", pin)
    addresses = s.read("order", release["order"])
    _, original, _, report = order.audit()
    assert addresses["disagreements"] == 0 and addresses["old_seal"] == report["seal"]
    assert addresses["old_write"] == original["write"]
    control = u.read("seal", report["seal"])
    keys, _ = prior.inputs(control, report["book_check"], report["report_check"])
    assert [a[0] for a in keys] == u.rows(control, previous.ROWS)
    answers = s.rows(release, seal.ROWS)
    for i, (row, (q, _, _)) in enumerate(zip(answers, keys, strict=True)):
        assert i == q["i"] == row["i"] and q["ink"] == row["ink"]
        assert q["top"] == row["top"] and q["group"] == row["group"]
        for k in ("read", "first"):
            assert all(
                row["results"][k][v] == q["results"][k][v]
                for v in ("rgb", "reply", "page")
            )
    return addresses, keys, answers, report


def main(pin):
    t, b = s.begin(
        STAGE,
        *order.FILES,
        u.R / "grade.py",
        u.R / "seal.py",
        s.R / "grade.py",
        s.R / "seal.py",
        s.path("seal"),
        s.path("write"),
        s.path("order"),
    )
    choices, keys, answers, prior_result = inputs(pin)
    rows = [
        prior.evaluate((q, gold, ref))
        for q, (_, gold, ref) in zip(answers, keys, strict=True)
    ]
    report = {"books": summarize(rows[:72]), "reports": summarize(rows[72:])}
    for label, part in report.items():
        for k in ("read", "first"):
            assert part["raw"][k] == prior_result["summary"][label]["raw"][k]
        part.update(decision(part, choices["summary"][label]))
    s.publish(
        STAGE,
        t,
        b,
        seal=pin,
        files={ROWS: c.rows(s.W / ROWS, rows)},
        summary=report,
        seed=s.SEED,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
