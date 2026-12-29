"""Paired comparisons on sealed choices, preserving each source's scoring rule."""

import sys

from collections import defaultdict
from statistics import fmean
import numpy as np

from research.reading_library import book_result
from research.reading_paths import questions
from research.long_documents import score as external
from . import seal, study as u
from .study import c, p, d

STAGE = "result"
ROWS = "scores.gz"
EVENTS = ("page", "answer", "joint")


def inputs(release, check_a, check_b):
    run = u.read("write", release["write"])
    ver_a, ver_b = p.read("check", check_a), d.read("check", check_b)
    a, b = p.read("result", ver_a["result"]), d.read("result", ver_b["result"])
    assert (
        a["write"] == run["books"]
        and d.read("seal", b["seal"])["write"] == run["reports"]
    )
    keys = p.rows(p.read("questions", u.BOOKS), questions.KEY)
    other = d.rows(d.read("reservation", u.PDFS), d.LOCATIONS)
    refs = c.read(d.V2_FILE, d.V2)
    assert len(keys) == 72 and len(other) == 112
    additions = {k["row"]: k for k in other}
    cases = u.rows(release, seal.ROWS)
    pairs = []
    assert len(cases) == 184
    for i, q in enumerate(cases):
        assert i == q["i"]
        if i < 72:
            k = keys[i]
            assert k["edition"] == p.ALL[q["group"]] and i == q["row"] == k["i"]
            pairs.append((q, k["page"], k["answers"]))
        else:
            k = additions[q["row"]]
            assert k["group"] == q["group"]
            pairs.append(
                (q, k["index"] if k["valid"] else None, refs[q["row"]]["answer"])
            )
    return pairs, (
        a["summary"]["within"]["questions"]["reading"]["picture"],
        b["all"]["counts"]["picture"],
    )


def evaluate(item):
    row, target, reference = item

    def one(x):
        v = x["reply"]
        page = target == x["page"]
        if row["kind"] == "books":
            answer = book_result.correct(v, reference)
        else:
            answer = external.grade(v["text"], reference, v["stop"], v["valid"])
        return dict(page=page, answer=answer, joint=answer and page)

    return dict(
        i=row["i"],
        kind=row["kind"],
        group=row["group"],
        available=target is not None,
        covered=target in row["top"],
        arms={k: one(x) for k, x in row["results"].items()},
    )


def totals(rows):
    hits = [x for x in rows if x["covered"]]

    def count(data):
        return {
            k: {ev: sum(x["arms"][k][ev] for x in data) for ev in EVENTS}
            for k in u.ARMS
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
    rand = np.random.default_rng(u.SEED)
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
        for k in u.ARMS
    }
    books = rows[0]["kind"] == "books"
    if books:
        report["by_book"] = dict(zip(p.ALL, groups, strict=True))
    draw = distribution(rows, books=books)
    report["versus"] = {
        k: {e: interval(rows, "read", e, k, draw) for e in EVENTS}
        for k in ("first", "rotated", "flat")
    }
    report["positive"] = {
        e: report["raw"]["read"][e] > report["n"] / 2
        and report["equal"]["read"][e] > 0.5
        and all(report["versus"][k][e]["low"] > 0 for k in ("first", "rotated"))
        for e in ("page", "joint")
    }
    return report


def main(pin, a, b):
    t, bind = u.begin(
        STAGE,
        u.R / "grade.py",
        u.R / "seal.py",
        u.path("write"),
        u.path("seal"),
        p.R / "questions.py",
        p.path("questions"),
        d.R / "score.py",
        d.path("reservation"),
        p.b.R / "book_result.py",
        *(path(k) for path in (p.path, d.path) for k in ("check", "result")),
    )
    release = u.read("seal", pin)
    sources, comparisons = inputs(release, a, b)
    rows = [evaluate(pair) for pair in sources]
    stats = {}
    for field, pool, prior in zip(
        ("books", "reports"), (rows[:72], rows[72:]), comparisons, strict=True
    ):
        out = summarize(pool)
        assert all(out["raw"]["first"][k] == prior[k] for k in ("answer", "joint"))
        stats[field] = out
        print(field, out["raw"], out["positive"], flush=True)
    files = {ROWS: c.rows(u.W / ROWS, rows)}
    assert u.rows(dict(files=files), ROWS) == rows
    u.publish(
        STAGE,
        t,
        bind,
        files=files,
        seal=pin,
        book_check=a,
        report_check=b,
        summary=stats,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
