"""Rebuild answers and decisions with new query-address and character passes."""

from collections import Counter
from contextlib import ExitStack
from decimal import Decimal, localcontext
from statistics import fmean
import sys
from zipfile import ZipFile
import numpy as np

from research.reading_evidence import (
    study as u,
    check as prior,
    votes,
    write as baseline,
)
from . import grade, study as s, order, write
from .study import c, p, d

STAGE = "check"


def selected(data, key):
    with localcontext() as ctx:
        ctx.prec = 60
        vals = []
        for j, x in enumerate(data, 1):
            a, b = x["by"][key]["logits"]
            h = (Decimal(a[0]) + Decimal(b[1]) - Decimal(a[1]) - Decimal(b[0])) / 2
            vals.append(1 / ((1 + 15 / ctx.exp(h)) * j))
        visits = 1
        while visits < len(vals) and max(vals[:visits]) * (visits + 1) < 1:
            visits += 1
        where = vals.index(max(vals))
        assert where < visits
        return data[where]["page"], visits


def replay(report):
    r = s.read("seal", report["seal"])
    actual = s.read("write", r["write"])
    plan = s.read("order", actual["order"])
    assert plan["baseline"] == s.BASELINE and r["order"] == actual["order"]
    prior_write = u.read("write", plan["old_write"])
    trials = u.read("votes", prior_write["votes"])
    a, b = (
        p.read("write", prior_write["books"]),
        d.read("write", prior_write["reports"]),
    )
    _, keys, answers, _ = grade.inputs(report["seal"])
    issued = s.rows(actual, write.LEDGER)
    records = s.rows(plan, order.LEDGER)
    grades = s.rows(report, grade.ROWS)
    streams = positions = 0
    visits = Counter()
    with ExitStack() as files:
        add = files.enter_context(ZipFile(s.file(actual, write.INK)))
        earlier = files.enter_context(ZipFile(u.file(prior_write, baseline.INK)))
        books = files.enter_context(ZipFile(p.file(a, baseline.books.INK)))
        for i, ((q, target, text), raw, glob, x, frozen) in enumerate(
            zip(keys, issued, records, answers, grades, strict=True)
        ):
            pack = c.read(u.file(trials, votes.name(i)))
            seen = pack["rows"]
            res = prior.select(seen)
            assert res == pack["choice"]
            pics = {t["page"]: t["rgb"] for t in seen}
            assert list(pics) == q["top"]
            chosen = dict(first=res["first"], read=res["read"])
            for k, v in (("bounded", "normal"), ("displaced", "rotated")):
                chosen[k], cnt = selected(seen, v)
                assert cnt == glob[v]["visits"]
                visits[q["kind"], v] += cnt
            assert chosen == glob["choice"]
            assert raw["i"] == glob["i"] == x["i"] == frozen["i"] == i
            assert set(raw["rows"]) == {pics[j] for j in chosen.values()}
            texts = {}
            with ExitStack() as single:
                first = (
                    books
                    if i < 72
                    else single.enter_context(
                        ZipFile(d.file(b, baseline.reports.name(q["group"])))
                    )
                )
                for rgb, it in raw["rows"].items():
                    bank = {"original": first, "compare": earlier, "extra": add}[
                        it["source"]
                    ]
                    answer = it["data"]
                    txt = prior.spell(bank, answer)
                    assert answer["item"]["record"]["question"] == q["ink"]
                    assert answer["item"]["record"]["view"] == rgb
                    streams += 1
                    positions += len(answer["item"]["record"]["answer"]["feedback"])
                    texts[rgb] = txt
            hits = prior.compare(texts, text, i < 72)
            for k, j in chosen.items():
                output = x["results"][k]
                assert j == output["page"] and pics[j] == output["rgb"]
                assert (
                    output["reply"]
                    == raw["rows"][pics[j]]["data"]["item"]["record"]["answer"]
                )
                yes = target == j
                ok = hits[pics[j]]
                assert frozen["arms"][k] == dict(page=yes, answer=ok, joint=yes and ok)
            assert (target in pics) == frozen["covered"]
    for (kind, v), count in visits.items():
        assert plan["summary"][kind][v]["visits"] == count
    assert streams == r["unique"] and positions == r["steps"]
    return (
        grades,
        plan,
        dict(streams=streams, positions=positions, decisions=2 * len(keys)),
    )


def intervals(pool, out, book):
    rng = np.random.Generator(np.random.PCG64(30270104))
    n = 9 if book else 64
    groups = [[r for r in pool if r["group"] == g] for g in range(n)]
    assert all(groups) and len(pool) == out["n"] == sum(map(len, groups))
    sample = (
        rng.integers(8, size=(9, 10000, 8)).transpose(1, 0, 2)
        if book
        else rng.integers(n, size=(10000, n))
    )
    worst = 0.0
    for k in ("bounded", "read", "displaced", "first"):
        for event in ("page", "answer", "joint"):
            for key, filtered in (
                ("raw", pool),
                ("if_present", [r for r in pool if r["covered"]]),
            ):
                assert out[key][k][event] == sum(q["arms"][k][event] for q in filtered)
            mean = fmean(fmean(z["arms"][k][event] for z in g) for g in groups)
            assert abs(out["equal"][k][event] - mean) < 1e-13
            if k == "bounded":
                continue
            cells = [
                [int(t["arms"]["bounded"][event]) - int(t["arms"][k][event]) for t in g]
                for g in groups
            ]
            seen = Counter(y for g in cells for y in g)
            ref = out["versus"][k][event]
            assert seen[1] == ref["gain"] and seen[-1] == ref["loss"]
            if book:
                vals = (
                    np.asarray(cells)[np.arange(n)[None, :, None], sample].sum((1, 2))
                    / 72
                )
            else:
                vals = np.asarray([fmean(cell) for cell in cells])[sample].sum(1) / n
            lo, hi = np.quantile(vals, [0.025, 0.975])
            worst = max(
                worst,
                abs(ref["low"] - lo),
                abs(ref["high"] - hi),
                abs(ref["mean"] - fmean(map(fmean, cells))),
            )

    assert worst < 1e-13
    return float(worst)


def main(pin):
    t, b = s.begin(
        STAGE,
        *write.FILES,
        u.R / "check.py",
        u.R / "seal.py",
        u.R / "grade.py",
        s.R / "seal.py",
        s.R / "check.py",
        s.R / "grade.py",
        s.path("write"),
        s.path("seal"),
        s.path("result"),
    )
    report = s.read("result", pin)
    assert report["seed"] == 30270104
    records, plan, counts = replay(report)
    delta = 0.0
    for label in ("books", "reports"):
        subset = [x for x in records if x["kind"] == label]
        rep = report["summary"][label]
        books = label == "books"
        delta = max(delta, intervals(subset, rep, books))
        timing = plan["summary"][label]["normal"]
        limits = {key: x["joint"]["low"] for key, x in rep["versus"].items()}
        passes = (
            timing["visits"] <= 0.6 * timing["before"]
            and limits["read"] > -0.03
            and min(limits["first"], limits["displaced"]) > 0
        )
        if not books:
            passes = (
                passes
                and rep["equal"]["bounded"]["joint"] > 0.5
                and rep["raw"]["bounded"]["joint"] > 56
            )
        assert rep["eligible"] == passes
    s.publish(STAGE, t, b, result=pin, intervals=18, maximum_error=delta, **counts)


if __name__ == "__main__":
    main(*sys.argv[1:])
