"""Paired integration risk on the earlier complete evaluation cohort."""

from collections import Counter
from statistics import mean, median
import sys
import numpy as np
import orjson

from research.ink_translation import emit as first, grade as score, read
from . import study as s, emit, verify
from .study import c, trained

ARMS = ("archived", "lexical", *verify.ARMS)
TESTS = (
    [(a, a + "_other") for a in ARMS]
    + [(a, b) for a in ("fresh", "same") for b in ("archived", "lexical", "dense")]
    + [("fresh", "same"), ("dense", "archived")]
)
LEDGER = "measures.jsonl.gz"


def roster(d, ex):
    app = trained.read("browser", ex["native"])
    old = trained.read("score", app["score"])
    prior = trained.read("outputs", d["prior"])
    assert old["outputs"] == ex["outputs"] == d["prior"]
    released = list(trained.rows(prior, first.OUTPUT))
    ix = {}
    for row in trained.rows(prior, "routes.jsonl.gz"):
        if row["view"] != "picture":
            continue
        key = row["panel"], row["order"]
        assert key not in ix
        ix[key] = row
    answers = {}
    for x in s.rows(d, emit.RECORDS):
        key = x["panel"], x["order"]
        handle = ix[key]
        assert x["initial"] == handle["identity"] and key not in answers
        p = handle["writer"]
        a = released[p] if p is not None else None

        def method(name):
            if name == "archived" or name == "lexical":
                return (
                    None
                    if a is None
                    else a["answers"][ex["arm"] if name == "archived" else "original"]
                )
            return x[name] if x[name]["status"] == "ready" else None

        answers[key] = (x, {name: method(name) for name in ARMS})
    inputs, groups = emit.material(ex)
    cases = {
        (panel, y["order"]): y
        for panel, owner, _, field in groups
        for y in trained.rows(owner, field)
    }
    assert ix.keys() == answers.keys() == cases.keys()
    return answers, cases, old


def trajectory(one, two):
    def physical(z):
        if not z:
            return []
        return z["actions"] + ([1] if z["stop"] == "eos" else [])

    x, y = physical(one), physical(two)
    start = next(
        (j for j, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y))
    )
    return dict(
        equal=x == y,
        prefix=start,
        first=(x[:1] == y[:1]),
        last=(x[-2:-1] if x[-1:] == [1] else x[-1:])
        == (y[-2:-1] if y[-1:] == [1] else y[-1:]),
        length=max(len(x), len(y)),
        stopped_both=x[-1:] == y[-1:] == [1],
    )


def evaluate(answers, cases):
    labels = [
        orjson.loads(line)
        for line in c.check(trained.WIN, trained.LABELS).read_bytes().splitlines()
    ]
    byid = {(p, m["key"]): k for (p, k), m in cases.items()}
    assert len(byid) == len(cases)
    for (panel, k), (x, val) in answers.items():
        row = cases[panel, k]
        ed = labels[row["ordinal"]]
        assert (
            c.digest(ed["document_id"]) == x["group"] == row["group"]
            and ed["segment_id"] == row["key"]
        )
        ref, src = ed["target"], ed["source"]
        assert c.digest(ref) == row["target"] and c.digest(src) == row["source"]
        donor = byid[panel, row["donor"]]
        other, switch = answers[panel, donor]
        assert other["group"] != row["group"] and x["photo"] == row["photo"]
        digits = bool(score.runs(src)) and score.runs(src) == score.runs(ref)
        methods = {}
        for method in ARMS:
            methods[method] = score.describe(ref, src, method, val[method])
            methods[method + "_other"] = score.describe(
                ref, src, method, switch[method]
            )
        stable = {
            a + "_" + b: trajectory(val[a], val[b])
            for a, b in TESTS
            if b in ARMS and b != "lexical"
        }
        yield dict(
            panel=panel,
            order=k,
            group=x["group"],
            domain=x["domain"],
            digits=digits,
            donor=donor,
            methods=methods,
            stable=stable,
            complete_s=x["elapsed_s"],
        )


def summary(rows, answers):
    unique = sorted({x["group"] for x in rows})
    idx = np.array([unique.index(z["group"]) for z in rows])
    collect = np.random.Generator(np.random.PCG64(s.CLOCK)).integers(
        len(unique), size=(10000, len(unique))
    )
    sample = (idx, collect, np.bincount(idx)[collect].sum(1))
    comparisons = {}
    rates = {}
    for key in score.METRICS:

        def by(a):
            return np.array([x["methods"][a][key] for x in rows])

        comparisons[key] = {
            a + "_vs_" + b: score.estimate(by(a) - by(b), sample) for a, b in TESTS
        }
    for a in ARMS:
        vals = [x["methods"][a] for x in rows]
        rates[a] = dict(
            order=mean(v["order"] for v in vals),
            pooled=mean(v["pooled"] for v in vals),
            stops=dict(Counter(x["stop"] for x in vals)),
            numbers=sum(z["digits"] and v["digit_runs"] for z, v in zip(rows, vals)),
            **{
                k: sum(v[k] for v in vals)
                for k in ("complete", "emitted", "visible", "empty", "exact")
            },
        )
    stability = {}
    for k in rows[0]["stable"]:
        all_ = [v["stable"][k] for v in rows]
        stability[k] = {name: sum(v[name] for v in all_) for name in all_[0]}
        stability[k]["up"] = sum(
            1
            for x in rows
            if x["methods"][k.split("_")[0]]["order"]
            > x["methods"][k.split("_")[1]]["order"]
        )
        stability[k]["down"] = sum(
            1
            for x in rows
            if x["methods"][k.split("_")[0]]["order"]
            < x["methods"][k.split("_")[1]]["order"]
        )
    both = []
    for r in rows:
        d = answers[r["panel"], r["order"]][0]
        if d["dense"]["status"] == d["fresh"]["status"] == "ready":
            assert d["dense"]["source"] == d["fresh"]["source"]
            both.append(d)

    def timing(field):
        sample = [float(field(x)) for x in both]
        return dict(
            n=len(sample),
            sum=round(sum(sample), 7),
            p50=median(sample),
            p95=float(np.quantile(sample, 0.95)),
        )

    clocks = {}
    for path in ("fresh", "dense"):
        measures = {
            key: timing(lambda x: x[path][key]) for key in ("elapsed", "write_ms")
        }
        clocks[path] = dict(
            measures,
            steps=sum(
                len(x[path]["actions"]) + (x[path]["stop"] == "eos") for x in both
            ),
        )
    clocks.update(
        {
            key: timing(lambda x: x["fresh"][key])
            for key in ("camera", "encoder", "decoder", "source_ms")
        }
    )
    clocks["entire"] = timing(lambda x: x["elapsed_s"] * 1000)
    return dict(
        segments=len(rows),
        documents=len(unique),
        score=rates,
        stable=stability,
        digits=sum(v["digits"] for v in rows),
        comparisons=comparisons,
        times_ms=clocks,
        group_counts=dict(Counter(x["domain"] for x in rows)),
    )


def gate(tab, metric, ex, ok):
    a, b = tab["typeset"], tab["screen"]

    def above(t, q, f):
        return t["comparisons"][metric]["fresh_vs_" + q]["ci"][0] > f

    checks = dict(
        original_qualified=ex["qualified"],
        packets=ok,
        size=ex["writer"]["size"] < 80 << 20,
        print_quality=a["score"]["fresh"][metric] >= 0.25,
        stop=a["score"]["fresh"]["complete"] >= 0.95 * a["segments"],
        alignment=above(a, "fresh_other", 0.12),
        time=a["times_ms"]["entire"]["p50"] < 4000,
        print_history=above(a, "archived", -0.015),
        screen_history=above(b, "archived", -0.025),
        print_dense=above(a, "dense", -0.015),
        screen_dense=above(b, "dense", -0.025),
    )
    return dict(
        checks=checks,
        pending_application=all(checks.values()),
        coverage=b["documents"] >= 24,
        interaction=above(b, "fresh_other", 0),
    )


def main(pin):
    t, b = s.begin(
        "score",
        c.check(s.path("verification"), pin),
        s.R / "grade.py",
        s.R / "verify.py",
        s.R / "emit.py",
        *(trained.R / (k + ".py") for k in ("grade", "read", "emit")),
    )
    truth = s.read("verification", pin)
    d = s.read("outputs", truth["outputs"])
    ex = s.read("export", truth["export"])
    answers, cases, control = roster(d, ex)
    rows = list(evaluate(answers, cases))
    assert len(rows) == truth["segments"]
    stats = {
        p: summary([q for q in rows if q["panel"] == p], answers) for p in read.PANELS
    }
    for p, tbl in stats.items():
        for u, v in (("lexical", "original"), ("archived", ex["arm"])):
            assert all(
                value == control["panels"][p]["score"][v]["picture"][name]
                for name, value in tbl["score"][u].items()
            )
    gates = {field: gate(stats, field, ex, truth["checked"]) for field in score.METRICS}
    print(gates["order"], flush=True)
    s.finish(
        "score",
        t,
        b,
        verification=pin,
        outputs=truth["outputs"],
        export=truth["export"],
        files={LEDGER: c.rows(s.W / LEDGER, rows)},
        panels=stats,
        draws=10000,
        seed=s.CLOCK,
        gates=gates,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
