"""A paired measurement against each single-purpose reader, from frozen outputs."""

from collections import Counter, defaultdict
import sys
import numpy as np
from research.paragraph_arithmetic import grade as drop
from research.bilingual_desk import grade as paired, study as bp
from . import study as s, emit, seal, course
from .study import calc, c

LEDGER = "outcomes.gz"
NAMES = ("old", *s.ARMS)
PANELS = ("drop", "en", "zh")
VIEWS = ("pictured", "moved")


def dependencies():
    return [
        *emit.dependencies(),
        s.R / "seal.py",
        s.R / "grade.py",
        s.path("read"),
        s.path("freeze"),
        calc.path("verification"),
        calc.path("result"),
        calc.R / "grade.py",
        calc.R / "occurrence.py",
        bp.path("result"),
        bp.path("check"),
        bp.R / "grade.py",
        bp.path("freeze"),
        calc.W / "evaluator.orig",
    ]


def provenance(x, y):
    return c.identity(x), c.identity(y)


def seen(d, mode):
    material = s.read("course", mode)
    p, q, both = set(), set(), set()
    for _, x, y in s.rows(material, course.DIGESTS):
        p.add(x)
        q.add(y)
        both.add((x, y))
    pairs = list(calc.rows(d, "dev/inputs.gz"))
    _, parallel = bp.sources()
    for group, rows in (("drop", pairs), ("book", parallel)):
        for r in rows:
            a, b = provenance(r["passage"], r["question"])
            yield (
                (group, r["id"]),
                dict(page=a in p, question=b in q, both=(a, b) in both),
            )


def open_study(pin, previous):
    record = s.read("freeze", pin)
    assert record["verified"] and record["measurements"] == 22620
    d = seal.read(record["read"])
    assert record["files"] == d["files"]
    a, h = emit.panels()
    prior = calc.read("verification", s.PRIOR)
    earlier = calc.read("result", prior["result"])
    other = bp.read("check", previous)
    dual = bp.read("result", other["result"])
    assert prior["verified"] and other["verified"] and dual["verified"]
    assert bp.read("freeze", dual["freeze"])["panel"] == emit.PANEL
    cal = s.read("calibration", d["calibration"])
    return a, d, earlier, dual, cal


def outcome(row, k, gold, measure):
    if row.get("error"):
        return dict(status="failed", em=0, f1=0.0)
    item = row["parts"][k]
    output = item["response"]
    if output is None:
        match = int(row["view"] != "moved" and row["corpus"] != "drop" and not gold)
        return dict(status="decline", em=match, f1=float(match))
    if row["corpus"] == "drop":
        z = drop.evaluate(dict(answers={"answer": output}), gold, measure)["answer"]
        em, f = z["em"], z["f1"]
    else:
        em = int(paired.clean(output["output"]["text"]) in gold)
        f = float(em)
    return dict(
        status=output["operation"], em=em, f1=f, packet=output["output"]["packet"]
    )


def results(pin, previous):
    a, d, baseline, dual, cal = open_study(pin, previous)
    measure, decoder = drop.score_api()
    tests, _ = drop.reference_rows(a, decoder)
    controls = list(calc.rows(baseline, "assessments.gz"))
    assert len(tests) == len(controls) == 9536
    other = paired.keys()
    earlier = {(r["id"], r["mode"]): r for r in bp.rows(dual, bp.VOTES)}
    assert len(other) == 504 and len(earlier) == 1512
    overlap = dict(seen(a, cal["course"]))
    assert len(overlap) == 10040
    for row in s.rows(d, emit.DATA):
        i, k, v = row["i"], row["corpus"], row["view"]
        if k == "drop":
            r = tests[i]
            y = controls[i]
            assert (
                row["id"] == r["id"] == y["id"] and row["group"] == r["key"] == y["key"]
            )
            name = {
                "typed": "places",
                "pictured": "places_pictured",
                "moved": "places_displaced",
            }[v]
            old = {z: y[name][z] for z in ("em", "f1", "status")}
            gold = r["valid"]
            info = dict(
                positive=True,
                kind=r["type"],
                novel=r["absent"],
                exposed=overlap["drop", row["id"]],
            )
        else:
            y = earlier[row["id"], v]
            assert k == y["language"] and row["group"] == y["group"] and y["i"] == i
            gold = other[i][0]
            assert bool(gold) == y["positive"]
            correct = int(y["success"] and (v != "moved" or y["positive"]))
            old = dict(em=correct, f1=float(correct), status=y["action"])
            info = dict(
                positive=bool(gold),
                kind="quote" if gold else "empty",
                novel=False,
                exposed=overlap["book", row["id"]],
            )
        yield dict(
            corpus=k,
            group=row["group"],
            id=row["id"],
            view=v,
            i=i,
            **info,
            old=old,
            **{t: outcome(row, t, gold, measure) for t in s.ARMS},
        )


def stats(rows):
    n = len(rows)
    good = sum(z["positive"] for z in rows)
    score = {}
    for k in NAMES:
        credit = [r[k]["em"] for r in rows]
        groups = defaultdict(list)
        for row, y in zip(rows, credit, strict=True):
            groups[row["group"]].append(y)
        score[k] = dict(
            hits=sum(credit),
            em=sum(credit) / n,
            positive=sum(int(v["positive"]) * v[k]["em"] for v in rows),
            negative=sum(int(not v["positive"]) * v[k]["em"] for v in rows),
            all_correct=sum(all(g) for g in groups.values()),
            f1=sum(r[k]["f1"] for r in rows) / n,
            actions=dict(Counter(r[k]["status"] for r in rows)),
        )
    return dict(
        n=n,
        positives=good,
        groups=len(groups),
        score=score,
        overlap={
            z: sum(int(r["exposed"][z]) for r in rows)
            for z in ("page", "question", "both")
        },
    )


def interval(point, sample):
    lo, hi = np.percentile(sample, [2.5, 97.5])
    return dict(delta=float(point), low=float(lo), high=float(hi))


def differences(a, b):
    return interval(a[0] - b[0], a[1:] - b[1:])


def resample(rows, rng, other=None, trials=10000):
    buckets = {}
    for item in rows:
        note = [1, *[item[k]["em"] for k in NAMES]]
        if other is not None:
            moved = other[item["id"]]
            assert item["group"] == moved["group"]
            pos = int(item["positive"])
            note += [pos, *[pos * (item[k]["em"] - moved[k]["em"]) for k in NAMES]]
        buckets.setdefault(item["group"], np.zeros(len(note), "f8"))[:] += note
    table = np.stack(list(buckets.values()))
    m = len(table)
    sums = [table.sum(0, keepdims=True)]
    for off in range(0, trials, 200):
        keys = rng.integers(m, size=(min(200, trials - off), m))
        sums.append(table[keys].sum(1))
    raw = np.concatenate(sums)
    score = {k: raw[:, 1 + i] / raw[:, 0] for i, k in enumerate(NAMES)}
    comparison = {k: differences(score[k], score["old"]) for k in s.ARMS}
    comparison["effect"] = differences(score["address"], score["page"])
    if other is not None:
        assert raw[:, 4].min() > 0
        for i, k in enumerate(NAMES):
            ratio = raw[:, 5 + i] / raw[:, 4]
            comparison[k + "_displacement"] = interval(ratio[0], ratio[1:])
    return score, comparison


def siblings(typed):
    grouped = {}
    for row in typed:
        g = grouped.setdefault(row["group"], {})
        if row["novel"]:
            g.setdefault("number", row)
        if row["kind"] == "one_span":
            g.setdefault("span", row)
    return [(g["span"], g["number"]) for g in grouped.values() if len(g) == 2]


def assess(ledger, trials=10000):
    data = {}
    for row in ledger:
        data.setdefault((row["corpus"], row["view"]), []).append(row)
    rng = np.random.default_rng(s.SEED)
    table = {}
    draws = []
    for name in PANELS:
        P, M = (data[name, v] for v in VIEWS)
        assert len(P) == len(M)
        sample, bounds = resample(P, rng, {t["id"]: t for t in M}, trials)
        table[name] = dict(pictured=stats(P), moved=stats(M), intervals=bounds)
        draws.append(sample["address"] - sample["page"])
    shift = np.mean(draws, axis=0)
    effect = interval(shift[0], shift[1:])
    selected = "address" if effect["low"] > 0 else "page"
    typed = data["drop", "typed"]
    _, bounds = resample(typed, rng, None, trials)
    table["typed"] = dict(scores=stats(typed), intervals=bounds)
    twin = siblings(typed)
    table["mixed"] = dict(
        n=len(twin),
        both={k: sum(x[k]["em"] * y[k]["em"] for x, y in twin) for k in NAMES},
    )
    gate = {"typed": table["typed"]["scores"]["score"][selected]["em"] >= 0.65}
    for name in PANELS:
        row = table[name]
        bounds = row["intervals"]
        gate[name + "_retained"] = bounds[selected]["delta"] >= -0.03
        gate[name + "_sensitivity"] = bounds[selected + "_displacement"]["low"] > 0
        if name != "drop":
            gate[name + "_refusal"] = (
                2 * row["pictured"]["score"][selected]["negative"]
                >= row["pictured"]["positives"]
            )
    decision = dict(
        contrast=effect, selected=selected, checks=gate, optional=all(gate.values())
    )
    return table, decision


def main(pin, previous):
    t, b = s.begin("result", *dependencies())
    data = list(results(pin, previous))
    assert len(data) == 11310
    file = c.rows(s.W / LEDGER, data)
    assert list(c.consume(s.W / LEDGER, file)) == data
    table, decision = assess(data)
    s.finish(
        "result",
        t,
        b,
        verified=True,
        freeze=pin,
        prior=previous,
        files={LEDGER: file},
        scores=table,
        decision=decision,
        seed=s.SEED,
        trials=10000,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
