"""Apply fixed decisions, retaining every absent or unreachable target in the denominator."""

from base64 import b64decode
from collections import Counter
import sys

import numpy as np
from . import study as s, calibrate
from .study import c, n


DRAWS = 10000
RATES = (5, 10, 25, 50, 100)
BOTH = ("address", "pooled")
METHODS = (*BOTH, "control", "other", "transfer")


def original(pin):
    audit = n.read("recount", pin)
    assert audit["verified"]
    rec = n.read("result", audit["result"])
    assert audit["decision"] == rec["decision"]
    return rec, n.records(rec, "metrics.gz")


def rows(cal, db, replies, old):
    for x, item, key, prior in zip(
        db.rows, replies, n.records(db.meta, "answers.gz"), old, strict=True
    ):
        assert key["id"] == item["id"] == x["id"]
        page = {k: x[k] for k in ("i", "panel", "collection", "clean")}
        assert all(page[k] == prior[k] for k in page)
        first = b64decode(key["canonical"], validate=True)
        alternatives = {b64decode(v, validate=True) for v in key["alternatives"]}
        assert first in alternatives and c.digest(first) == prior["target"]
        arms = item["arms"]
        outputs = calibrate.rank(x["windows"], arms["predict"])
        for alt in ("control", "other"):
            outputs[alt] = arms[alt]["prob"], s.stream(x["windows"], arms[alt])
        metrics = {}
        for name, (mass, value) in outputs.items():
            raw = db.ink(value)
            correct = int(raw == first)
            metrics[name] = dict(
                exact=correct,
                any=int(raw in alternatives),
                mass=mass,
                display=c.digest(raw),
            )
            if name in BOTH:
                rule = cal["thresholds"][name]
                take = int(rule is not None and mass >= rule["mass"])
                metrics[name].update(accept=take, utility=take * (2 * correct - 1))
            if name == "address":
                assert all(
                    metrics[name][k] == prior["values"]["say_predict"][k]
                    for k in ("exact", "any")
                )
                assert bool(arms["predict"]["changed"]) == (
                    value != outputs["pooled"][1]
                )
        metrics["transfer"] = {
            k: prior["values"]["transfer"][k] for k in ("exact", "any")
        }
        yield dict(
            page,
            covered=prior["coverage"]["in_window"],
            any_covered=prior["coverage"]["any_window"],
            values=metrics,
            changed=arms["predict"]["changed"],
            repeats=arms["predict"]["occurrences"],
            ties=arms["predict"]["ties"],
        )


def totals(items):
    return dict(
        n=len(items),
        exact=sum(z["exact"] for z in items),
        any=sum(z["any"] for z in items),
    )


def curve(group):
    ranked = sorted(group, key=lambda d: -d["mass"])
    return {str(k): totals(ranked[: (len(ranked) * k + 99) // 100]) for k in RATES}


def aggregate(items):
    metrics = {k: [r["values"][k] for r in items] for k in METHODS}
    return dict(
        n=len(items),
        in_window=sum(r["covered"] for r in items),
        any_window=sum(r["any_covered"] for r in items),
        changed=sum(r["changed"] for r in items),
        repeated=sum(r["repeats"] > 1 for r in items),
        tied=sum(r["ties"] > 1 for r in items),
        results={k: totals(v) for k, v in metrics.items()},
        accepted={
            k: dict(
                totals([r for r in metrics[k] if r["accept"]]),
                utility=sum(r["utility"] for r in metrics[k]),
            )
            for k in BOTH
        },
        coverage={k: curve(metrics[k]) for k in BOTH},
    )


def contrasts(items):
    n = len(items)
    components = {}
    for alt in ("address", "transfer", "other", "control"):
        for field in ("exact", "any"):
            components["pooled-" + alt + "/" + field] = [
                r["values"]["pooled"][field] - r["values"][alt][field] for r in items
            ]
    for k in BOTH:
        for alt in ("none", "all"):
            components[k + "-" + alt + "/utility"] = [
                r["values"][k]["utility"]
                - (2 * r["values"][k]["exact"] - 1 if alt == "all" else 0)
                for r in items
            ]
    arr = np.array(list(components.values()), dtype=float).T
    gen = np.random.Generator(np.random.PCG64(s.SEED))
    samples = gen.integers(n, size=(DRAWS, n))
    copies = np.array([np.bincount(s0, minlength=n) for s0 in samples], dtype=float)
    low, high = np.percentile(copies @ arr / n, [2.5, 97.5], axis=0)
    return {
        k: dict(
            difference=sum(v) / n,
            gains=sum(d > 0 for d in v),
            losses=sum(d < 0 for d in v),
            interval=[float(low[j]), float(high[j])],
        )
        for j, (k, v) in enumerate(components.items())
    }


def evaluate(items):
    group = aggregate(items)
    group["by_source"] = {
        key: aggregate([r for r in items if r["collection"] == key])
        for key in sorted(Counter(x["collection"] for x in items))
    }
    group["paired"] = contrasts(items)
    return group


def decision(primary, prior):
    def better(k):
        return primary["paired"][k]["interval"][0] > 0

    good = all(
        better("pooled-" + v + "/exact") for v in ("address", "other", "transfer")
    )
    eligible = {"address": prior["eligible"], "pooled": good}
    select = {
        k: eligible[k]
        and primary["accepted"][k]["n"] >= 32
        and all(better(k + "-" + v + "/utility") for v in ("none", "all"))
        for k in BOTH
    }
    return dict(quotation=eligible, filter=select)


def main(pin, recount):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "calibrate.py",
        s.path("calibration"),
        s.path("seal"),
        n.path("recount"),
        n.path("result"),
    )
    cal = s.read("calibration", pin)
    lock, db, _, replies = s.verified(cal["seal"])
    prior, old = original(recount)
    assert (
        prior["seal"] == lock["navigation"]
        and cal["roster"] == db.meta["files"]["answers.gz"]
    )
    entries = list(rows(cal, db, replies, old))
    panels = {}
    for key in n.PANELS:
        cases = [r for r in entries if r["panel"] == key]
        core = [r for r in cases if r["clean"]]
        panels[key] = dict(evaluate(cases), restricted=evaluate(core) if core else None)
    passed = decision(panels["further"], prior["decision"])
    files = {"scored.gz": c.rows(s.W / "scored.gz", entries)}
    s.publish(
        "result",
        t,
        b,
        files=files,
        navigation_check=recount,
        questions=len(entries),
        calibration=pin,
        panels=panels,
        thresholds=cal["thresholds"],
        decision=passed,
        draws=DRAWS,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
