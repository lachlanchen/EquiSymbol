"""Conditional comparison. Intervals hold fitted readers and the prior fixed."""

from collections import defaultdict
import sys
import numpy as np
from research.question_policy import grade as old
from . import route, study as s
from .study import c

OUTPUT = "scores.jsonl.gz"
CONTROLS = ("zero", "other", "reference", "pooled", "full", "joint", "motion")


def attach(prior, decision):
    assert all(prior[k] == decision[k] for k in ("panel", "i", "turn", "register"))
    a = prior["scores"]
    scores = {
        "zero": a["own"],
        **{k: a[k] for k in ("reference", "full", "joint", "motion")},
    }
    for k in route.MODES:
        how = decision[k]
        assert (how is not None) == prior["active"]
        scores[k] = old.path(
            k,
            decision,
            dict(
                failure=not prior["active"],
                joint=a["joint"],
                motion=a["motion"],
                neutral=a["neutral"],
            ),
        )
        if not how:
            assert scores[k] == scores["zero"] == 0
            continue
        # Start from task given, add the change of reader then the cost of resettling.
        routed = a["motion" if how["motion"] else "joint"]
        change = routed - scores["reference"]
        memory = (a["neutral"] - a["motion"]) if how["entered"] else 0.0
        assert abs(scores["reference"] + change + memory - scores[k]) < 2e-15
    target = scores["reference"]
    take = decision["balanced"]
    memory = (a["neutral"] - a["motion"]) if take and take["entered"] else 0.0
    switch = (a["motion" if take["motion"] else "joint"] - target) if take else 0.0
    return dict(
        panel=prior["panel"],
        i=prior["i"],
        turn=prior["turn"],
        group=prior["group"],
        scores=scores,
        **({"domain": prior["domain"]} if "domain" in prior else {}),
        missed={
            k: int(decision[k]["motion"] != prior["required"]) if take else 0
            for k in route.MODES
        },
        zero_error=int(prior["active"] and prior["chosen"] != prior["required"]),
        switch=switch,
        memory=memory,
        read=int(bool(take)),
        entered=int(bool(take and take["entered"])),
    )


def stats(rows):
    keys = ("balanced", *CONTROLS)
    if not rows:
        return {"n": 0}
    out = dict(
        n=len(rows),
        groups=len({r["group"] for r in rows}),
        read=sum(r["read"] for r in rows),
        entrances=sum(r["entered"] for r in rows),
        errors={k: sum(r["missed"][k] for r in rows) for k in route.MODES},
        zero_errors=sum(r["zero_error"] for r in rows),
        switch=float(np.mean([r["switch"] for r in rows])),
        memory=float(np.mean([r["memory"] for r in rows])),
        f1={k: old.average(rows, k) for k in keys},
    )
    assert (
        abs(
            out["f1"]["balanced"]
            - out["f1"]["reference"]
            - out["switch"]
            - out["memory"]
        )
        < 2e-15
    )
    return out


def main(pin):
    tic, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "route.py",
        c.check(s.path("decisions"), pin),
        c.check(s.policy.path("result"), s.GRADE),
        c.check(s.policy.path("check"), s.CHECK),
        s.policy.R / "grade.py",
        s.old.R / "grade.py",
    )
    doc = s.read("decisions", pin)
    guard = s.policy.read("check", s.CHECK)
    assert doc["verified"] and guard["result"] == s.GRADE and guard["verified"]
    previous = s.policy.read("result", s.GRADE)
    rows = [
        attach(a, d)
        for a, d in zip(
            s.policy.rows(previous, old.OUTPUT), s.rows(doc, route.RECORDS), strict=True
        )
    ]
    assert len(rows) == 10379
    metrics = {}
    paired = {}
    pool = defaultdict(list)
    for k in old.previous.FIRST:
        group = sorted([r for r in rows if r["panel"] == k], key=old.previous.address)
        first = [r for r in group if r["turn"] == 0]
        later = [r for r in group if r["turn"] != 0]
        metrics[k] = dict(all=stats(group), first=stats(first), later=stats(later))
        assert (
            abs(
                metrics[k]["all"]["f1"]["zero"]
                - previous["metrics"][k]["all"]["f1"]["own"]
            )
            < 1e-14
        )
        ids, m, n = old.previous.replicate(group)
        paired[k] = {}
        for a in CONTROLS:
            x = np.array([r["scores"]["balanced"] - r["scores"][a] for r in group])
            draw = (m @ np.bincount(ids, weights=x, minlength=m.shape[1])) / n
            paired[k][a] = dict(
                delta=float(x.mean()), interval=old.previous.interval(draw)
            )
            pool[a].append(draw)
    total = {
        k: dict(
            delta=float(np.mean([v[k]["delta"] for v in paired.values()])),
            interval=old.previous.interval(np.mean(draws, axis=0)),
        )
        for k, draws in pool.items()
    }
    tests = {k: total[k]["interval"][0] > 0 for k in ("zero", "other")}
    for k, v in paired.items():
        tests[k + "_f1"] = metrics[k]["all"]["f1"]["balanced"] > (
            0.55 if k == "zh" else 0.40
        )
        tests[k + "_policy"] = v["reference"]["interval"][0] > -0.03
    s.finish(
        "result",
        tic,
        b,
        decisions=pin,
        old=s.GRADE,
        decision=dict(checks=tests, release=all(tests.values())),
        metrics=metrics,
        paired=paired,
        pooled=total,
        seed=s.old.SEED,
        draws=old.previous.N,
        n=len(rows),
        files={OUTPUT: c.rows(s.W / OUTPUT, rows)},
    )


if __name__ == "__main__":
    main(sys.argv[1])
