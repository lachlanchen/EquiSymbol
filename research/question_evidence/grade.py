"""Use the fixed decisions with the original three outcomes for each turn."""

from collections import defaultdict
import sys
import numpy as np
from research.reading_prior.grade import attach, stats, old, CONTROLS, OUTPUT
from . import route, study as s
from .study import c


def main(pin):
    tic, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "route.py",
        c.check(s.path("decisions"), pin),
        c.check(s.binary.path("result"), s.prior.GRADE),
        c.check(s.binary.path("check"), s.prior.CHECK),
        s.binary.R / "grade.py",
        s.old.R / "grade.py",
        s.prior.R / "grade.py",
        s.prior.R / "route.py",
    )
    doc = s.read("decisions", pin)
    guard = s.binary.read("check", s.prior.CHECK)
    assert doc["verified"] and guard["result"] == s.prior.GRADE and guard["verified"]
    previous = s.binary.read("result", s.prior.GRADE)
    rows = [
        attach(a, d)
        for a, d in zip(
            s.binary.rows(previous, old.OUTPUT), s.rows(doc, route.RECORDS), strict=True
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
        old=s.prior.GRADE,
        decision=dict(checks=tests, release=all(tests.values())),
        metrics=metrics,
        labels=route.NAMES,
        positive_persistence=total["pooled"]["interval"][0] > 0,
        paired=paired,
        pooled=total,
        seed=s.old.SEED,
        draws=old.previous.N,
        n=len(rows),
        files={OUTPUT: c.rows(s.W / OUTPUT, rows)},
    )


if __name__ == "__main__":
    main(sys.argv[1])
