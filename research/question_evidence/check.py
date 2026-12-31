"""Recount against archived answers and the original weight traces."""

import sys
from collections import defaultdict
import numpy as np
from research.conditional_reading import switches
from research.question_policy.check import score
from research.reading_prior.check import certify
from . import study as s, grade as g, route, fit as model
from .study import c


def cross(report):
    cases = s.read("decisions", report["decisions"])
    fit = s.read("fit", cases["fit"])
    trace = np.load(s.file(fit, model.LOG), allow_pickle=False)
    assert trace.shape == (16158, 4) and np.isfinite(trace).all()
    n = 0
    for info in fit["epochs"]:
        end = n + info["updates"]
        stats = trace[n:end].astype(float)
        assert stats[:, 0].sum() / 256493 == info["loss"]
        assert stats[:, 1].sum() / 256493 == info["accuracy"]
        n = end
    assert n == len(trace) and fit["binary"] == s.prior.TRAIN
    paths = s.old.read("switch", g.old.SWITCH)
    samples = s.binary.read("result", s.prior.GRADE)
    grids = defaultdict(list)
    worst = 0.0
    for d, x, y, z in zip(
        s.rows(cases, route.RECORDS),
        s.old.rows(paths, switches.FILE),
        s.rows(report, g.OUTPUT),
        s.binary.rows(samples, g.old.OUTPUT),
        strict=True,
    ):
        assert all(d[k] == x[k] == y[k] == z[k] for k in ("panel", "i", "turn"))
        if x["failure"] or x["break_at"]:
            last = dict.fromkeys(route.MODES, False)
        for k in route.MODES:
            estimate, last[k] = score(x, last[k], d[k])
            worst = max(worst, abs(estimate - y["scores"][k]))
        for k in ("joint", "motion", "reference", "full", "zero"):
            assert y["scores"][k] == z["scores"]["own" if k == "zero" else k]
        grids[d["panel"]].append(y)
    assert sum(map(len, grids.values())) == report["n"] == 10379
    return grids, worst


def main(pin):
    tic, b = s.begin(
        "check",
        s.R / "check.py",
        s.R / "grade.py",
        s.prior.R / "check.py",
        s.prior.R / "grade.py",
        s.old.R / "switches.py",
        s.R / "route.py",
        s.old.R / "check.py",
        s.binary.R / "check.py",
        c.check(s.path("result"), pin),
    )
    report = s.read("result", pin)
    grids, error = cross(report)
    drift, count = certify(grids, report)
    assert error < 1e-14 and drift < 5e-13 and count == 28
    assert report["positive_persistence"] == (
        report["pooled"]["pooled"]["interval"][0] > 0
    )
    assert report["labels"] == route.NAMES
    s.finish(
        "check",
        tic,
        b,
        result=pin,
        verified=True,
        error=error,
        intervals=count,
        drift=drift,
        n=report["n"],
    )


if __name__ == "__main__":
    main(sys.argv[1])
