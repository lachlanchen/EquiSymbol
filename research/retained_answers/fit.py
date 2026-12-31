"""Refit a cut on the 4,195 calibration predictions. No development labels."""

from collections import defaultdict
from fractions import Fraction
from math import lcm
import sys
from research.paired_refusal import fit as parent
from . import policy, study as s
from .study import c


def independent(rows, summary, sweep):
    # Recompute passage costs from the original proposals, without the sort-based fitter.
    groups = defaultdict(list)
    for x in rows:
        if not x.absent and x.correct and x.score >= summary["baseline"]:
            groups[x.passage].append(x.score)
    n = len(groups)
    assert n == summary["passages"]
    scale = lcm(*(len(x) for x in groups.values()))
    sets = [(x, scale // len(x)) for x in groups.values()]
    allowed = []
    for cut, value, worst, mean, eta, total, feasible in sweep:
        freq = [sum(s < cut for s in x) for x, w in sets]
        loss = [k * w for k, (_, w) in zip(freq, sets, strict=True)]
        assert total == sum(freq)
        assert Fraction(sum(loss), max(n, 1) * scale) == mean
        # Test every possible breakpoint of the supporting level.
        if n:
            histogram = defaultdict(int)
            for x in loss:
                histogram[x] += 1
            values = {
                h: n * h + 2 * sum(max(0, d - h) * m for d, m in histogram.items())
                for h in histogram
            }
            assert min(values.values()) == worst * n * scale == values[eta * scale]
            ok = 10 * min(values.values()) <= n * scale
        else:
            ok = cut == summary["baseline"]
        assert ok == feasible
        if ok:
            allowed.append((value, -cut))
    assert -max(allowed)[1] == summary["cutoff"]


def main(plan, calibration):
    assert plan == s.PLAN and calibration == s.CAL
    t, b = s.begin(
        "fit",
        s.R / "fit.py",
        s.first.R / "fit.py",
        s.orig.R / "course.py",
        "research/reading_windows/build.py",
        s.first.path("fit"),
    )
    cal, doc = parent.cached()
    previous = s.first.read("fit", s.FIRST_FIT)
    assert (
        previous["calibration"] == calibration
        and previous["original"] == cal["files"]["page.json"]
    )
    parts = parent.partitions(cal)
    summary = []
    curves = []
    for script, p in enumerate(parts):
        report, curve = policy.fit(p, doc["cuts"][script])
        earlier = previous["summary"][script]
        assert (
            report["unconstrained"] == earlier["cutoff"]
            and report["previous_pair"] == earlier["after"]
        )
        independent(p, report, curve)
        summary.append(report)
        curves.extend([script, *policy.record(v)] for v in curve)
    cuts = [x["cutoff"] for x in summary]
    fixed = dict(doc, cuts=cuts)
    files = {
        "reader.json": c.save(s.W / "reader.json", fixed),
        "risk.gz": c.rows(s.W / "risk.gz", curves),
    }
    assert parent.live.assets(s.W / "reader.json", files["reader.json"])[0] == fixed
    print(summary, flush=True)
    s.finish(
        "fit",
        t,
        b,
        verified=True,
        calibration=calibration,
        original=previous["original"],
        previous=s.FIRST_FIT,
        files=files,
        summary=summary,
        cuts=cuts,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
