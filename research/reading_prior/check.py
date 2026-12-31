"""Reconstruct all thresholds by sorted class counts and replay saved address outcomes."""

from bisect import bisect_right
from collections import defaultdict
from math import fsum, nextafter
from fractions import Fraction
import sys
import numpy as np

from research.conditional_reading import check, switches
from research.question_policy.check import score
from . import study as s, grade as g, route, calibrate
from .study import c


def boundaries(means, tags, roles):
    parts = defaultdict(list)
    for m, t in zip(means, tags, strict=True):
        parts[t].append(m)
    for raw in parts.values():
        raw.sort()
    choices = set(means)
    choices.update([0.0, nextafter(min(means), -float("inf"))])

    def loss(m):
        mistakes = 0
        err = []
        for k, raw in parts.items():
            n = len(raw)
            nmiss = bisect_right(raw, m)
            if not roles[k]:
                nmiss = n - nmiss
            err.append(Fraction(nmiss, n))
            mistakes += nmiss
        return max(err), mistakes

    balanced = min((*loss(m), abs(m), m) for m in choices)
    pooled = min((*reversed(loss(m)), abs(m), m) for m in choices)
    return balanced[-1], pooled[-1]


def cross(report):
    cases = s.read("decisions", report["decisions"])
    fit = s.read("fit", cases["fit"])
    with np.load(s.file(fit, calibrate.BANK), allow_pickle=False) as bank:
        means = []
        acc = 0.0
        for raw, n in zip(bank["value"], bank["size"], strict=True):
            if n == 1:
                acc = 0.0
            acc += float(raw)
            means.append(acc / int(n))
        assert np.array_equal(means, bank["mean"]) and len(means) == 13490
        a, b = boundaries(means, bank["tag"].tolist(), fit["choice"]["roles"])
        assert cases["boundaries"] == dict(balanced=a, pooled=b)
    paths = s.old.read("switch", g.old.SWITCH)
    samples = s.policy.read("result", s.GRADE)
    grids = defaultdict(list)
    worst = 0.0
    for d, x, y, z in zip(
        s.rows(cases, route.RECORDS),
        s.old.rows(paths, switches.FILE),
        s.rows(report, g.OUTPUT),
        s.policy.rows(samples, g.old.OUTPUT),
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


def certify(grids, report):
    rep = defaultdict(list)
    means = defaultdict(list)
    intervals = 0
    worst = 0.0
    flags = {}
    for lang in ("en", "zh", "coqa"):
        rows = sorted(grids[lang], key=lambda r: (r["i"], r["turn"], r["group"]))
        lookup, draw = check.draw(rows)
        n = np.zeros(len(lookup))
        for r in rows:
            n[lookup[r["group"]]] += 1
        den = n[draw].sum(1)
        records = report["metrics"][lang]
        for key, details in {
            "all": records["all"],
            "first": records["first"],
            "later": records["later"],
        }.items():
            take = [
                r
                for r in rows
                if key == "all"
                or key == r.get("domain", lang)
                or (key == "first" and r["turn"] == 0)
                or (key == "later" and r["turn"] > 0)
            ]
            assert len(take) == details["n"]
            for k, est in details.get("f1", {}).items():
                if not take:
                    assert est is None
                else:
                    worst = max(
                        worst, abs(fsum(r["scores"][k] for r in take) / len(take) - est)
                    )
        flags[lang + "_f1"] = fsum(r["scores"]["balanced"] for r in rows) / len(
            rows
        ) > (0.55 if lang == "zh" else 0.4)
        assert set(report["paired"][lang]) == set(g.CONTROLS)
        for k, entry in report["paired"][lang].items():
            changes = []
            group = np.zeros(len(lookup))
            for r in rows:
                v = r["scores"]["balanced"] - r["scores"][k]
                changes.append(v)
                group[lookup[r["group"]]] += v
            method = group[draw].sum(1) / den
            interval = np.quantile(method, [0.025, 0.975])
            mean = fsum(changes) / len(changes)
            worst = max(
                worst,
                abs(mean - entry["delta"]),
                float(np.abs(interval - entry["interval"]).max()),
            )
            rep[k].append(method)
            means[k].append(mean)
            intervals += 1
            if k == "reference":
                flags[lang + "_policy"] = bool(interval[0] > -0.03)
    for k in g.CONTROLS:
        entry = report["pooled"][k]
        qs = np.quantile(sum(rep[k]) / 3, [0.025, 0.975])
        worst = max(
            worst,
            abs(fsum(means[k]) / 3 - entry["delta"]),
            float(np.abs(qs - entry["interval"]).max()),
        )
        intervals += 1
        if k in {"zero", "other"}:
            flags[k] = bool(qs[0] > 0)
    assert (
        flags == report["decision"]["checks"]
        and all(flags.values()) == report["decision"]["release"]
    )
    return worst, intervals


def main(pin):
    tic, b = s.begin(
        "check",
        s.R / "check.py",
        s.R / "grade.py",
        s.R / "calibrate.py",
        s.R / "route.py",
        s.old.R / "check.py",
        s.policy.R / "check.py",
        c.check(s.path("result"), pin),
    )
    report = s.read("result", pin)
    grids, error = cross(report)
    drift, count = certify(grids, report)
    assert error < 1e-14 and drift < 5e-13 and count == 28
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
