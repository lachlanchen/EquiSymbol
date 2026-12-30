"""Independent arithmetic on the two possible paths and original cluster draws."""

from collections import defaultdict, Counter
from math import fsum
import sys
import numpy as np
from research.conditional_reading import check, switches
from . import study as s, routes, grade as g
from .study import c
from research.question_policy import study as previous, grade as policy


def score(row, old, changed):
    if changed is None:
        assert row["failure"] and row["joint"] == row["motion"] == row["neutral"] == 0
        return 0.0, False
    on = changed["motion"]
    lost = on * (not old)
    assert lost == int(changed["entered"])
    diff = row["motion"] - row["joint"]
    cost = row["neutral"] - row["motion"]
    return fsum((row["joint"], on * diff, lost * cost)), on


def check_rows(report):
    doc = s.read("routes", s.read("verify", report["verify"])["routes"])
    movement = s.old.read("switch", report["paths"])
    earlier = s.old.read("result", s.old.read("check", s.CHECK)["result"])
    local = {}
    for r in s.old.rows(earlier, g.previous.TABLE):
        if r["panel"] in ("en", "zh", "coqa") and r["label"] in (
            "full",
            "shared",
            "tagged",
        ):
            local[r["label"], r["panel"], r["i"], r["turn"]] = r
    evidence = defaultdict(Counter)
    grids = defaultdict(list)
    high = 0.0
    count = 0
    study = previous.read("check", s.PRIOR)
    source = previous.read("result", study["result"])
    for d, b, r, x in zip(
        s.rows(doc, routes.OUTPUT),
        s.old.rows(movement, switches.FILE),
        s.rows(report, g.OUTPUT),
        previous.rows(source, policy.OUTPUT),
        strict=True,
    ):
        address = tuple(d[k] for k in ("panel", "i", "turn"))
        assert (
            r["scores"]["question"] == x["scores"]["own"]
            and r["from_question"] == x["chosen"]
        )
        for e in (b, r, x):
            assert address == tuple(e[k] for k in ("panel", "i", "turn"))
        label = address[0]
        if b["break_at"] or b["failure"]:
            prior = [False, False, False]
        for j, key in enumerate(("own", "displaced", "reverse")):
            val, prior[j] = score(b, prior[j], d[key])
            high = max(high, abs(val - r["scores"][key]))
            count += 1
        selected = "motion" if label == "coqa" else "joint"
        assert b[selected] == r["scores"]["reference"]
        for m in ("joint", "motion", "neutral"):
            assert b[m] == r["scores"][m]
        for m in ("full", "shared", "tagged"):
            z = local.pop((m, *address))
            assert z["f1"] == r["scores"][m] and z["group"] == r["group"]
            if m == "full":
                assert z.get("domain") == r.get("domain")
                assert (
                    z["route"] == ("motion" if r["previous"] else "joint")
                    if r["active"]
                    else z["route"] is None
                )
        if not b["failure"]:
            assert (
                d["register"] == r["register"]
                and r["chosen"] == d["own"]["motion"]
                and r["active"]
            )
            evidence[d["register"]][label == "coqa"] += 1
        grids[label].append(r)
    assert not local and count == 31137
    joint = report["question_ceiling"]
    assert joint["n"] == 10303 and joint["questions"] == len(evidence)
    assert joint["ambiguous"] == sum(len(v) > 1 for v in evidence.values())
    assert joint["attainable"] == sum(v.most_common(1)[0][1] for v in evidence.values())
    return grids, high, count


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
            **records["domains"],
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
            for k, est in details["f1"].items():
                if not take:
                    assert est is None
                else:
                    worst = max(
                        worst, abs(fsum(r["scores"][k] for r in take) / len(take) - est)
                    )
        flags[lang + "_f1"] = fsum(r["scores"]["own"] for r in rows) / len(rows) > (
            0.55 if lang == "zh" else 0.4
        )
        assert set(report["paired"][lang]) == set(g.CONTROLS)
        for k, entry in report["paired"][lang].items():
            changes = []
            group = np.zeros(len(lookup))
            for r in rows:
                v = r["scores"]["own"] - r["scores"][k]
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
                flags[lang + "_retain"] = bool(interval[0] > -0.03)
    for k in g.CONTROLS:
        entry = report["pooled"][k]
        qs = np.quantile(sum(rep[k]) / 3, [0.025, 0.975])
        worst = max(
            worst,
            abs(fsum(means[k]) / 3 - entry["delta"]),
            float(np.abs(qs - entry["interval"]).max()),
        )
        intervals += 1
        if k == "reverse":
            assert bool(qs[0] > 0) == report["decision"]["order"]
        if k in {"full", "displaced", "question"}:
            flags[k] = bool(qs[0] > 0)
    assert (
        flags == report["decision"]["support"]
        and all(flags.values()) == report["decision"]["advance"]
    )
    return worst, intervals


def main(pin):
    t, b = s.begin(
        "check",
        s.R / "check.py",
        s.R / "grade.py",
        c.check(s.path("result"), pin),
        s.old.R / "check.py",
    )
    report = s.read("result", pin)
    grids, d, count = check_rows(report)
    deviation, n = certify(grids, report)
    assert n == 36 and max(deviation, d) < 1e-10
    s.finish(
        "check",
        t,
        b,
        result=pin,
        verified=True,
        deviation=deviation,
        cells=count,
        intervals=n,
        drift=d,
        decision=report["decision"],
    )


if __name__ == "__main__":
    main(sys.argv[1])
