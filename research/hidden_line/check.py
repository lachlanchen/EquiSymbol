"""Direct paired-index bootstrap and independent word and location recount."""

import sys
import numpy as np
from research.detector_transfer import recount as alt
from research.amount_reader import recount as raw
from . import study as t, seal
from .study import old, prev, c


def interval(a, b, draws, saved):
    assert a.shape == b.shape and len(b) == 100
    denominator = b[draws].sum(1)
    ratio = a[draws].sum(1) / denominator
    assert np.min(denominator) > 0 and saved["samples"] == len(draws) == 10000
    estimators = [a.sum() / b.sum(), *np.percentile(ratio, [2.5, 97.5])]
    np.testing.assert_allclose(
        estimators, [saved[k] for k in ("value", "lo", "hi")], rtol=1e-11, atol=1e-12
    )


def scan(rows, stats):
    assert len(rows) == 100 and len({r["rgb"] for r in rows}) == 100
    methods = set(t.READ) | {"form", "questions", "independent"}
    assert set(stats["stats"]) == methods and set(stats["paired"]) == methods - {
        "matched"
    }
    draws = np.random.default_rng(512233).choice(100, (10000, 100))
    ones = np.ones(100, dtype=int)
    denom = np.array([5 - row["statuses"].count("absent") for row in rows])
    assert int(denom.sum()) == stats["present"] and stats["fields"] == 500
    values = {}
    for name in methods:
        r = [row["arms"][name] for row in rows]
        y = stats["stats"][name]
        counts = {
            k: np.array([sum(f[k] for f in v["fields"]) for v in r])
            for k in r[0]["fields"][0]
        }
        counts["all_five"] = np.array([int(v["all_five"]) for v in r])
        counts["omissions"] = counts["absence_output"] - counts["absence_hit"]
        counts["invented"] = np.array(
            [
                sum(
                    status == "absent"
                    and not f["absence_output"]
                    and not f["format_error"]
                    for status, f in zip(row["statuses"], p["fields"])
                )
                for row, p in zip(rows, r)
            ]
        )
        for k, d in counts.items():
            if k in y:
                assert d.sum() == y[k]
        counts["time_ratio"] = np.array([v["seconds"] for v in r])
        counts["resident_ratio"] = np.array([v["seconds"] - v["decode_s"] for v in r])
        for k, clock in (("time_ratio", "wall"), ("resident_ratio", "remaining")):
            assert abs(counts[k].sum() - y["seconds"][clock]["total"]) < 1e-8
        values[name] = counts
    p = values["matched"]
    total = 0
    for name, table in stats["paired"].items():
        q = values[name]
        for k, rec in table.items():
            if k.endswith("_ratio"):
                interval(q[k], p[k], draws, rec)
            else:
                div = (
                    5 * ones
                    if k in ("exact", "digits")
                    else ones
                    if k == "all_five"
                    else denom
                )
                interval(p[k] - q[k], div, draws, rec)
            total += 1
    return total


def main(pin):
    tick, b = t.begin(
        "check",
        t.R / "check.py",
        t.path("result"),
        prev.R / "recount.py",
        old.R / "recount.py",
    )
    data = t.read("result", pin)
    assert data["seed"] == 512233 and data["draws"] == 10000
    obs = iter(seal.opened(data["seal"]))
    grades = c.consume(t.W / t.GRADES, data["files"][t.GRADES])
    saved, _ = old.linked("grade", prev.GRADE)
    _, models, _ = raw.seal.closed(saved["closure"])
    sm, lg = map(iter, (models["small"], models["general"]))
    checks = {}
    all_large = all_small = present_all = positive = True
    speed = {"time_ratio": True, "resident_ratio": True}
    for part in old.FOLDS:
        rows = []
        for i, ann in enumerate(old.annotations(part)):
            entry, d, classic, back = next(grades), next(obs), next(sm), next(lg)
            assert entry["ordinal"] == i and entry["split"] == part
            assert entry["rgb"] == classic["rgb"] == back["rgb"] == d["rgb"]
            truth = raw.truth(ann)
            assert entry["statuses"] == [q[0] for q in truth]
            outputs = (
                d["arms"]
                | back["arms"]
                | dict(independent=classic["arms"]["independent"])
            )
            assert set(outputs) == set(entry["arms"]) and len(outputs) == 7
            for key, o in outputs.items():
                g = entry["arms"][key]
                assert all(o[k] == g[k] for k in ("seconds", "decode_s"))
                raw.verify(truth, raw.issue(key, o), o.get("boxes", []), g["fields"])
                assert g["all_five"] == all(f["exact"] for f in g["fields"])
                if key in t.READ:
                    alt.check_locations(o, truth, g)
            rows.append(entry)
        result = data["splits"][part]
        checks[part] = dict(
            documents=len(rows), fields=len(rows) * 35, intervals=scan(rows, result)
        )
        for k, item in result["paired"].items():
            if k in ("plain", "other"):
                positive &= item["grounded"]["lo"] > 0.0
                continue
            present_all &= item["present_exact"]["lo"] > -0.02
            if k in ("form", "questions"):
                all_large &= item["exact"]["lo"] > 0.0
                for metric in speed:
                    speed[metric] &= item[metric]["lo"] > 100.0
            else:
                all_small &= item["exact"]["lo"] > -0.02
    assert all(next(it, None) is None for it in (grades, sm, lg, obs))
    ready = all_large and all_small and present_all
    decision = dict(
        eligible=ready,
        predictive_benefit=positive,
        criteria=dict(
            all_large=all_large, all_small=all_small, present_all=present_all
        ),
        speed_lower_above_100=speed,
        hundredfold={k: v and ready for k, v in speed.items()},
    )
    assert decision == data["decision"]
    t.publish(
        "check",
        tick,
        b,
        [],
        verified=True,
        checks=checks,
        result=pin,
        decision=decision,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
