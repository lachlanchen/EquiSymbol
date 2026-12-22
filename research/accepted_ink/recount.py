"""Rational crop tests and a separate implementation of the paired contrasts."""

from collections import Counter
import math
import sys
import numpy as np
from research.bilingual_evidence import recount as exact, metrics, study as est
from . import emit, score, study as s
from .study import c


def audit(row, item, extra, count):
    results = {}
    n = {}
    for k in (*emit.ARMS, "large"):
        a = row["arms"][k] if k != "large" else extra["reference"]
        rect = tuple(a["box"])
        if rect not in results:
            outer, _ = exact.physical(item["evidence"], rect)
            if 2 * outer == 1:
                count["boundary"] += 1
                results[rect] = metrics.overlap(rect, item["evidence"])[0] >= 0.5
            else:
                results[rect] = 2 * outer > 1
        yes = int(results[rect])
        n[k] = {"forced": yes}
        if k == "large":
            continue
        offered = a["logit"] > 0 if "logit" in a else 2 * a["mass"] > a["total"]
        assert offered == a["offer"]
        n[k].update(
            optional=(1 if yes else -1) if offered else 0,
            error=(yes - a["forecast"]) ** 2,
        )
    n["always"] = dict(optional=1 if n["reference"]["forced"] else -1)
    n["decline"] = dict(optional=0)
    assert n == row["grade"] and row["available"] == extra["available"]
    count.update(questions=1, compared=len(n), boxes=len(results))


def recount(records, table, seed):
    assert (
        len(records) == table["n"] and table["seed"] == seed and table["draws"] == 10000
    )
    assert table["available"] == sum(x["available"] for x in records)
    outcomes = {}
    for k in score.NAMES:
        for name in records[0]["grade"][k]:
            outcomes[k, name] = np.array([x["grade"][k][name] for x in records], float)
    assert int(outcomes["large", "forced"].sum()) == table["larger_correct"]
    for k in emit.ARMS:
        q = outcomes[k, "optional"]
        hit = outcomes[k, "forced"] == 1
        done = q != 0
        no = np.array([not x["available"] for x in records])
        mark = dict(
            hits=int(hit.sum()),
            offered=int(done.sum()),
            correct=int((q > 0).sum()),
            false=int((q < 0).sum()),
            foregone=int((~done & hit).sum()),
            avoided=int((~done & ~hit).sum()),
            no_candidate=int(no.sum()),
            bad_offer_no_candidate=int((done & no).sum()),
            precision=float((q > 0).sum() / done.sum()) if done.any() else None,
            coverage=float(done.mean()),
            net=int(q.sum()),
        )
        assert table["arms"][k] == dict(mark, mse=table["arms"][k]["mse"])
        assert (
            abs(
                math.fsum(outcomes[k, "error"]) / len(records) - table["arms"][k]["mse"]
            )
            < 1e-13
        )
    keys = list(outcomes)
    observed = np.column_stack([outcomes[p] for p in keys])
    names = {}
    ids = [names.setdefault(x["rgb"], len(names)) for x in records]
    assert len(names) == table["photographs"]
    grouped = np.zeros((len(names), len(keys) + 1))
    for j, i in enumerate(ids):
        grouped[i, :-1] += observed[j]
        grouped[i, -1] += 1
    rng = np.random.default_rng(seed)
    draws = np.empty((10000, len(keys)))
    for lo in range(0, len(draws), 160):
        block = draws[lo : lo + 160]
        idx = rng.integers(len(names), size=(len(block), len(names)))
        mult = np.stack([np.bincount(x, minlength=len(names)) for x in idx])
        sums = mult.astype(float) @ grouped
        block[:] = sums[:, :-1] / sums[:, [-1]]
    observed_count = 0
    max_error = 0.0
    for k, m in keys:
        if k == "reference":
            continue
        orig = outcomes["reference", m] - outcomes[k, m]
        v = draws[:, keys.index(("reference", m))] - draws[:, keys.index((k, m))]
        low, high = np.quantile(v, [0.025, 0.975])
        data = table["comparisons"][k][m]
        assert (
            int((orig > 0).sum()) == data["plus"]
            and int((orig < 0).sum()) == data["minus"]
        )
        assert int((orig == 0).sum()) == data["equal"]
        max_error = max(
            max_error,
            abs(low - data["low"]),
            abs(high - data["high"]),
            abs(math.fsum(orig) / len(orig) - data["delta"]),
            abs(math.fsum(max(0, x) for x in orig) - data["positive"]),
            abs(math.fsum(min(0, x) for x in orig) - data["negative"]),
        )
        observed_count += 1
    assert max_error < 1e-9 and observed_count == 18
    return dict(contrasts=observed_count, drift=float(max_error))


def main(pin):
    t = s.begin("recount")
    report, b = s.read("result", pin)
    rows, truth, aux, params, h = score.open_all(report["seal"], report["previous"])
    assert h.items() <= b.items() and params == report["parameters"]
    numbers = Counter()
    ledger = list(c.consume(score.GRADES, report["grades"]))
    for record, raw, y, extra in zip(ledger, rows, truth, aux, strict=True):
        assert {
            k: v for k, v in record.items() if k not in ("grade", "available")
        } == raw
        audit(record, y, extra, numbers)
    assert numbers["questions"] == est.N
    tables = report["tables"]
    checks = {
        k: recount(
            [r for r in ledger if k == "all" or r["language"] == k], tables[k], seed
        )
        for k, seed in score.SEED.items()
    }

    def threshold(metric, names):
        return min(
            tables[lang]["comparisons"][k][metric]["low"]
            for lang in ("en", "zh")
            for k in names.split()
        )

    gates = dict(
        forced=threshold("forced", "exchanged overlap peak") > 0,
        optional=threshold("optional", "exchanged overlap peak decline always") > 0,
        forced_loss=threshold("forced", "binary normalised") > 0,
        optional_loss=threshold("optional", "binary normalised") > 0,
        compact=params["writer"] >= 100 * params["new"]
        and threshold("forced", "large") > -0.03,
    )
    assert gates == report["gates"]
    s.publish(
        "recount",
        t,
        b | s.bind(s.R / "recount.py", est.R / "recount.py"),
        result=pin,
        counts=dict(numbers),
        verified=True,
        checks=checks,
        gates=gates,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
