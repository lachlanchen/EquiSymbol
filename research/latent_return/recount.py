"""Rational crop tests and a separate implementation of the paired contrasts."""

from collections import Counter
from zipfile import ZipFile
import math
import sys
import numpy as np
from research.bilingual_evidence import recount as exact, metrics, study as est
from . import emit, score, study as s
from .study import c


def audit(row, item, extra, d, count):
    seen = {}
    points = item["evidence"]

    def physical(rect):
        rect = tuple(map(int, rect))
        if rect not in seen:
            outer, _ = exact.physical(points, rect)
            hit = 2 * outer > 1
            if outer * 2 == 1:
                count["boundary"] += 1
                hit = metrics.overlap(rect, points)[0] >= 0.5
            seen[rect] = (float(outer), int(hit))
        return seen[rect]

    for arm in score.NAMES:
        record = row["arms"][arm] if arm != "large" else extra["reference"]
        value, yes = physical(record["box"])
        grade = row["grade"][arm]
        assert grade["hit"] == yes and abs(value - grade["overlap"]) < 1e-11
        count["physically_checked"] += 1
    coord = list(map(int, points))
    poly = exact.hull(list(zip(coord[::2], coord[1::2], strict=True)))
    twice = exact.area(poly)
    lo, top = np.min(np.asarray(poly), axis=0)
    hi, bottom = np.max(np.asarray(poly), axis=0)
    x, y, z, w = d["boxes"].astype(np.int64).T
    common = (np.minimum(hi, z) - np.maximum(lo, x)).clip(min=0) * (
        np.minimum(w, bottom) - np.maximum(y, top)
    ).clip(min=0)
    full = (z - x) * (w - y)
    # The hit threshold requires the intersection to cover at least half of each area.
    admissible = np.flatnonzero(
        (4 * common >= twice)
        & (2 * common >= full)
        & (full <= twice)
        & (4 * full >= twice)
    )
    ok = {int(j) for j in admissible if physical(d["boxes"][j])[1]}
    ids = d["ids"]
    cell = (ids // 400) * 16 + (ids % 80) // 5
    scoremap = d["blank"].astype(np.float64) + d["question"]
    _, ix = np.unique(cell[np.argsort(-scoremap, kind="stable")], return_index=True)
    records = set(np.argsort(-scoremap, kind="stable")[ix].tolist())
    inside = ok & records
    assert row["limits"] == dict(
        proposal=bool(ok),
        representative=bool(inside),
        hits=len(ok),
        remaining=len(inside),
        groups=len(records),
    )
    count["feasible_proposals"] += len(admissible)
    count["proposals"] += len(ids)
    count["questions"] += 1


def recount(records, table, seed):
    assert (
        len(records) == table["n"] and table["seed"] == seed and table["draws"] == 10000
    )
    limits = Counter()
    for row in records:
        a = row["limits"]["hits"] > 0
        b = row["limits"]["remaining"] > 0
        d = row["grade"]["predict"]["hit"] == 1
        limits.update(
            available=int(a),
            achievable=int(b),
            hit=int(d),
            no_proposal=int(not a and not d),
            local=int(not d and a and not b),
            global_error=int(not d and b),
            rounded_exception=int(d and not b),
        )
    assert dict(limits) == table["limits"]
    outcomes = {}
    for k in score.NAMES:
        for name in score.METRICS:
            outcomes[k, name] = np.array([x["grade"][k][name] for x in records], float)
        assert table["arms"][k]["hits"] == int(outcomes[k, "hit"].sum())
        assert (
            abs(
                math.fsum(outcomes[k, "overlap"]) / len(records)
                - table["arms"][k]["overlap"]
            )
            < 1e-12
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
        if k == "predict":
            continue
        orig = outcomes["predict", m] - outcomes[k, m]
        v = draws[:, keys.index(("predict", m))] - draws[:, keys.index((k, m))]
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
    assert max_error < 1e-9 and observed_count == 16
    return dict(contrasts=observed_count, drift=float(max_error))


def main(pin):
    t = s.begin("recount")
    report, b = s.read("result", pin)
    rows, truth, aux, params, h, (sources, dense, meta) = score.open_all(
        report["seal"], report["previous"]
    )
    assert h.items() <= b.items() and params == report["parameters"]
    numbers = Counter()
    ledger = list(c.consume(score.GRADES, report["grades"]))
    with ZipFile(c.check(emit.CHANGES, meta["changes"])) as z:
        batch = emit.batches(sources, dense)
        for record, raw, y, extra, (row, _, grid) in zip(
            ledger, rows, truth, aux, batch, strict=True
        ):
            assert {
                k: v for k, v in record.items() if k not in ("grade", "limits")
            } == raw
            assert row["ordinal"] == record["ordinal"]
            audit(record, y, extra, emit.amend(record, grid, z), numbers)
            if numbers["questions"] % 500 == 0:
                print(numbers["questions"], numbers["feasible_proposals"], flush=True)
    assert numbers["questions"] == est.N
    tables = report["tables"]
    checks = {
        k: recount(
            [r for r in ledger if k == "all" or r["language"] == k], tables[k], seed
        )
        for k, seed in score.SEED.items()
    }

    def lower(arms):
        return min(
            tables[lang]["comparisons"][k]["hit"]["low"]
            for lang in ("en", "zh")
            for k in arms.split()
        )

    gates = dict(
        improvement=lower("eye exchanged") > 0,
        prediction=lower("eye exchanged direct other") > 0,
        direction=lower("eye exchanged direct other reverse") > 0,
        scene=lower("eye exchanged no_scene rotated") > 0,
        size_and_overlap=params["writer"] >= 100 * params["new"]
        and lower("large") > -0.03,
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
