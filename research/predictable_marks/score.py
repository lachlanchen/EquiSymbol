"""Paired, stopped answers on every question, including failures to represent the page."""

from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
import re
import sys

import numpy as np
import pyarrow.parquet as pq

from research.mixed_reading import grade as earlier
from . import sources as s, seal, collect
from .sources import E, R, W, c, MODES, SEED

DRAWS = 10000
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)%?")


def fraction(value):
    if NUMBER.fullmatch(value) is None:
        return None
    return Fraction(Decimal(value.removesuffix("%"))) / (
        100 if value.endswith("%") else 1
    )


def relaxed(answer, reference):
    if answer == reference:
        return True
    a, b = fraction(answer), fraction(reference)
    return a is not None and b is not None and abs(a - b) * 20 <= abs(b)


def chart_grade(row, targets):
    a = row.get("record") or {}
    good = bool(a.get("valid"))
    answer = c.normalize(a.get("text") or "")
    refs = [c.normalize(y) for y in targets]
    if not refs or any(not z for z in refs):
        raise ValueError("Missing chart reference")
    return dict(
        complete=good,
        exact=good and answer in refs,
        relaxed=good and any(relaxed(answer, z) for z in refs),
        cap=a.get("stop") == "cap",
        empty=not answer,
        numeric=any(fraction(z) is not None for z in refs),
    )


def grades(pin):
    meta, panels, arms = seal.authorized(pin)
    up = s.verified("sources", meta["source"])
    # Both input panels and the six complete replies on each must close first.
    table = s.source(up["bindings"][str(s.ASSET)])
    assert c.sha(table) == up["table"]
    chart = pq.ParquetFile(table).read(columns=["query", "label"], use_threads=False)
    results = {"charts": [], "mixed": []}
    for i, (x, r) in enumerate(zip(panels["charts"], chart.to_pylist(), strict=True)):
        assert x["id"] == i and c.digest(r["query"]) == x["question"]
        methods = {
            k: chart_grade(arm[i], r["label"]) for k, arm in arms["charts"].items()
        }
        results["charts"].append(
            dict(
                id=i,
                group=x["group"],
                category=x["category"],
                overlap=x["overlap"],
                methods=methods,
            )
        )
    old = s.previous.verified("sources", up["mixed"])
    values = {}
    for _, rows in s.previous.subjects(old["source"], fields=["id", "answer"]):
        for row in rows:
            assert row["id"] not in values
            values[row["id"]] = row["answer"]
    for i, x in enumerate(panels["mixed"]):
        n = x["n"]
        true = values[x["id"]]
        assert len(true) == 1 and "A" <= true < chr(65 + n)
        methods = {}
        for k, arm in arms["mixed"].items():
            value = earlier.grade(arm[i], true, n)
            methods[k] = {
                j: v
                for j, v in value.items()
                if j in ("complete", "exact", "cap", "empty", "format")
            }
        results["mixed"].append(
            dict(
                id=x["id"], group=x["question"], category=x["subject"], methods=methods
            )
        )
    return results, arms, meta


def counts(rows):
    return {
        method: {
            k: sum(int(x["methods"][method][k]) for x in rows)
            for k in rows[0]["methods"][method]
        }
        for method in MODES
    }


def paired(rows, score, draws=DRAWS):
    """Resample image identities with all their questions, preserving unequal sizes."""
    group = defaultdict(list)
    for i, x in enumerate(rows):
        group[x["group"]].append(i)
    ids = list(group.values())
    sizes = np.array(list(map(len, ids)), dtype=np.int64)
    hits = np.array([[r["methods"][m][score] for m in MODES] for r in rows], np.int64)
    total = np.array([hits[at].sum(0) for at in ids])
    resampled = []
    rng = np.random.Generator(np.random.PCG64(SEED))
    for offset in range(0, draws, 128):
        sample = rng.integers(len(ids), size=(min(128, draws - offset), len(ids)))
        resampled.append(total[sample].sum(1) / sizes[sample].sum(1, keepdims=True))
    rates = np.vstack(resampled)
    output = {}
    for i, k in enumerate(MODES):
        x = hits[:, i]
        output[k] = {}
        for j, h in enumerate(MODES):
            if i == j:
                continue
            y = hits[:, j]
            lo, hi = np.quantile(rates[:, i] - rates[:, j], [0.025, 0.975])
            output[k][h] = dict(
                gain=int((x > y).sum()),
                loss=int((x < y).sum()),
                both=int((x * y).sum()),
                neither=int(((1 - x) * (1 - y)).sum()),
                mean=float(np.mean(x - y)),
                lo=float(lo),
                hi=float(hi),
            )
    return output


def report(name, records, outputs):
    by = defaultdict(list)
    for r in records:
        by[r["category"]].append(r)
    if name == "charts":
        for x in records:
            if not x["overlap"]:
                by["no_earlier_chart_overlap"].append(x)
            if x["methods"]["full"]["numeric"]:
                by["numeric"].append(x)
    return dict(
        n=len(records),
        groups=len({r["group"] for r in records}),
        grades=counts(records),
        categories={
            k: dict(n=len(rows), counts=counts(rows)) for k, rows in by.items()
        },
        comparisons={
            k: paired(records, k)
            for k in (("exact", "relaxed") if name == "charts" else ("exact",))
        },
        costs={k: collect.summary(rs) for k, rs in outputs.items()},
    )


def efficiency(r, mode="predict"):
    costs = r["costs"]
    full, candidate = costs["full"], costs[mode]
    diffs = r["comparisons"]["exact"][mode]
    # A refused input must not look faster.
    complete = full["status"] == candidate["status"] == {"emitted": r["n"]}
    checks = dict(
        every_item=complete,
        quality=diffs["full"]["lo"] > -0.03,
        displaced=diffs["displaced"]["lo"] > 0,
        positions=5 * candidate["kept"] <= 3 * full["kept"],
        median=10 * candidate["times"]["model_s"]["median"]
        <= 9 * full["times"]["model_s"]["median"],
        total=candidate["times"]["model_s"]["total"]
        < full["times"]["model_s"]["total"],
        wall=candidate["times"]["wall_s"]["total"] < full["times"]["wall_s"]["total"],
    )
    return dict(
        checks=checks,
        passes=all(checks.values()),
        visual_ratio=candidate["kept"] / full["kept"],
        median_ratio=candidate["times"]["model_s"]["median"]
        / full["times"]["model_s"]["median"],
        total_ratio=candidate["times"]["model_s"]["total"]
        / full["times"]["model_s"]["total"],
    )


def decision(panels):
    results = {k: efficiency(v) for k, v in panels.items()}
    improvement = {
        k: {
            name: value["comparisons"]["exact"]["predict"][name]["lo"] > 0
            for name in ("linear", "grid")
        }
        for k, value in panels.items()
    }
    return dict(
        learning=all(all(x.values()) for x in improvement.values()),
        pooled=improvement,
        efficiency=results,
        replay=all(x["passes"] for x in results.values()),
    )


def run(pin):
    start = c.start()
    out = E / "result.json"
    ledger = W / "grades.jsonl.gz"
    s.check_new(out, ledger)
    rows, outputs, meta = grades(pin)
    results = {k: report(k, v, outputs[k]) for k, v in rows.items()}
    file = c.rows(
        ledger,
        (dict(panel=name, **item) for name, group in rows.items() for item in group),
    )
    files = {
        **meta["bindings"],
        **c.pins([R / "score.py", s.previous.R / "grade.py"]),
        str(E / "freeze.json"): pin,
    }
    c.verify(files)
    info = dict(
        bindings=files,
        freeze=pin,
        ledger=file,
        draws=DRAWS,
        seed=SEED,
        panels=results,
        decision=decision(results),
        cost=c.cost(start),
    )
    print("grade", c.save(out, info), info["decision"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
