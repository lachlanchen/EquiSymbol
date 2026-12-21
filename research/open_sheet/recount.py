"""Recompute every decision and interval from raw archived packets and pages."""

import sys
import json
import gzip
import math
import numpy as np
from research.reading_field import validation, recount, study as fields
from research.optimal_view import bench
from . import study as s
from .study import c


def agreement(x, y):
    if isinstance(y, list):
        assert len(x) == len(y)
        for a, b in zip(x, y, strict=True):
            agreement(a, b)
    elif isinstance(y, float):
        assert math.isclose(x, y, abs_tol=1e-11, rel_tol=1e-11), (x, y)
    else:
        assert x == y, (x, y)


def ratio(a, b, index, v):
    a, b = [np.array(x, dtype=np.float64) for x in (a, b)]
    assert np.min(b) > 0
    trials = a[index].sum(axis=1) / b[index].sum(axis=1)
    agreement(sum(a) / sum(b), v["observed"])
    agreement(np.percentile(trials, [2.5, 97.5]), v["interval"])


def check(ledger, summary, modes, costs=None):
    count = len(ledger)
    indices = np.random.Generator(np.random.PCG64(1200421)).integers(
        count, size=(10000, count)
    )
    n = [len(p["questions"]) for p in ledger]
    assert summary["questions"] == sum(n) and summary["pages"] == count
    for k in modes:
        scores = [q["scores"][k] for p in ledger for q in p["questions"]]
        sums = summary["scores"][k]
        for field in scores[0]:
            total = sum(float(row[field]) for row in scores)
            agreement(
                total / len(scores) if field == "anls" else int(total), sums[field]
            )
        correct = sum(
            all(q["scores"][k]["exact"] for q in p["questions"]) for p in ledger
        )
        assert sums["all_correct"] == correct
        if k == "open":
            continue
        for quantity in ("exact", "anls"):
            d = [
                [
                    q["scores"]["open"][quantity] - q["scores"][k][quantity]
                    for q in p["questions"]
                ]
                for p in ledger
            ]
            delta = summary["differences"][k][quantity]
            assert (delta["gains"], delta["losses"]) == (
                sum(z > 0 for page in d for z in page),
                sum(z < 0 for page in d for z in page),
            )
            ratio([sum(x) for x in d], n, indices, delta)
    for rival, bounds in summary["disagreements"].items():
        for name, value in bounds.items():
            assert value == sum(
                q["changes"][rival][name] for p in ledger for q in p["questions"]
            )
    if costs is not None:
        for name in ("full1280", "full2560"):
            for charge in ("ratio", "ratio_with_scan"):

                def time(p, arm):
                    return p["times"][arm] + (
                        p["scan"] if charge == "ratio_with_scan" else 0
                    )

                source = [time(p, name) for p in ledger]
                trial = [time(p, "open") for p in ledger]
                r = costs[charge][name]
                ratio(source, trial, indices, r)
                assert r["faster_pages"] == sum(
                    a > b for a, b in zip(source, trial, strict=True)
                )


def records(rows, release, old, references):
    read = 0
    stale = 0
    for i, (p, data) in enumerate(zip(rows, release, strict=True)):
        assert i == p["page"] == data["index"]
        group = p["questions"]
        assert len(group) == p["n"] == data["n"]
        for arm, meta in data["arms"].items():
            total = meta["open_s"] + sum(v["seconds"] for v in meta["replies"])
            agreement(
                total + (data["close_s"] if arm == "open" else 0), p["times"][arm]
            )
        agreement(data["scan_s"], p["scan"])
        originals = data["arms"]["open"]["replies"]
        for j, trial in enumerate(data["isolation"]):
            stale += trial["output"] != originals[j - 1]["output"]
        for j, q in enumerate(group):
            earlier = old[q["i"]]
            assert p["rgb"] == earlier["rgb"]
            current = {k: g["replies"][j] for k, g in data["arms"].items()}
            assert all(
                x["i"] == q["i"] and x["id"] == q["id"] for x in current.values()
            )
            assert q["id"] == earlier["id"] and q["n"] == p["n"] and q["j"] == j
            actual = {"open": current["open"]["output"]}
            for arm in ("full1280", "full2560"):
                actual[arm] = earlier["arms"][arm]["output"]
                if i < 64:
                    actual["fresh_" + arm] = current[arm]["output"]
            assert set(actual) == set(q["scores"])
            for arm, r in actual.items():
                expected = recount.compare(r["record"], references[q["id"]])
                assert q["scores"][arm] == expected
                read += 1
            for key, d in q["changes"].items():
                if key.startswith("repeat_fresh_"):
                    a, b = actual[key[7:]], actual[key[13:]]
                else:
                    a, b = actual["open"], actual[key]

                def path(z):
                    return (
                        z["marks"],
                        z["record"]["boundaries"],
                        z["record"]["feedback"],
                    )

                altered = path(a) != path(b)
                same = a["packet"] == b["packet"]
                assert d == dict(
                    record=a != b,
                    trajectory=altered,
                    stop=a["record"]["stop"] != b["record"]["stop"],
                    wording=a["record"]["text"] != b["record"]["text"],
                    display=not same,
                    same_display_other_path=altered and same,
                )
    return read, stale


def main(result):
    import pyarrow.parquet as pq

    t = s.begin("recount")
    meta, binding = s.load("result", result)
    test, _ = s.load("verified", meta["verified"])
    previous, _ = s.load("answers", test["answers"])
    material, _ = s.output(previous)
    c.check(s.RESULT, meta["grades"])
    with gzip.open(s.RESULT, "rt", encoding="utf8") as f:
        marks = [json.loads(v) for v in f]
    assert len(marks) == len(material) == 500
    base = bench.check("verified", s.PREVIOUS)
    older = bench.check("emit", base["emit"])
    file = bench.FILES[0]
    old = list(c.consume(bench.LOCATION / file, older["files"][file]))
    assert len(old) == 2801
    refs = {}
    for f in validation.shards():
        for v in pq.read_table(
            f, columns=["questionId", "answers"], use_threads=False
        ).to_pylist():
            refs[str(v["questionId"])] = v["answers"]
    assert len(refs) == 2801
    count, misses = records(marks, material, old, refs)
    assert (
        count == 9199 and test["isolation_errors"] == misses == meta["isolation_errors"]
    )
    check(marks, meta["overall"], s.PATHS)
    check(
        marks[:64],
        meta["timed"]["quality"],
        (*s.PATHS, "fresh_full1280", "fresh_full2560"),
        meta["timed"]["cost"],
    )
    gates = meta["overall"]["differences"]
    ratios = meta["timed"]["cost"]["ratio"]
    flags = dict(
        isolated=not misses,
        low=gates["full1280"]["anls"]["interval"][0] > 0,
        high=gates["full2560"]["anls"]["interval"][0] > -5e-3,
        faster_full=ratios["full2560"]["interval"][0] > 1,
        faster_reduced=ratios["full1280"]["interval"][0] > 1,
    )
    assert meta["gates"] == flags and meta["recommend"] == all(flags.values())
    binding.update(c.pins([s.R / "recount.py", fields.R / "recount.py"]))
    s.publish(
        "recount",
        t,
        binding,
        result=result,
        questions=len(refs),
        pages=len(marks),
        score_comparisons=count,
        isolated=misses == 0,
        paired_intervals=16,
        gates=flags,
        recommend=all(flags.values()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
