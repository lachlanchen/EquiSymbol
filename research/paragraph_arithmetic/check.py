"""Replay the release metric and paragraph resampling from emitted strips."""

from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
import runpy
import sys

import numpy as np

from . import study as s, occurrence
from .study import c


def interval(rows, first, second):
    # An independently implemented weighted resample of per-question scores.
    cells = defaultdict(lambda: np.zeros(3, "f8"))
    for r in rows:
        cells[r["key"]] += np.array(
            [r[first]["em"] - r[second]["em"], r[first]["f1"] - r[second]["f1"], 1],
            dtype="f8",
        )
    frame = np.stack(list(cells.values()))
    stream = np.random.Generator(np.random.PCG64(30270170))
    series = []
    for j in range(50):
        draw = stream.integers(len(frame), size=(200, len(frame)))
        histogram = np.vstack([np.bincount(i, minlength=len(frame)) for i in draw])
        totals = histogram @ frame
        series.append(totals[:, :2] / totals[:, 2:])
    lo, hi = np.quantile(np.vstack(series), [0.025, 0.975], axis=0)
    return np.vstack((frame[:, :2].sum(0) / len(rows), lo, hi))


def groups(name, rows, pictures):
    if name == "all":
        return rows
    if name == "absent":
        return [r for r in rows if r["absent"]]
    if name == "remainder":
        return [r for r in rows if not r["absent"]]
    if name == "number":
        return [r for r in rows if r["type"] == "number"]
    if name == "pictures":
        return [rows[i["i"]] for i in pictures]
    raise KeyError(name)


def main(pin):
    clock, b = s.begin(
        "verification",
        s.path("result"),
        s.path("freeze"),
        s.R / "check.py",
        s.R / "course.py",
        s.R / "occurrence.py",
    )
    result = s.read("result", pin)
    assert result["verified"]
    frozen = s.read("freeze", result["freeze"])
    assert frozen["verified"]
    data = s.read("panel", frozen["panel"])
    pictures = list(s.rows(data, "dev/pictures.gz"))
    rows = list(s.rows(result, "assessments.gz"))
    evaluate = runpy.run_path(
        str(c.check(s.W / "evaluator.orig", s.METRIC)), run_name="_drop_replay"
    )["evaluate_json"]
    original = occurrence.annotated()
    tags = [(t["key"], t["id"]) for t in rows]
    assert tags == [
        (k, x["query_id"]) for k, v in original.items() for x in v["qa_pairs"]
    ]
    maximum = 0.0
    repeats = {}
    for arm in ("places", "order"):
        index = s.read("read-" + arm, frozen["outputs"][arm])
        predicted = {k: {} for k in ("ordinary", "masked", "single")}
        for i, record in enumerate(s.rows(index, "read-" + arm + "/typed.gz")):
            assert rows[i]["id"] == record["id"]
            for route, mapping in predicted.items():
                raw = record["answers"][route]["output"]
                x = raw["text"]
                key = arm if route == "ordinary" else arm + "_" + route
                assert raw["packet"] == rows[i][key]["packet"]
                if x is not None:
                    mapping[record["id"]] = x
        for route, reply in predicted.items():
            key = arm if route == "ordinary" else arm + "_" + route
            with redirect_stdout(StringIO()):
                em, f1 = evaluate(original, reply)
            repeats[key] = dict(em=float(em), f1=float(f1), graded=len(rows))
            ref = result["scores"]["all"][key]
            maximum = max(
                maximum, abs(float(em) - ref["em"]), abs(float(f1) - ref["f1"])
            )
    n = 0
    for k, estimates in result["contrasts"].items():
        subset = groups(k, rows, pictures)
        for ab, expected in estimates.items():
            a, h = ab.split("-")
            assert expected["n"] == len(subset)
            actual = interval(subset, a, h)
            maximum = max(
                maximum,
                float(abs(actual - np.array([expected["em"], expected["f1"]]).T).max()),
            )
            n += 2
    assert maximum < 1.0e-10
    winner = (
        "order" if result["contrasts"]["all"]["order-places"]["em"][1] > 0 else "places"
    )
    checks = [
        repeats[winner]["em"] > 0.4,
        result["scores"]["pictures"][winner + "_pictured"]["em"] > 0.3,
        result["contrasts"]["pictures"][winner + "_pictured-" + winner + "_displaced"][
            "em"
        ][1]
        > 0,
        result["contrasts"]["all"][winner + "-" + winner + "_masked"]["em"][1] > 0,
        len(groups("absent", rows, pictures)) >= 100
        and result["scores"]["absent"][winner]["em"] >= 0.25,
    ]
    assert winner == result["decision"]["selected"]
    assert all(checks) == result["decision"]["calculator"]
    s.finish(
        "verification",
        clock,
        b,
        result=pin,
        verified=True,
        n=len(rows),
        original_evaluator=repeats,
        intervals=n,
        largest_error=maximum,
        calculator=all(checks),
        selected=winner,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
