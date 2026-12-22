"""Report all sealed replies. No examples or case data leave private storage."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import sys

from . import access, statistics as stats, metrics as m, study as s
from .study import c

CODE = ("result.py", "metrics.py", "statistics.py", "access.py")


def destination(root, doc):
    return root.W / (doc["fixed"] + "-" + doc["field"] + "-grades.jsonl.gz")


def identity(g):
    return dict(
        script=g["script"],
        reference=g["reference"],
        results={
            k: {w: r[w] for w in ("clc", "undefined", "predictions", "exit")}
            for k, r in g["arms"].items()
        },
    )


def validate(official, table):
    errors = []
    for k, v in official["arms"].items():
        totals = table["totals"][k]
        if v["undefined"]:
            assert v["clc"] is None and v["undefined"] == totals["counts"]["undefined"]
        else:
            assert not v["exit"]
            errors.append(abs(v["clc"] - totals["mean"]["clc"]))
    err = max(errors, default=0.0)
    if err > 1e-11:
        raise ArithmeticError("Release metric differs from the publisher's executable")
    return err


def compare(old, new):
    for k in access.FROZEN:
        for category in access.LANGUAGES:
            if old[category]["totals"][k] != new[category]["totals"]["original_" + k]:
                raise ValueError("Unchanged control moved")


def grades(root, who, rows):
    out = destination(root, who)
    with TemporaryDirectory(dir=root.W) as temp:
        path = Path(temp) / "scores"
        pin = c.rows(path, rows)
        if out.exists():
            c.check(out, pin)
        else:
            os.link(path, out)
    return pin


def main(which, fixed, field, baseline=None):
    root, arms, _ = access.config(which)
    start = root.begin("result")
    one = which == "field"
    if one != bool(baseline):
        raise ValueError("Baseline comparison")
    previous = None
    if one:
        previous, b = s.read("result", baseline)
        assert (previous["fixed"], previous["field"]) == (fixed, field)
    cases, gt, systems, dense, links = access.pin(fixed, field, one)
    if one:
        links.update(b)
    bindings = links | c.pins([s.R / x for x in CODE])
    sizes = access.sizes(systems, dense, one)
    c.verify(bindings)
    if not __debug__:
        raise ValueError("Verification requires Python assertions")
    for record, correct in zip(cases, gt, strict=True):
        record["grade"] = m.grade(record, correct)
    tables = {}
    for tag in access.LANGUAGES:
        tables[tag] = stats.compare(cases, which, tag)
        print("scores", tag, tables[tag]["n"], tables[tag]["photos"], flush=True)
    if one:
        compare(previous["tables"], tables)
    suite = m.evaluate(gt, cases, arms)
    delta = validate(suite, tables["all"])
    decision = stats.gates(tables, sizes, which)
    who = dict(which=which, fixed=fixed, field=field, baseline=baseline)
    print("gates", json.dumps(decision), flush=True)
    grade_pin = grades(root, who, cases)
    root.publish(
        "result",
        start,
        bindings,
        **who,
        grades=grade_pin,
        tables=tables,
        official=suite,
        parameters=sizes,
        gates=decision,
        max_published_diff=delta,
        field_text_credit="The question, blank and foreign question columns measure pointing on their own. Their spelling and joint columns charge the unchanged 8B writer."
        if one
        else None,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
