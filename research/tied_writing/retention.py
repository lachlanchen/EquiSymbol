"""Assess the same retention questions with both large and small controls."""

from collections import Counter
import sys
from time import perf_counter
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows, save_rows
from research.context_writing import retention as past
from research.context_writing.retention import earlier, path, old, exam, TASK, TARGETS
from . import capture as c
from research.folded_writing import retention as prior_arms
from .capture import NEW, e, src

PUBLIC = e.PUBLIC / "retention.json"
ARMS = (*prior_arms.ARMS, NEW)


def controls(b):
    summary = c.earlier.report(c.first.PUBLIC, b["decision"], c.first.__file__)
    record = c.earlier.report(
        prior_arms.PUBLIC, summary["assessments"]["retention"], prior_arms.__file__
    )
    assert record["freeze"] == b["before"] and record["previous"] == sha(past.PUBLIC / "result.json")
    result, _, large, tests = prior_arms.controls(read(c.first.c.FREEZE)["binding"])
    result["folded"] = prior_arms.load(record)
    assert tests == record["required"]
    return result, record["statistics"], large, tests


def new_responses(card, b):
    registry = c.groups(TASK, b)
    source = old.plan.Sources()
    frozen = old.pen.visual.Interpreter.load(read(src.PUBLIC.parent / "fit.json")["replay"])
    readings = {}
    events = {}
    for suite in old.plan.SUITES:
        signal = card["tasks"][TASK]["outputs"][suite]["file"]
        tally = Counter()
        sheets = past.read_sheets(NEW, suite, signal, registry, source, frozen, tally)
        readings[suite] = save_rows(path(NEW, suite), sheets)
        assert tally["rows"] == len(registry[suite])
        events[suite] = dict(tally)
        print(suite, tally["rows"], flush=True)
    marks = {k: save_rows(path(NEW, k + "-grades"), v) for k, v in past.grades(NEW, readings).items()}
    return dict(readings=readings, ledgers=marks, events=events)


def load(record):
    assert set(record["readings"]) == set(old.plan.SUITES)
    for k, v in record["readings"].items():
        assert sha(path(NEW, k)) == v
    data = {k: list(load_rows(path(NEW, k + "-grades"), v)) for k, v in record["ledgers"].items()}
    assert {k: len(v) for k, v in data.items()} == TARGETS
    return earlier.series(data)


def aggregate(data, small, large):
    if (
        set(data) != set(ARMS)
        or set(small) != set(large)
        or any(set(data[k]) != set(small) for k in data)
    ):
        raise ValueError("Incomplete task or model roster")
    result = {}
    for tag, old_results in small.items():
        x = data["guided"][tag]
        info = {k: old_results[k] for k in ("n", "clusters", "criterion")}
        assert all(large[tag][k] == v for k, v in info.items())
        measure = info["criterion"]
        unit = [r[1] for r in x]
        assert info["n"] == len(x) and info["clusters"] == len(set(unit))
        totals = {}
        values = {}
        for k in ARMS:
            out = Counter()
            rows = data[k][tag]
            for base, item in zip(x, rows, strict=True):
                if base[:2] != item[:2] or set(base[2]) != set(item[2]):
                    raise ValueError("Wrong question, family or measures")
                out.update(item[2])
            totals[k] = dict(out)
            values[k] = [float(r[2][measure]) for r in rows]
        for control in (small, large):
            for k, v in control[tag]["sums"].items():
                if k in totals:
                    assert totals[k] == v
        paired = {k: exam.interval(unit, values[NEW], values[k]) for k in ARMS[:-1]}
        result[tag] = dict(**info, sums=totals, paired=paired)
    return result


def judge(stats, required):
    tests = {}
    for k in ARMS[:-1]:
        terms = {}
        for tag in required:
            block = stats[tag]
            key = block["criterion"]
            assert key in ("exact", "main")
            sums = block["sums"]
            change = sums[NEW][key] - sums[k][key]
            terms[tag] = bool(50 * change >= -block["n"])
        tests[k] = dict(conditions=terms, passes=all(terms.values()))
    return tests


def main(pin):
    start = perf_counter()
    root = src.bounds(8, False)
    if PUBLIC.exists() or any(
        path(NEW, k).exists() for k in (*old.plan.SUITES, *(q + "-grades" for q in TARGETS))
    ):
        raise FileExistsError("Preserve first response")
    b, cards = c.closed(pin)
    result, small, large, tests = controls(b)
    record = new_responses(cards[NEW], b)
    result[NEW] = load(record)
    table = aggregate(result, small, large)
    decision = judge(table, tests)
    cost = src.receipt(root, start)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        PUBLIC,
        dict(
            freeze=pin,
            previous=sha(prior_arms.PUBLIC),
            **record,
            statistics=table,
            required=tests,
            decision=decision,
            seed=exam.SEED,
            trials=exam.TRIALS,
            code=sha(__file__),
            original_code={k: sha(k) for k in past.CODE},
            cost=cost,
        ),
    )
    print("terminal", sha(PUBLIC), {k: v["passes"] for k, v in decision.items()}, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
