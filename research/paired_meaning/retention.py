"""Preserve all fourteen task criteria and their complete response rosters."""

from collections import Counter
from time import perf_counter
import sys

from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows, save_rows
from research.tied_writing import retention as prior
from research.glyph_law.retention import TASK, read_sheets, grades, path, old, exam
from research.glyph_law.retained import series, TARGETS
from . import capture as c
from .capture import ARMS, OLD, NEW

PUBLIC = c.data.HERE / "retention.json"


def all_files(a):
    return [path(a, k) for k in (*old.plan.SUITES, *(x + "-grades" for x in TARGETS))]


def controls(b):
    tag = read(c.e.BASE_DECISION)["assessments"]["retention"]
    report = c.original.earlier.report(prior.PUBLIC, tag, prior.__file__)
    assert report["freeze"] == b["earlier"]
    other, _, _, required = prior.controls(b["old"])
    assert len(set(required)) == 14 and required == report["required"]
    return (
        dict(shared=other["shared"], tied=prior.load(report)),
        report["statistics"],
        required,
    )


def assess(b, cards):
    registry = c.groups(TASK, b)
    source = old.plan.Sources()
    frozen = old.pen.visual.Interpreter.load(
        read(c.src.PUBLIC.parent / "fit.json")["replay"]
    )
    results = {}
    for a in NEW:
        signatures = {}
        notes = {}
        for suite in old.plan.SUITES:
            signal = cards[a]["tasks"][TASK]["outputs"][suite]["file"]
            count = Counter()
            entries = read_sheets(a, suite, signal, registry, source, frozen, count)
            signatures[suite] = save_rows(path(a, suite), entries)
            assert count["rows"] == len(registry[suite])
            notes[suite] = dict(count)
            print("read", a, suite, count["rows"], flush=True)
        ledgers = {
            k: save_rows(path(a, k + "-grades"), v)
            for k, v in grades(a, signatures).items()
        }
        results[a] = dict(readings=signatures, ledgers=ledgers, events=notes)
    return results


def aggregate(all_data, parent, required):
    if set(all_data) != set(ARMS) or any(
        set(rows) != set(parent) for rows in all_data.values()
    ):
        raise ValueError("Missing arm or task")
    stats = {}
    decisions = {a: {b: {} for b in OLD} for a in NEW}
    if len(set(required)) != 14 or not set(required) <= set(parent):
        raise ValueError("Need all predeclared measures")
    for tag, info in parent.items():
        key = info["criterion"]
        source = all_data["tied"][tag]
        units = [r[1] for r in source]
        n = len(units)
        assert n == info["n"] and len(set(units)) == info["clusters"] and n
        sums = {}
        direct = {}
        for arm, entries in all_data.items():
            count = Counter()
            vals = []
            for x, y in zip(source, entries[tag], strict=True):
                if x[:2] != y[:2] or set(x[2]) != set(y[2]):
                    raise ValueError("Different question, family or available grades")
                count.update(y[2])
                vals.append(float(y[2][key]))
            sums[arm] = dict(count)
            direct[arm] = vals
        for b in OLD:
            assert sums[b] == info["sums"][b]
        comparisons = {}
        for i, a in enumerate(NEW, len(OLD)):
            for b in ARMS[:i]:
                diff = sums[a][key] - sums[b][key]
                comparisons[a + "/" + b] = dict(
                    change=diff,
                    rate=diff / n,
                    interval=exam.interval(units, direct[a], direct[b]),
                )
                if b in OLD and tag in required:
                    assert key in ("exact", "main")
                    decisions[a][b][tag] = bool(50 * diff >= -n)
        stats[tag] = dict(
            criterion=key, n=n, clusters=len(set(units)), sums=sums, paired=comparisons
        )
    tests = {
        a: {b: dict(conditions=v, passes=all(v.values())) for b, v in d.items()}
        for a, d in decisions.items()
    }
    assert all(len(tests[a][b]["conditions"]) == 14 for a in NEW for b in OLD)
    return dict(statistics=stats, required=required, decision=tests)


def recount(b, results):
    control, parent, required = controls(b)
    if tuple(results) != NEW:
        raise ValueError("Three new writers required")
    for a, record in results.items():
        assert set(record["readings"]) == set(old.plan.SUITES)
        for k, h in record["readings"].items():
            assert sha(path(a, k)) == h
        records = {
            k: list(load_rows(path(a, k + "-grades"), v))
            for k, v in record["ledgers"].items()
        }
        assert {k: len(v) for k, v in records.items()} == TARGETS
        control[a] = series(records)
    return aggregate(control, parent, required)


def sources():
    return {k: sha(k) for k in prior.past.CODE}


def main(pin):
    start = perf_counter()
    owner = c.src.bounds(8, False)
    if PUBLIC.exists() or any(f.exists() for k in NEW for f in all_files(k)):
        raise FileExistsError("Preserve first grades")
    b, cards = c.closed(pin)
    results = assess(b, cards)
    tab = recount(b, results)
    cost = c.src.receipt(owner, start)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        PUBLIC,
        dict(
            freeze=pin,
            previous=sha(prior.PUBLIC),
            records=results,
            **tab,
            seed=exam.SEED,
            trials=exam.TRIALS,
            code=sha(__file__),
            original_code=sources(),
            cost=cost,
        ),
    )
    print(
        "terminal",
        sha(PUBLIC),
        {
            a: {b: sum(v["conditions"].values()) for b, v in d.items()}
            for a, d in tab["decision"].items()
        },
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
