"""Original visual criteria for the same prompts, including every failed response."""

from collections import Counter
import sys
from time import perf_counter
from research.glyph_law import retention as score, retained as earlier, inputs as src
from research.glyph_law.retention import old, exam, TASK, read_sheets, grades, path
from research.glyph_law.retained import TARGETS
from research.glyph_law.student import engine, emit
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, write, sha

PUBLIC = engine.PUBLIC / TASK
ARMS = (*earlier.ARMS, *emit.VISUAL)
CODE = (*score.CODE, "research/glyph_law/retained.py", "research/glyph_law/student/retention.py")


def assess(pin, arm):
    t = perf_counter()
    cg = src.bounds(8, False)
    dest = PUBLIC / (arm + "-reading.json")
    if dest.exists() or arm not in emit.VISUAL:
        raise ValueError("Need a new, registered reading")
    registry, reports = emit.check(TASK, pin)
    source = old.plan.Sources()
    frozen = old.pen.visual.Interpreter.load(read(src.PUBLIC.parent / "fit.json")["replay"])
    metadata = {}
    signatures = {}
    for suite in old.plan.SUITES:
        signal = reports[arm]["outputs"][suite]["file"]
        events = Counter()
        records = read_sheets(arm, suite, signal, registry, source, frozen, events)
        signatures[suite] = save_rows(path(arm, suite), records)
        assert events["rows"] == len(registry[suite])
        metadata[suite] = dict(events)
        print(suite, events["rows"], round(perf_counter() - t, 2), flush=True)
    ledgers = {k: save_rows(path(arm, k + "-grades"), v) for k, v in grades(arm, signatures).items()}
    cost = src.receipt(cg, t)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        dest,
        dict(
            freeze=pin,
            arm=arm,
            readings=signatures,
            events=metadata,
            ledgers=ledgers,
            code={k: sha(k) for k in CODE},
            cost=cost,
        ),
    )
    print("terminal", sha(dest), arm, flush=True)


def aggregate(conditions):
    table = {}
    if set(conditions) != set(ARMS) or not all(
        set(conditions[a]) == set(conditions["address"]) for a in ARMS
    ):
        raise ValueError("Different task coverage")
    for tag, example in conditions["address"].items():
        key = (
            "main"
            if tag.startswith("books/")
            else ("ended_chrf" if tag.startswith("translate/") else "exact")
        )
        vals = {}
        numbers = {}
        units = [r[1] for r in example]
        for arm in ARMS:
            rows = conditions[arm][tag]
            for base, got in zip(example, rows, strict=True):
                if got[:2] != base[:2] or set(got[2]) != set(base[2]):
                    raise ValueError("Mismatched question", arm, tag)
            values = Counter()
            for r in rows:
                values.update(r[2])
            numbers[arm] = dict(values)
            vals[arm] = [float(r[2][key]) for r in rows]
        intervals = {k: exam.interval(units, vals[k], vals["address"]) for k in ARMS[1:]}
        table[tag] = dict(
            n=len(units),
            clusters=len(set(units)),
            criterion=key,
            sums=numbers,
            vs_address=intervals,
            vs_shared={name: exam.interval(units, vals[name], vals["shared"]) for name in emit.VISUAL},
        )
    return table


def load_new(arm, pin, freeze):
    report = PUBLIC / (arm + "-reading.json")
    if sha(report) != pin:
        raise ValueError("Wrong sequence of independent receipts")
    a = read(report)
    assert a["freeze"] == freeze and a["arm"] == arm and a["code"] == {k: sha(k) for k in CODE}
    assert set(a["readings"]) == set(emit.suites(TASK))
    for k, v in a["readings"].items():
        assert sha(score.path(arm, k)) == v
    entries = {k: list(load_rows(score.path(arm, k + "-grades"), v)) for k, v in a["ledgers"].items()}
    assert {k: len(v) for k, v in entries.items()} == TARGETS
    return earlier.series(entries)


def preservation(stats, required):
    checks = {}
    for arm in emit.VISUAL:
        tests = {}
        for tag in required:
            current = stats[tag]
            k = current["criterion"]
            table = current["sums"]
            for other in ("address", "shared"):
                gap = table[arm][k] - table[other][k]
                tests[tag + "_vs_" + other] = 50 * gap >= -current["n"]
        checks[arm] = dict(conditions=tests, passed=all(tests.values()))
    return checks


def collect(freeze, old_pin, *pins):
    t = perf_counter()
    cg = src.bounds(8, False)
    dest = PUBLIC / "result.json"
    if dest.exists():
        raise FileExistsError(dest)
    emit.check(TASK, freeze)
    assert old_pin == sha(earlier.RESULT)
    prior = read(earlier.RESULT)
    assert prior["code"] == sha(earlier.__file__)
    assert prior["freeze"] == read(emit.sealed(TASK))["prior"]
    assert tuple(prior["readbacks"]) == earlier.ARMS
    releases = dict(zip(emit.VISUAL, pins, strict=True))
    rows = {a: earlier.load(a, s, prior["freeze"]) for a, s in prior["readbacks"].items()}
    rows.update({a: load_new(a, s, freeze) for a, s in releases.items()})
    stats = aggregate(rows)
    assert set(stats) == set(prior["statistics"])
    for tag, x in prior["statistics"].items():
        current = stats[tag]
        assert all(x[k] == current[k] for k in ("n", "clusters", "criterion"))
        for arm in earlier.ARMS:
            assert x["sums"][arm] == current["sums"][arm]
            if arm != "address":
                assert x["vs_address"][arm] == current["vs_address"][arm]
    assert earlier.gates(prior["statistics"]) == prior["decisions"]
    required = list(prior["decisions"]["shared"]["conditions"])
    assert len(required) == 14
    checks = preservation(stats, required)
    cost = src.receipt(cg, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        dest,
        dict(
            freeze=freeze,
            prior=old_pin,
            code=sha(__file__),
            readbacks=releases,
            statistics=stats,
            decisions=checks,
            seed=exam.SEED,
            trials=exam.TRIALS,
            cost=cost,
        ),
    )
    print("terminal", sha(dest), checks["guided"]["passed"], flush=True)


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {"read": assess, "collect": collect}[cmd](*args)
