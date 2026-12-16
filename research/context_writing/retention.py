"""Original visual criteria for the same prompts, including every failed response."""

from collections import Counter
import sys
from time import perf_counter
from research.glyph_law import retention as score, retained as earlier, inputs as src
from research.glyph_law.retention import old, exam, TASK, read_sheets, grades, path
from research.glyph_law.retained import TARGETS
from research.glyph_law.student import retention as prior
from . import replies as emit
from .engine import ARMS as NEW
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, write, sha

PUBLIC = emit.PUBLIC / TASK
ARMS = emit.ARMS
CODE = (
    "research/context_writing/retention.py",
    *score.CODE,
    "research/glyph_law/retained.py",
    "research/glyph_law/student/retention.py",
)


def assess(pin, arm):
    t = perf_counter()
    cg = src.bounds(8, False)
    dest = PUBLIC / (arm + "-reading.json")
    if dest.exists() or arm not in NEW:
        raise ValueError("Need a new, registered reading")
    record, reports = emit.close(pin)
    registry = emit.prompts(TASK, record["binding"])
    source = old.plan.Sources()
    frozen = old.pen.visual.Interpreter.load(read(src.PUBLIC.parent / "fit.json")["replay"])
    metadata = {}
    signatures = {}
    for suite in old.plan.SUITES:
        signal = reports[arm]["tasks"][TASK][suite]["file"]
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
        set(conditions[a]) == set(conditions["guided"]) for a in ARMS
    ):
        raise ValueError("Different task coverage")
    for tag, example in conditions["guided"].items():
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
        intervals = {k: exam.interval(units, vals[k], vals["guided"]) for k in ARMS[1:]}
        table[tag] = dict(
            n=len(units),
            clusters=len(set(units)),
            criterion=key,
            sums=numbers,
            vs_guided=intervals,
            vs_shape=exam.interval(units, vals["context"], vals["shape"]),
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


def gates(table, required):
    tests = {}
    for arm in NEW:
        check = {}
        for key in required:
            d = table[key]
            measure = d["criterion"]
            assert measure in ("main", "exact")
            counts = d["sums"]
            change = counts[arm][measure] - counts["guided"][measure]
            check[key] = bool(50 * change >= -d["n"])
        tests[arm] = dict(conditions=check, passes=all(check.values()))
    return tests


def collect(freeze, before, *digests):
    t = perf_counter()
    cg = src.bounds(8, False)
    out = PUBLIC / "result.json"
    if out.exists():
        raise FileExistsError("Preserve first result")
    bundle, _ = emit.close(freeze)
    original = prior.PUBLIC / "result.json"
    if sha(original) != before:
        raise ValueError("Need the authenticated historical comparison")
    history = read(original)
    previous = bundle["original"][TASK]
    assert history["code"] == sha(prior.__file__) and history["freeze"] == previous
    old_pin = history["readbacks"]["guided"]
    control = prior.load_new("guided", old_pin, previous)
    records = dict(zip(NEW, digests, strict=True))
    data = {"guided": control, **{k: load_new(k, v, freeze) for k, v in records.items()}}
    table = aggregate(data)
    assert set(table) == set(history["statistics"])
    for k, d in table.items():
        a = history["statistics"][k]
        assert all(d[p] == a[p] for p in ("criterion", "n", "clusters"))
        assert d["sums"]["guided"] == a["sums"]["guided"]
    assert sha(earlier.RESULT) == history["prior"]
    required = list(read(earlier.RESULT)["decisions"]["shared"]["conditions"])
    assert len(required) == 14
    tests = gates(table, required)
    cost = src.receipt(cg, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        out,
        dict(
            source=freeze,
            original=before,
            readbacks=records,
            code=sha(__file__),
            statistics=table,
            decision=tests,
            seed=exam.SEED,
            trials=exam.TRIALS,
            cost=cost,
        ),
    )
    print("terminal", sha(out), flush=True)


if __name__ == "__main__":
    {"read": assess, "collect": collect}[sys.argv[1]](*sys.argv[2:])
