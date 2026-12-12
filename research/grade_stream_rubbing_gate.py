"""Score both rubbing series and the original and additional negative controls."""

from collections import Counter, defaultdict
import math
import sys
from time import perf_counter

from research.stream_exam_kit import load_rows
from research.emit_stream_rubbing_gate import load, FREEZE, SCORES, PANELS, bindings
from research.train_stream_rubbing_gate import OUT, LOG
from research.stream_rubbings import cpu, receipt, verify, write, sha

REPORT = OUT / "checked.json"
POSITIVES = ("heji", "huadong")
NEGATIVES = ("control", "transfer")


def closed(pin):
    rec = verify(FREEZE, pin)
    if rec["code"] != bindings() or rec["counts"] != PANELS:
        raise ValueError("changed scoring code or roster")
    gate, train = load(rec["fit"])
    learned = verify(LOG, train["train"])
    scores = list(load_rows(SCORES, rec["rows"]))
    panels = defaultdict(list)
    for row in scores:
        values = panels[row["panel"]]
        if (
            row["ordinal"] != len(values)
            or not math.isfinite(row["score"])
            or row["decision"] != (row["score"] >= gate.minimum)
        ):
            raise ValueError("score inconsistency")
        values.append(row)
    if {k: len(v) for k, v in panels.items()} != PANELS:
        raise ValueError("partial")
    return panels, learned


def report(rows, panel):
    n = len(rows)
    if not n:
        raise ValueError("empty panel")
    labels = Counter(r["role"] for r in rows)
    selected = Counter(r["role"] for r in rows if r["decision"])
    a = sum(selected.values())
    return dict(
        n=n,
        unique=len({r["signature"] for r in rows}),
        selected=a,
        rate=a / n,
        role={k: [selected[k], labels[k]] for k in labels},
        false_tablets=selected["tablet"]
        if panel == "control"
        else selected["new"]
        if panel == "transfer"
        else 0,
        seconds=sum(r["seconds"] for r in rows),
    )


def check(held, learned):
    known = {r["signature"] for r in learned}
    previous = {}
    counts = {}
    for key, roster in held.items():
        ss = [r["signature"] for r in roster]
        overlaps = {k: len(set(ss) & v) for k, v in previous.items()}
        original = report(roster, key)
        omitted = sum(s in known for s in ss)
        retained = [r for r in roster if r["signature"] not in known]
        if omitted and key != "transfer":
            raise ValueError("primary leakage: " + key)
        if key in NEGATIVES and any(overlaps[p] for p in POSITIVES):
            raise ValueError("same picture on both sides")
        active = report(retained, key)
        passed = (
            active["rate"] >= 0.9
            if key in POSITIVES
            else (active["rate"] <= 0.01 and active["false_tablets"] <= 1)
        )
        counts[key] = dict(
            original=original, learned=omitted, active=active, overlaps=overlaps, passed=passed
        )
        previous[key] = set(ss)
    return counts


def run(pin):
    start = perf_counter()
    group = cpu()
    if REPORT.exists():
        raise FileExistsError("kept scores")
    counts = check(*closed(pin))
    passed = all(g["passed"] for g in counts.values())
    write(
        REPORT,
        dict(
            freeze=pin,
            panels=counts,
            material_only=passed,
            code=sha(__file__),
            cost=receipt(group, start),
        ),
    )
    print(sha(REPORT), passed, {k: v["active"]["role"] for k, v in counts.items()})


if __name__ == "__main__":
    run(*sys.argv[1:])
