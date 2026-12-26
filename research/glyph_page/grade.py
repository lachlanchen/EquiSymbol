"""Paired whole-page scoring on the previously closed reading panel."""

from collections import defaultdict
from itertools import combinations
import sys
import numpy as np

from research.visual_dialogue import grade as prior, common as c
from . import study as s, write, seal

SEED = 1200361
B = 10000
VIEWS = write.VIEWS


def authenticated(pin):
    record = s.read("sealed", pin)
    assert record["passed"] and record["cases"] == 2560
    output = s.read("write", record["write"])
    assert record["source"] == output["source"]
    replies = seal.claims(output)
    assert (
        seal.totals(replies) == record["stops"]
        and write.digest(replies) == record["answers"]
    )
    return record, replies


def compare(t, u, draws):
    d = t.astype(float) - u
    lo, hi = np.percentile(d[draws].mean(axis=1), (2.5, 97.5))
    return dict(
        change=float(d.mean()),
        gains=int((d > 0).sum()),
        losses=int((d < 0).sum()),
        low=float(lo),
        high=float(hi),
    )


def groups(rows):
    out = defaultdict(list)
    for row in rows:
        out[row["task"]].append(row)
        if row["task"] == "reading":
            out["reading/" + row["language"]].append(row)
    return out


def summarize(rows):
    families = defaultdict(list)
    for row in rows:
        families[row["family"]].append(row)
    assert all(sorted(r["slot"] for r in pair) == [0, 1] for pair in families.values())
    n = len(families)
    scores = {}
    totals = {}
    for v in VIEWS:
        scores[v] = np.array(
            [all(r[v]["exact"] for r in pair) for pair in families.values()]
        )
        totals[v] = dict(
            both=int(scores[v].sum()),
            exact=sum(r[v]["exact"] for r in rows),
            stopped=sum(r[v]["clean"] for r in rows),
            caps=sum(r[v]["stop"] == "cap" for r in rows),
            different=sum(r[v]["output"] != r["complete"]["output"] for r in rows),
        )
    orders = [
        ("words", "complete"),
        ("words", "remainder"),
        ("words", "strip"),
        ("complete", "remainder"),
        ("complete", "strip"),
        ("remainder", "strip"),
    ]
    assert len({frozenset(p) for p in orders}) == len(list(combinations(VIEWS, 2)))
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = rng.integers(n, size=(B, n))
    delta = {a + "-" + b: compare(scores[a], scores[b], draws) for a, b in orders}
    return dict(
        families=n,
        requests=2 * n,
        counts=totals,
        deltas=delta,
        sufficient=delta["words-complete"]["low"] > -0.05
        and delta["words-remainder"]["low"] > 0.0,
        placement=delta["words-strip"]["low"] > 0.0,
    )


def decision(summary):
    return {
        name: all(summary[t][name] for t in prior.PAIRED)
        for name in ("sufficient", "placement")
    }


def main(pin):
    t = s.begin("result")
    sealed, replies = authenticated(pin)
    roster, _, truth = prior.open_panel(s.HISTORY)
    bindings = sealed["bindings"] | s.bind(
        s.path("sealed"), s.R / "grade.py", prior.CODE, c.E / "freeze.json"
    )
    rows = []
    for item, answer in zip(roster, truth, strict=True):
        if item["task"] not in prior.PAIRED:
            continue
        row = {k: item[k] for k in ("id", "family", "slot", "task", "language")}
        assert row["id"] == answer["id"]
        for v in VIEWS:
            row[v] = prior.rate(replies[v][item["id"]], item, answer["answers"])
        rows.append(row)
    assert len(rows) == 640 and set(r["id"] for r in rows) == set(replies["complete"])
    summary = {k: summarize(values) for k, values in groups(rows).items()}
    assert summary["reading"]["families"] == 256 and summary["book"]["families"] == 64
    ledger = c.rows(s.GRADES, rows)
    s.publish(
        "result",
        t,
        bindings,
        sealed=pin,
        ledger=ledger,
        estimates=summary,
        decision=decision(summary),
        seed=SEED,
        draws=B,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
