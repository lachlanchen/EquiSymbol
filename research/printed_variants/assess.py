"""Compare frozen outputs. Never rewrite a returned answer."""

from collections import Counter
from pathlib import Path
from itertools import product
import os
import string
import sys
import unicodedata
import numpy as np
from research.checked_answers import study as s, assess as a
from research.visual_dialogue import common as c
from research.ink_prediction.tenths import consensus
from equisymbol.visual_dialogue.checked_answers import vote

A = c.BASE / "printed-variants"
W = c.HOME / "printed-variants"
R = Path("research/printed_variants")
PLAN = "d87c940c910fda8d2ee5d4b54ab6f44d7aa35ea99b656cc9ed46c8b624095441"
SEED = 1200433
LEVELS = ("visible", "text", "nfc", "edges", "spaces", "letters")
P, T = s.VIEWS
ORDER = ("original", "ink", "answer")
PAIRS = {k: (k, k) for k in s.ALL} | {"mixed": ("ink", "original")}
CONTROL = (LEVELS[0], LEVELS[-1], "typed")
CELL = tuple(product(s.VIEWS, s.ALL))
LABEL = (*LEVELS, "typed", *PAIRS)
FLAT = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)
LEDGER = W / "decisions.jsonl.gz"


def start(name):
    t = c.start()
    if int(c.cost(t)["memory.max"]) > 5 << 30 or os.getenv(
        "CUDA_VISIBLE_DEVICES", ""
    ) not in ("", "-1"):
        raise ValueError("Use one CPU and 5 GiB")
    c.check(A / "protocol.md", PLAN)
    W.mkdir(parents=True, mode=0o700, exist_ok=True)
    if (A / (name + ".json")).exists():
        raise FileExistsError(name)
    return t


def keys(reply):
    k = vote(reply)
    if k is None:
        return (None,) * 6
    text = reply["text"]
    nfc = unicodedata.normalize("NFC", text)
    spaces = " ".join(nfc.split())
    return k, text, nfc, nfc.strip(), spaces, spaces.translate(FLAT)


def majority(items):
    result = [k for k, n in Counter(items).items() if k is not None and n >= 2]
    assert len(result) <= 1
    return result[0] if result else None


def choose(replies):
    # Commit one existing address on first agreement. No labels enter selection.
    values = {k: keys(q) for k, q in replies.items()}
    typed = (T, "original")
    selected = {"typed": typed if values[typed][0] is not None else None}
    groups = {}
    take = None
    first = None
    for level, name in enumerate(LEVELS):
        by = {k: vector[level] for k, vector in values.items()}
        targets = {majority(by[v, m] for m in s.ARMS) for v in s.VIEWS}
        goal = next(iter(targets)) if len(targets) == 1 else None
        candidates = [k for k in a.CELLS if goal is not None and by[k] == goal]
        if take is not None:
            assert take in candidates
        elif candidates:
            first = name
            order = a.CELLS if level == 0 else tuple((T, m) for m in ORDER)
            take = next(k for k in order if k in candidates)
        selected[name] = take
        groups[name] = candidates
    for key, (left, right) in PAIRS.items():
        pair = ((P, left), (T, right))
        x, y = (values[k][-1] for k in pair)
        groups[key] = pair if y and x == y else ()
        selected[key] = pair[1] if groups[key] else None
    return selected, groups, first


def grade(sample, control):
    src, records = sample
    sel, groups, first = choose(records)
    assert src["row"] == control["row"] and src["photo"] == control["photo"]
    assert a.clean(sel["visible"]) == control["selected"]["crossed"]
    all_scores = {(v, m): consensus(src["scores"][m][v]) for v, m in CELL}
    points = {k: all_scores[t] if t is not None else -1 for k, t in sel.items()}
    assert points["visible"] == control["credit"]["crossed"]
    assert points["typed"] == control["credit"]["typed_original"]
    costs = {k: len(q["feedback"]) for k, q in records.items()}
    return dict(
        row=src["row"],
        photo=src["photo"],
        first=first,
        selected={k: a.clean(t) for k, t in sel.items()},
        credit=points,
        conflict={
            k: len({all_scores[t] for t in group}) > 1 for k, group in groups.items()
        },
        actions={k: costs[P, left] + costs[T, r] for k, (left, r) in PAIRS.items()}
        | dict(
            typed=costs[T, "original"],
            full=control["all_actions"],
            early=control["actions"],
        ),
        short_calls=len(control["calls"]),
    )


def contrasts(x):
    extra = [
        x[..., LABEL.index(k), :] - x[..., LABEL.index(j), :]
        for k in PAIRS
        for j in CONTROL
    ]
    return np.concatenate([x, np.stack(extra, axis=-2)], axis=-2)


def estimate(rows):
    arr = np.stack(
        [a.components(np.array([r["credit"][k] for r in rows])) for k in LABEL], axis=1
    )
    raw = arr.sum(axis=0)
    photos = {}
    index = [photos.setdefault(r["photo"], len(photos)) for r in rows]
    n = len(photos)
    groups = np.zeros((n, *arr.shape[1:]), np.int64)
    np.add.at(groups, index, arr)
    assert np.array_equal(groups.sum(axis=0), raw)
    rng = np.random.default_rng(SEED)
    samples = []
    data = groups.reshape(n, -1).astype(np.float64)
    for m in range(0, s.DRAWS, 50):
        idx = rng.integers(n, size=(min(50, s.DRAWS - m), n))
        totals = (
            np.stack([np.bincount(g, minlength=n) for g in idx]).astype(np.float64)
            @ data
        )
        samples.append(contrasts(a.evaluate(totals.reshape(-1, *raw.shape))))
    names = list(LABEL) + [k + "-" + j for k in PAIRS for j in CONTROL]
    stats = a.interval(
        names, contrasts(a.evaluate(raw)), np.concatenate(samples, axis=0)
    )
    totals = {
        k: dict(zip(("n", "issued", "tenths", "zero", "full"), t.tolist()))
        for k, t in zip(LABEL, raw, strict=True)
    }
    return totals, stats, n


def advance(rows):
    def layer(k):
        val = [r["credit"]["letters"] for r in rows if r["first"] == k]
        return dict(n=len(val), zero=val.count(0), full=val.count(10), tenths=sum(val))

    return {k: layer(k) for k in LEVELS}


def main(seal, grade_pin, recount, earlier, check):
    t = start("result")
    saved = c.read(s.A / "result.json", earlier)
    verification = c.read(s.A / "recount.json", check)
    c.verify(verification["bindings"])
    assert verification["bindings"][str(s.A / "result.json")] == earlier
    samples, bindings = s.source(seal, grade_pin, recount)
    old = c.consume(s.W / "rows.jsonl.gz", saved["ledger"])
    rows = [grade(rec, item) for rec, item in zip(samples, old, strict=True)]
    totals, stats, n = estimate(rows)
    assert (
        len(rows) == 5000
        and n == 3166
        and totals["visible"] == saved["totals"]["crossed"]
    )
    assert totals["typed"] == saved["totals"]["typed_original"]
    rule = stats["original"]
    conditions = {
        "coverage": rule["coverage"]["mean"] >= 0.5,
        "zero": rule["answered_zero"]["upper"] < 0.05,
    }
    conditions.update(
        {k: stats["original-" + k]["value"]["lower"] > 0 for k in CONTROL}
    )
    calls = {
        "full": 6 * len(rows),
        "early": sum(r["short_calls"] for r in rows),
        "typed": len(rows),
    }
    calls.update({k: 2 * len(rows) for k in PAIRS})
    conflict = {k: sum(r["conflict"][k] for r in rows) for k in rows[0]["conflict"]}
    paid = {k: sum(r["actions"][k] for r in rows) for k in calls}
    assert (
        paid["full"] == saved["diagnostics"]["full_actions"]
        and paid["early"] == saved["diagnostics"]["actions"]
    )
    path = c.rows(LEDGER, rows)
    bindings.update(
        c.pins(
            [
                s.A / "result.json",
                s.A / "recount.json",
                R / "assess.py",
                R / "__init__.py",
                A / "protocol.md",
                s.R / "assess.py",
                s.photo.R / "tenths.py",
            ]
        )
    )
    c.verify(bindings)
    report = dict(
        n=len(rows),
        photos=n,
        metrics=stats,
        totals=totals,
        increment=advance(rows),
        conflict=conflict,
        conditions=conditions,
        passed=all(conditions.values()),
        calls=calls,
        actions=paid,
        seed=SEED,
        draws=s.DRAWS,
        ledger=path,
        bindings=bindings,
        cost=c.cost(t),
    )
    print(c.save(A / "result.json", report), report["passed"])


if __name__ == "__main__":
    main(*sys.argv[1:])
