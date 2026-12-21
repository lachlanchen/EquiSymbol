"""Apply the crossed rule in source order, then join each decision to its original credit."""

from collections import Counter
from itertools import product
import sys
import numpy as np

from equisymbol.visual_dialogue.checked_answers import decide, vote
from research.visual_dialogue import common as c
from . import study as s

CELLS = tuple(product(s.VIEWS, s.ARMS))
SHIFT = tuple(f"flip_{k}" for k in s.ARMS)
POOL = "pooled"
MIX = "mean_flips"
CONTROL = (POOL, MIX, "photograph_ink", "typed_original", *s.VIEWS)
EXTRA = ("shuffle_crossed",)
STATS = (
    "coverage",
    "credit",
    "answered_credit",
    "answered_zero",
    "answered_full",
    "value",
    "equal_cost",
)


def clean(cell):
    return "-".join(cell) if cell is not None else None


def threshold(table, cells, k):
    counts = Counter(table[c] for c in cells if table[c] is not None)
    assert k * 2 > len(cells)
    return next((c for c in cells if counts[table[c]] >= k), None)


def select(row):
    credit, records = row

    def reader(view, arm):
        return records[view, arm]

    early = decide(reader)
    full = decide(reader, full=True)
    swapped = decide(reader, settings=("shuffle", *s.ARMS[1:]))
    assert full.selected == early.selected and len(full.calls) == 6
    keys = {k: vote(m) for k, m in records.items()}

    def pick(cells, k):
        return threshold(keys, tuple(cells), k)

    selected = {
        "crossed": early.selected,
        "shuffle_crossed": swapped.selected,
        POOL: pick(CELLS, 4),
        "unanimous": pick(CELLS, 6),
        **{v + "_" + m: pick([(v, m)], 1) for v, m in records},
        **{v: pick([(v, m) for m in s.ARMS], 2) for v in s.VIEWS},
        "both_ink": pick([("photograph", "ink"), ("typed", "ink")], 2),
        "ink_original": pick([("photograph", "ink"), ("typed", "original")], 2),
        "original_ink": pick([("photograph", "original"), ("typed", "ink")], 2),
    }
    for j, col in enumerate(s.ARMS):
        other = decide(
            lambda view, name: reader(
                s.VIEWS[1 - s.VIEWS.index(view)] if name == col else view, name
            )
        )
        selected[SHIFT[j]] = pick(CELLS, 4) if other.selected is not None else None
        if other.selected is not None:
            v, a = other.selected
            assert (
                keys[selected[SHIFT[j]]]
                == keys[s.VIEWS[1 - s.VIEWS.index(v)] if a == col else v, a]
            )
    winners = {}
    direct = {}
    for (v, m), key in keys.items():
        record = credit["scores"][m][v]
        assert record["usable"] == (key is not None)
        tenths = round(record["primary"] * 10)
        assert 0 <= tenths <= 10 and abs(record["primary"] * 10 - tenths) < 1e-7
        direct[v, m] = tenths
        if key is not None:
            assert winners.setdefault(key, tenths) == tenths
    if early.selected is not None:
        assert keys[early.selected] == keys[selected[POOL]]
    a = selected[POOL]
    counts = (
        [sum(keys[v, m] == keys[a] for m in s.ARMS) for v in s.VIEWS]
        if a is not None
        else []
    )
    assert bool(counts and min(counts) >= 2) == bool(early.selected)
    short = tuple(len(records[cell]["feedback"]) for cell in early.calls)
    return dict(
        row=credit["row"],
        photo=credit["photo"],
        calls=list(map(clean, early.calls)),
        actions=sum(short),
        all_actions=sum(len(records[k]["feedback"]) for k in CELLS),
        split=counts,
        selected={k: clean(v) for k, v in selected.items()},
        credit={k: direct[v] if v is not None else -1 for k, v in selected.items()},
    )


def components(tenths):
    # All additive primitives are integers. The row is one question.
    ok = tenths >= 0
    return np.column_stack(
        [
            np.ones(len(tenths), dtype=np.int64),
            ok,
            tenths.clip(min=0),
            tenths == 0,
            tenths == 10,
        ]
    )


def evaluate(x):
    # dimensions ..., rule, primitive
    n, issued, points, zeros, perfect = np.moveaxis(x, -1, 0)
    if np.any(issued == 0):
        raise ArithmeticError("Undefined conditional denominator")
    credit = points / 10
    return np.stack(
        [
            issued / n,
            credit / n,
            credit / issued,
            zeros / issued,
            perfect / issued,
            (5 * credit - 4 * issued) / n,
            (2 * credit - issued) / n,
        ],
        axis=-1,
    )


def expand(values, keys):
    vals = [values[..., j, :] for j in range(len(keys))]
    vals.append(np.stack([vals[keys.index(k)] for k in SHIFT], axis=-2).mean(axis=-2))
    idx = keys + [MIX]
    for k in (*CONTROL, *EXTRA):
        vals.append(vals[keys.index("crossed")] - vals[idx.index(k)])
    return np.stack(vals, axis=-2)


def interval(labels, point, draws):
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return {
        key: {
            m: dict(
                mean=float(point[i, j]), lower=float(lo[i, j]), upper=float(hi[i, j])
            )
            for j, m in enumerate(STATS)
        }
        for i, key in enumerate(labels)
    }


def summarize(rows):
    keys = sorted(rows[0]["credit"])
    table = np.column_stack([[r["credit"][k] for r in rows] for k in keys])
    photos = {img: i for i, img in enumerate(dict.fromkeys(r["photo"] for r in rows))}
    data = np.stack([components(t) for t in table.T], axis=1)
    n = len(photos)
    chunks = np.zeros((n, *data.shape[1:]), np.float64)
    np.add.at(chunks, [photos[r["photo"]] for r in rows], data)
    total = data.sum(axis=0)
    assert np.array_equal(total, chunks.sum(axis=0))
    labels = keys + [MIX] + ["crossed-" + k for k in (*CONTROL, *EXTRA)]
    point = expand(evaluate(total), keys)
    gen = np.random.Generator(np.random.PCG64(s.SEED))
    draws = []
    for start in range(0, s.DRAWS, 64):
        m = min(64, s.DRAWS - start)
        groups = gen.integers(0, n, size=(m, n))
        wts = np.stack([np.bincount(t, minlength=n) for t in groups]).astype(np.float64)
        draws.append(
            expand(
                evaluate((wts @ chunks.reshape(n, -1)).reshape(m, len(keys), -1)), keys
            )
        )
    bands = interval(labels, point, np.concatenate(draws, axis=0))
    raw = {
        k: dict(zip(("n", "issued", "tenths", "zero", "full"), t.tolist()))
        for k, t in zip(keys, total, strict=True)
    }
    gates = dict(
        coverage=bands["crossed"]["coverage"]["mean"] >= 0.5,
        zero=bands["crossed"]["answered_zero"]["upper"] < 0.05,
        **{k: bands["crossed-" + k]["value"]["lower"] > 0 for k in (*CONTROL, *EXTRA)},
    )
    return dict(
        questions=len(rows),
        photos=n,
        totals=raw,
        metrics=bands,
        gates=gates,
        recommend=all(gates[k] for k in ("coverage", "zero", *CONTROL)),
        grouping=all(gates.values()),
    )


def diagnostics(rows):
    all_wrong = sum(r["credit"]["unanimous"] == 0 for r in rows)
    rejected = [
        r["credit"][POOL]
        for r in rows
        if r["credit"][POOL] >= 0 and r["credit"]["crossed"] < 0
    ]
    x = sum(8 - a for a in rejected)

    def value(t):
        return 0 if t < 0 else t - 8

    assert x == sum(
        value(r["credit"]["crossed"]) - value(r["credit"][POOL]) for r in rows
    )
    return dict(
        actions=sum(r["actions"] for r in rows),
        full_actions=sum(r["all_actions"] for r in rows),
        calls=sum(len(r["calls"]) for r in rows),
        full_calls=6 * len(rows),
        frequency=Counter(len(r["calls"]) for r in rows),
        removed=dict(
            n=len(rejected),
            tenths=sum(rejected),
            zero=rejected.count(0),
            full=rejected.count(10),
            value_gain=x / (2 * len(rows)),
        ),
        six_wrong=all_wrong,
        six_wrong_by_policy={
            k: sum(r["credit"]["unanimous"] == 0 and r["credit"][k] == 0 for r in rows)
            for k in rows[0]["credit"]
        },
        counts=Counter(str(tuple(r["split"])) for r in rows),
    )


def main(seal, grade, recount):
    tick = s.start("result")
    data, bound = s.source(seal, grade, recount)
    rows = [select(d) for d in data]
    report = summarize(rows)
    analysis = diagnostics(rows)
    bound.update(c.pins([s.R / "assess.py"]))
    ledger = c.rows(s.W / "rows.jsonl.gz", rows)
    s.write(
        "result",
        tick,
        bound,
        ledger=ledger,
        seed=s.SEED,
        draws=s.DRAWS,
        evidence=dict(seal=seal, grade=grade, recount=recount),
        diagnostics=analysis,
        **report,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
