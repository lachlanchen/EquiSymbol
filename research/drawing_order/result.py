"""Matched family comparisons, with images kept paired under each layout."""

from collections import Counter, defaultdict
import sys
from time import perf_counter

import numpy as np
from research.glyph_composition import result as old
from research.stream_legend import write, sha
from research.stream_exam_kit import load_rows
from . import sources as s, train as t, interpret as a, emit as e

OUT = s.PUBLIC / "decision.json"
LAYOUT = ("intact", "substitute")
SEEDS = dict(intact=617351, substitute=617352)
NAMES = (*t.ARMS, "combined")
CONTRASTS = tuple((x, "combined") for x in t.ARMS) + tuple(
    ("plan", x) for x in ("rehearse", "optical", "bag")
)
DRAWS = 10000


def contrast(y, ids, seed, ordered=False):
    """Per-question estimate if ids repeat, clustered by family. Stratify the primary family measure."""
    n = int(ids.max()) + 1
    assert n > 0 and ids.min() == 0
    statistics = np.zeros((n, y.shape[1] + 1), np.int64)
    np.add.at(statistics, ids, np.column_stack((y, np.ones(len(y), np.int64))))
    assert statistics[:, -1].min() > 0
    groups = (37, 91) if ordered else (n,)
    assert sum(groups) == n
    means = np.empty((DRAWS, y.shape[1]))
    rng = np.random.Generator(np.random.PCG64(seed))
    for j in range(0, DRAWS, 200):
        pooled = 0
        start = 0
        for size in groups:
            draw = rng.integers(start, start + size, size=(min(200, DRAWS - j), size))
            pooled = pooled + statistics[draw].sum(1)
            start += size
        means[j : j + len(pooled)] = pooled[:, :-1] / pooled[:, [-1]]
    return means


def compare(rows, key, arms, pairs, seed, complete=False):
    ids, n = old.cluster(rows)
    values = np.array([[int(r["grades"][k][key]) for k in arms] for r in rows], np.int8)
    if complete:
        assert n == 128 and (np.bincount(ids) == 4).all()
        assert all(r["split"] == ("dev" if i < 37 else "test") for r, i in zip(rows, ids, strict=True))
        matrix = np.zeros((n, len(arms)), np.int8)
        np.add.at(matrix, ids, values)
        values = (matrix == 4).astype(np.int8)
        ids = np.arange(n)
    columns = np.column_stack(
        [values[:, arms.index(k)] - values[:, arms.index(ref)] for k, ref in pairs]
    )
    rates = contrast(columns, ids, seed, complete)
    out = {}
    for u, (k, ref) in enumerate(pairs):
        i = arms.index(k)
        j = arms.index(ref)
        delta = values[:, i] - values[:, j]
        out[k + "-" + ref] = dict(
            gains=int((delta > 0).sum()),
            losses=int((delta < 0).sum()),
            difference=float(delta.mean()),
            interval=np.quantile(rates[:, u], [0.025, 0.975]).tolist(),
        )
    return dict(
        seed=seed,
        n=len(values),
        families=n,
        totals=dict(zip(arms, values.sum(0).tolist(), strict=True)),
        contrasts=out,
    )


def hits(rows, arms, primary="strict"):
    idx, n = old.cluster(rows)
    assert np.array_equal(np.bincount(idx), np.full(n, 4))
    assert all(
        len({(r["language"], r["reverse"]) for r in rows if r["family"] == group}) == 4
        for group in {r["family"] for r in rows}
    )
    v = (
        "name",
        "tone",
        "entry",
        "valid",
        "ended",
        "two",
        "first",
        "second",
        "reversed",
        "pictures",
        "main",
        "statement",
        "numbered_statement",
        "full_statement",
        "grounded",
    )
    output = {}
    for arm in arms:
        additional = ("initial", "ordered", "strict") if arm != "guided" else ()
        tally = np.bincount(idx, [r["grades"][arm][primary] for r in rows]).astype(int)
        hist = np.bincount(tally, minlength=5)
        output[arm] = dict(fields=old.count(rows, arm, (*v, *additional)), histogram=hist.tolist())
        output[arm]["languages"] = {}
        for lang in ("en", "zh"):
            selected = [r for r in rows if r["language"] == lang]
            pairs = Counter(r["family"] for r in selected if r["grades"][arm][primary])
            output[arm]["languages"][lang] = dict(
                n=len(selected),
                both=int(sum(i == 2 for i in pairs.values())),
                **old.count(selected, arm, (*v, *additional)),
            )
    return output


def illustrated(queries):
    out = {}
    comparisons = (*CONTRASTS, *[(arm, "full") for arm in t.ARMS])
    for reworded in (False, True):
        cells = {}
        for layout in LAYOUT:
            rows = queries[reworded, layout]
            assert len(rows) == 512
            col = {"primary": compare(rows, "strict", e.NEW, comparisons, SEEDS[layout], True)}
            for split, n in (("dev", 37), ("test", 91)):
                selected = [r for r in rows if r["split"] == split]
                assert len(selected) == 4 * n
                seed = SEEDS[layout] if reworded else old.SEEDS[split]
                col[split] = dict(
                    **compare(selected, "strict", e.NEW, comparisons, seed), counts=hits(selected, e.NEW)
                )
            cells[layout] = col
        out["rewritten" if reworded else "original"] = cells
    for r, u, v, w in zip(*(queries[i, k] for i in (False, True) for k in LAYOUT), strict=True):
        assert r["question"] == u["question"] and v["question"] == w["question"]
        assert (
            r["question"] != v["question"]
            and r["article"] == v["article"]
            and u["article"] == w["article"]
        )
        assert (
            len(
                {
                    (row["number"], row["language"], row["split"], row["family"], row["reverse"])
                    for row in (r, u, v, w)
                }
            )
            == 1
        )
    return out


def credit(q, dictionary, earlier):
    primary = [q["rewritten"][k]["primary"]["contrasts"] for k in LAYOUT]
    distinct = {
        k: all(r["plan-" + k]["interval"][0] > 0 for r in primary)
        for k in ("rehearse", "bag", "optical")
    }
    every = [panel[k][split] for panel in q.values() for k in LAYOUT for split in ("dev", "test")]
    assert len(every) == 8
    gates = {}
    for arm in t.ARMS:
        c = dict(
            absolute=all(5 * row["totals"][arm] >= 4 * row["n"] for row in every),
            larger=all(row["contrasts"][arm + "-full"]["interval"][0] > -0.05 for row in every),
            dictionary=dictionary["contrasts"][arm + "-combined"]["interval"][0] >= -0.02,
            opened=earlier["opened"]["contrasts"][arm + "-guided"]["interval"][0] > 0,
        )
        gates[arm] = dict(**c, passed=all(c.values()))
    return dict(
        predictive=distinct["rehearse"],
        order=distinct["bag"],
        equidistance=distinct["optical"],
        eligibility=gates,
        choice=next((k for k in t.ARMS if gates[k]["passed"]), None),
    )


def evaluate(records):
    pages = defaultdict(list)
    dictionary = []
    earlier = defaultdict(list)
    for i, r in enumerate(records):
        assert r["reworded"] == (i < 1024)
        if r["kind"] == "new":
            pages[r["reworded"], r["layout"]].append(r)
        elif r["kind"] == "dictionary":
            dictionary.append(r)
        else:
            assert r["kind"] == "earlier"
            earlier[r["layout"]].append(r)
    assert i + 1 == 6144 and len(dictionary) == 2048 and set(earlier) == {"opened", "given"}
    q = illustrated(pages)
    d = compare(dictionary, "exact", NAMES, CONTRASTS, old.SEEDS["dictionary"])
    assert d["families"] == 1033 and d["totals"]["combined"] == 1906
    profiles = {
        k: old.frequency([r for r in dictionary if k in r["books"]], "exact", NAMES)
        for k in sorted({k for r in dictionary for k in r["books"]})
    }
    past = {}
    for layout, rows in earlier.items():
        assert len(rows) == 1024
        arms = (*NAMES, "guided")
        view = compare(
            rows, "main", arms, (*CONTRASTS, *[(k, "guided") for k in t.ARMS]), old.SEEDS["earlier"]
        )
        past[layout] = dict(**view, counts=hits(rows, arms, "main"))
    assert past["opened"]["totals"]["guided"] == 417 and past["given"]["totals"]["guided"] == 477
    return dict(pictures=q, dictionary=d, books=profiles, earlier=past, decision=credit(q, d, past))


def run(pin):
    root = s.bounds(8, False)
    start = perf_counter()
    if OUT.exists():
        raise FileExistsError(OUT)
    r = a.verify(pin)
    joint = load_rows(a.TABLE, r["ledger"])
    m = evaluate(joint)
    write(
        OUT,
        dict(
            readings=pin,
            ledger=r["ledger"],
            draws=DRAWS,
            code=sha(s.CODE / "result.py"),
            **m,
            cost=e.g.receipt_for_seal(root, start),
        ),
    )
    print(m["decision"], sha(OUT), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
