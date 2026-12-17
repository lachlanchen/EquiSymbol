"""Whole-family comparisons of complete visual answers. Keep misses in every rate."""

from __future__ import annotations

from collections import Counter, defaultdict
from time import perf_counter
import sys
import numpy as np

from research.stream_exam_kit import load_rows
from research.stream_legend import sha, write
from . import source as d, articles as art, produce as gen, grade

OUT = d.OUT / "result.json"
DRAWS = 10000
SEEDS = {"dev": 617250, "test": 617251, "dictionary": 617252, "earlier": 617253}
A, B, C = gen.RUNS


def table(rows, fn):
    return dict(sorted(Counter(fn(r) for r in rows).items()))


def count(rows, arm, keys):
    return {k: int(sum(r["grades"][arm][k] for r in rows)) for k in keys}


def frequency(rows, key, arms):
    return dict(
        n=len(rows),
        families=len({r["family"] for r in rows}),
        success={a: count(rows, a, [key])[key] for a in arms},
    )


def cluster(rows):
    result = {}
    ids = []
    for v in rows:
        ids.append(result.setdefault(v["family"], len(result)))
    return np.asarray(ids), len(result)


def compare(rows, key, arms, seed):
    """Question-weighted rates, family-clustered resampling, common draws."""
    ids, n = cluster(rows)
    assert len(rows) > 0 and n >= 1 and arms[0] == A
    hits = np.array([[int(r["grades"][arm][key]) for arm in arms] for r in rows])
    base = hits[:, 0:1]
    diff = base - hits[:, 1:]
    k = len(arms) - 1
    by_group = np.zeros((n, k + 1), dtype=np.int64)
    np.add.at(by_group, ids, np.column_stack((np.ones(len(ids), int), diff)))
    sampled = np.empty((DRAWS, k))
    rng = np.random.Generator(np.random.PCG64(seed))
    for j in range(0, DRAWS, 200):
        draw = rng.integers(n, size=(min(200, DRAWS - j), n))
        stats = by_group[draw].sum(1)
        sampled[j : j + len(draw)] = stats[:, 1:] / stats[:, :1]
    intervals = np.quantile(sampled, [0.025, 0.975], axis=0)
    both = {}
    for j, name in enumerate(arms[1:]):
        delta = diff[:, j]
        both[name] = dict(
            gains=int((delta > 0).sum()),
            losses=int((delta < 0).sum()),
            difference=float(delta.mean()),
            interval=intervals[:, j].tolist(),
        )
    return both


def ordinary(data):
    assert len(data) == 2048 and len({r["family"] for r in data}) == 1033
    res = frequency(data, "exact", gen.RUNS)
    for r in data:
        assert not any(r["grades"][a]["exact"] and not r["coverage"]["expressible"] for a in gen.RUNS)
    layers = {}
    for k in ("question", "raw", "new_family"):
        layers[k] = [
            frequency([r for r in data if r["overlap"][k] == b], "exact", gen.RUNS)
            for b in (False, True)
        ]
    possible = [r for r in data if r["coverage"]["expressible"]]
    tasks = {
        k: frequency([r for r in data if r["task"] == k], "exact", gen.RUNS)
        for k in sorted({r["task"] for r in data})
    }
    # Record sources even in small strata. These sets overlap.
    books = {
        k: frequency([r for r in data if k in r["books"]], "exact", gen.RUNS)
        for k in sorted({u for r in data for u in r["books"]})
    }
    counts = Counter(
        k
        for r in data
        for k in (
            ["absent"]
            if r["coverage"]["missing"]
            else ["length_or_cap"]
            if not r["coverage"]["expressible"]
            else ["supported"]
        )
    )
    return dict(
        **res,
        comparisons=compare(data, "exact", gen.RUNS, SEEDS["dictionary"]),
        coverage=dict(counts),
        supported=frequency(possible, "exact", gen.RUNS),
        missing_marks=sum(r["coverage"]["missing"] for r in data),
        marks=sum(r["characters"] for r in data),
        max_finite_pieces=max((r["coverage"]["minimum"] or 0 for r in data), default=None),
        tasks=tasks,
        sources=books,
        exposure=layers,
        ended={a: table(data, lambda r: r["grades"][a]["stop"]) for a in gen.RUNS},
        before_stop={a: count(data, a, ["pixels"])["pixels"] for a in gen.RUNS},
    )


def pictures(rows, previous=False):
    """Four question types for each family, without conditioning on a correct lookup."""
    arms = (*gen.RUNS, "guided" if previous else "full")
    key = "main" if previous else "strict"
    idx, n = cluster(rows)
    assert np.array_equal(np.bincount(idx), np.full(n, 4))
    assert all(
        np.bincount(
            idx[[r["language"] == lang and r["reverse"] == swap for r in rows]], minlength=n
        ).tolist()
        == [1] * n
        for lang in grade.PROBES
        for swap in (True, False)
    )
    common = [
        "entry",
        "name",
        "tone",
        "valid",
        "ended",
        "two",
        "first",
        "second",
        "reversed",
        "pictures",
        "language",
        "literal",
        "main",
        "cited",
        "statement",
        "numbered_statement",
        "full_statement",
        "grounded",
        "construction",
    ]
    attributes = {}
    complete = {}
    for arm in arms:
        extended = common if arm == "guided" else common + ["ordered", "initial", "strict"]
        attributes[arm] = count(rows, arm, extended)
        vals = [int(r["grades"][arm][key]) for r in rows]
        hist = np.bincount(np.bincount(idx, vals).astype(int), minlength=5)
        assert len(hist) == 5 and int(hist.sum()) == n
        complete[arm] = hist.tolist()
    extra = {}
    seed = SEEDS["earlier"] if previous else SEEDS[rows[0]["split"]]
    for lang in grade.PROBES:
        selected = [r for r in rows if r["language"] == lang]
        extra[lang] = frequency(selected, key, arms)
        both = {}
        for arm in arms:
            by = Counter(r["family"] for r in selected if r["grades"][arm][key])
            both[arm] = sum(v == 2 for v in by.values())
        extra[lang]["both_orders"] = both
        extra[lang]["comparisons"] = compare(selected, key, arms, seed)
    strata = {}
    if not previous:
        for name in ("training_titles", "training_groups", "new_pictures"):
            strata[name] = {
                str(val): frequency([r for r in rows if r[name] == val], key, arms)
                for val in sorted({r[name] for r in rows})
            }
    return dict(
        **frequency(rows, key, arms),
        measure=key,
        attributes=attributes,
        by_language=extra,
        complete_out_of_four=complete,
        exposure=strata,
        comparisons=compare(rows, key, arms, seed),
    )


def qualify(broad, new):
    all_views = [x for split in new.values() for x in split.values()]
    assert len(all_views) == 4 and set(new) == {"dev", "test"}
    enough = all(x["families"] >= 24 for x in all_views)
    percent = all(5 * x["success"][A] >= 4 * x["n"] for x in all_views)
    against = all(x["comparisons"]["full"]["interval"][0] > -0.05 for x in all_views)
    positive = broad["comparisons"][B]["interval"][0] > 0
    acceptable = all(x["intact"]["comparisons"][B]["interval"][0] > -0.03 for x in new.values())
    return dict(
        sample=enough,
        absolute=percent,
        relative_full=against,
        dictionary_advantage=positive,
        relative_first=acceptable,
        practical_parity=enough and percent and against,
        grouping_advantage=enough and positive and acceptable,
    )


def summarize(records):
    buckets = defaultdict(list)
    other = defaultdict(list)
    broad = []
    for r in records:
        if r["kind"] == "new":
            buckets[r["split"], r["layout"]].append(r)
        elif r["kind"] == "earlier":
            other[r["layout"]].append(r)
        else:
            assert r["kind"] == "dictionary"
            broad.append(r)
    new = {}
    for name, n in (("dev", 37), ("test", 91)):
        new[name] = {}
        pair = []
        for layout in ("intact", "substitute"):
            rows = buckets[name, layout]
            assert len(rows) == 4 * n
            new[name][layout] = pictures(rows)
            pair.append(rows)
        for x, y in zip(*pair, strict=True):
            assert (x["question"], x["number"]) == (y["question"], y["number"])
    assert list(sorted(other)) == ["given", "opened"] and all(len(v) == 1024 for v in other.values())
    ab = ordinary(broad)
    past = {layout: pictures(block, True) for layout, block in other.items()}
    assert past["given"]["success"]["guided"] == 477 and past["opened"]["success"]["guided"] == 417
    assert past["opened"]["attributes"][A]["entry"] == 864
    retrieval = {}
    for arm in gen.RUNS:
        losses = gains = 0
        for x, y in zip(other["given"], other["opened"], strict=True):
            assert x["number"] == y["number"] and x["question"] == y["question"]
            good = x["grades"][arm]["main"]
            via = y["grades"][arm]["main"]
            losses += int(good and not via)
            gains += int(via and not good)
        retrieval[arm] = dict(gains=gains, losses=losses)
    return dict(
        questions=ab, illustrations=new, shelf=past, opening_changes=retrieval, decision=qualify(ab, new)
    )


def main(pin):
    cg = art.cpu()
    t = perf_counter()
    if OUT.exists():
        raise FileExistsError(OUT)
    verified = grade.verify(pin)
    rows = list(load_rows(grade.TABLE, verified["ledger"]))
    assert len(rows) == 5120
    result = summarize(rows)
    cost = gen.receipt_for_seal(cg, t)
    write(OUT, dict(source=pin, code=sha(__file__), draws=DRAWS, seeds=SEEDS, cost=cost, **result))
    print("terminal", result["decision"], result["questions"]["success"], sha(OUT), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
