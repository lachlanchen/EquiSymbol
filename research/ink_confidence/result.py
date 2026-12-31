"""Held validation. Keep every proposed glyph and attach credit after the freeze."""

from __future__ import annotations

from collections import defaultdict
import sys
import numpy as np
from research.one_field import warm
from research.stream_exam_kit import load_rows
from research.page_memory import grade as g
from equisymbol import ink_confidence as ic
from . import study as s, score

SEED = 20270102
DRAWS = 10_000
METHODS = ("mass", "site", "ink")
TIMED = s.LOCAL / "accounting.gz"


def interval(value, draws, denominator):
    point = None if not denominator else float(value / denominator)
    draws = np.asarray(draws)
    present = np.isfinite(draws)
    bounds = (
        np.quantile(draws[present], [0.025, 0.975]).tolist()
        if present.any()
        else [None, None]
    )
    return dict(mean=point, ci=bounds, undefined_draws=int((~present).sum()))


def reduce(keys, columns, ratios, draws=DRAWS):
    # Sorted blocks of questions from the same document are drawn together.
    groups, inverse = np.unique(keys, return_inverse=True)
    names = list(columns)
    p = {name: i for i, name in enumerate(names)}
    x = np.stack(
        [
            np.bincount(inverse, column, minlength=len(groups))
            for column in columns.values()
        ],
        axis=1,
    )
    assert x.shape == (len(groups), len(names)) and np.isfinite(x).all()
    rng = np.random.Generator(np.random.PCG64(SEED))
    samples = []
    for first in range(0, draws, 250):
        idx = rng.integers(0, len(groups), size=(min(draws - first, 250), len(groups)))
        weights = np.zeros((len(idx), len(groups)), dtype=np.float64)
        np.add.at(weights, (np.arange(len(idx))[:, None], idx), 1.0)
        samples.append(weights @ x)
    boot = np.concatenate(samples)
    total = x.sum(axis=0)
    results = {}
    for name, (lhs, rhs) in ratios.items():
        a, d = p[lhs], p[rhs]
        values = np.full(draws, np.nan)
        np.divide(boot[:, a], boot[:, d], out=values, where=boot[:, d] != 0)
        results[name] = interval(total[a], values, total[d])
    return results


def eligible(r):
    return r["status"] == "ok" and r["camera"] == "scan" and r["stop"] == "interval"


def selection(rows, draws=DRAWS):
    n = len(rows)
    keys = [r["document"] for r in rows]
    y = np.asarray([r["exact"] for r in rows], dtype=np.float64)
    use = np.asarray([eligible(r) for r in rows])
    assert y.shape == (n,) and set(y) <= {0.0, 1.0}
    scores = {k: np.asarray([r["values"][k] for r in rows]) for k in METHODS}
    assert all(
        ((0 <= v) & (v <= 1)).all() and not v[~use].any() for v in scores.values()
    )
    columns = {"requests": np.ones(n), "eligible": use.astype(float)}
    ratios = {}
    raw = {}
    ranking = np.asarray([r["index"] for r in rows])
    flags = {"always": np.ones(n, dtype=bool), "review": np.zeros(n, dtype=bool)}
    for k, x in scores.items():
        columns["loss." + k] = (x - y) ** 2
        ratios["loss." + k] = ("loss." + k, "requests")
        columns["scanloss." + k] = columns["loss." + k] * use
        ratios["scanloss." + k] = ("scanloss." + k, "eligible")
        for h in (0.5, 0.8, 0.9):
            flags[f"{k}.{h:.1f}"] = use & (x >= h)
        # Apply the fixed offer budget once, with ties in original source order.
        rank = np.lexsort((ranking, -x, ~use))
        fixed = np.zeros(n, dtype=bool)
        fixed[rank[: min(n // 5, int(use.sum()))]] = True
        flags[k + ".fifth"] = fixed
    for stem in ("loss.", "scanloss."):
        for left, right in (("site", "ink"), ("mass", "ink"), ("mass", "site")):
            k = stem + left + "-" + right
            columns[k] = columns[stem + left] - columns[stem + right]
            ratios[k] = (k, "eligible" if stem == "scanloss." else "requests")
    for k, m in flags.items():
        columns["offer." + k] = m.astype(float)
        columns["right." + k] = m * y
        columns["utility." + k] = m * (5 * y - 4)
        ratios["coverage." + k] = ("offer." + k, "requests")
        ratios["accuracy." + k] = ("right." + k, "offer." + k)
        ratios["utility." + k] = ("utility." + k, "requests")
        count = int(m.sum())
        good = int(y[m].sum())
        raw[k] = dict(
            offered=count,
            reviewed=n - count,
            correct=good,
            wrong=count - good,
            points=5 * good - 4 * count,
        )
    for h in ("0.5", "0.8", "0.9", "fifth"):
        for key in ("ink", "site"):
            for baseline in ("mass", "site") if key == "ink" else ("mass",):
                name = f"utility.{key}-{baseline}.{h}"
                columns[name] = (
                    columns[f"utility.{key}.{h}"] - columns[f"utility.{baseline}.{h}"]
                )
                ratios[name] = (name, "requests")
    estimates = reduce(keys, columns, ratios, draws)
    # Lower bounds refer to the respective paired draws, not subtracted marginal intervals.
    update = scores["ink"] - scores["site"]
    direction = 2 * (y - scores["site"]) * update
    tax = update**2
    drift = float(np.max(np.abs(direction - tax - columns["loss.site-ink"])))
    assert drift < 1e-12
    information = estimates["loss.site-ink"]["ci"][0] > 0
    shortcut = (
        information
        and raw["ink.0.8"]["offered"] * 10 >= n
        and estimates["utility.ink.0.8"]["ci"][0] > 0
    )
    return dict(
        requests=n,
        documents=len(set(keys)),
        eligible=int(use.sum()),
        exact=int(y.sum()),
        off_scan_exact=int(y[~use].sum()),
        policies=raw,
        estimates=estimates,
        alignment=dict(
            double_covariation=float(direction.mean()),
            squared_move=float(tax.mean()),
            max_error=drift,
        ),
        added=information,
        shortcut=shortcut,
    )


def combine(timed, draws=DRAWS):
    by_pass = defaultdict(list)
    for r in timed:
        by_pass[r["sweep"]].append(r)
    assert sorted(by_pass) == [0, 1, 2] and all(
        [r["timing"] for r in x] == list(range(len(by_pass[0])))
        for x in by_pass.values()
    )
    keys = [r["document"] for r in timed]
    assert len(set(keys)) == len(by_pass[0]) and all(
        [r["document"] for r in seq] == [r["document"] for r in by_pass[0]]
        for seq in by_pass.values()
    )
    basic = (
        "offered",
        "native",
        "large",
        "composed",
        "native_ns",
        "large_ns",
        "composed_ns",
        "additional_ns",
    )
    summary = [{k: sum(r[k] for r in by_pass[j]) for k in basic} for j in range(3)]
    columns = {k: np.asarray([r[k] for r in timed], dtype=np.float64) for k in basic}
    columns["n"] = np.ones(len(keys))
    columns["advantage"] = columns["composed"] - columns["large"]
    columns["spared"] = (columns["large_ns"] - columns["composed_ns"]) / 1e6
    columns["fraction"] = columns["large_ns"] - columns["composed_ns"]
    columns["with_overhead"] = columns["spared"] - columns["additional_ns"] / 1e6
    ratios = dict(
        exact_change=("advantage", "n"),
        ms_saved=("spared", "n"),
        ms_saved_with_overhead=("with_overhead", "n"),
        fraction_saved=("fraction", "large_ns"),
    )
    effects = reduce(keys, columns, ratios, draws)
    study = (
        effects["exact_change"]["ci"][0] > -0.03 and effects["ms_saved"]["ci"][0] > 0
    )
    return dict(
        hypothetical=True,
        documents=len(set(keys)),
        calls=len(timed),
        sweeps=summary,
        effects=effects,
        worth_live=study,
    )


def charged(x, y, w):
    assert x["timing"] == y["timing"] and x["timing"] is not None
    prior = y["timed"]["individual"]
    for j, (r, large, native, alternate) in enumerate(
        zip(x["repeats"], w, prior["system"], prior["stopped"], strict=True)
    ):
        assert r["sweep"] == j and large["pass"] == j + 1 and large["view"] == "image"
        assert (large["index"], large["timing"], large["id"]) == (
            x["index"],
            x["timing"],
            x["id"],
        )
        assert min(large["ns"], r["original_ns"], r["ns"]) > 0
        assert large["stop"] == "eos" or not alternate["exact"]
        a, b = native["exact"], alternate["exact"]
        offer = eligible(x) and r["values"]["ink"] >= ic.THRESHOLD
        assert a == x["exact"] and {a, b} <= {0, 1}
        yield dict(
            document=x["document"],
            timing=x["timing"],
            index=x["index"],
            sweep=j,
            offered=int(offer),
            native=a,
            large=b,
            composed=a if offer else b,
            native_ns=r["original_ns"],
            large_ns=large["ns"],
            composed_ns=r["original_ns"] + (0 if offer else large["ns"]),
            additional_ns=x["observations_ns"] + r["ns"],
        )


def merge(doc, panel):
    original = s.c.read(g.OUT, s.GRADE)
    control = s.c.read(warm.OUT, s.WARM)
    assert (
        original["complete"]
        and control["complete"]
        and control["bindings"]["roster"] == s.VAL
    )
    gold = list(load_rows(g.PAGES, original["files"]["documents"]))
    replies = list(load_rows(warm.LEDGER, control["answers"]))
    assert len(replies) == 4 * panel
    rows = []
    timed = []
    for i, (x, y) in enumerate(zip(s.rows(doc, score.DATA), gold, strict=True)):
        assert x["index"] == i and all(
            y[k] == x[k] for k in ("index", "id", "document", "timing", "clean")
        )
        assert x["camera"] == y["cameras"]["page"]
        x["exact"] = y["scores"]["page"]["exact"]
        rows.append(x)
        k = x["timing"]
        if k is None:
            assert not x["repeats"] and "timed" not in y
        else:
            assert 0 <= k < panel
            timed.extend(charged(x, y, replies[panel + k :: panel]))
    return rows, sorted(timed, key=lambda r: (r["sweep"], r["timing"]))


def main(pin):
    t, b = s.begin(
        "result",
        s.path("score"),
        s.CODE,
        g.OUT,
        warm.OUT,
        s.path("kernel"),
        "research/formal/InkConfidence.lean",
        "research/page_memory/grade.py",
        "research/one_field/warm.py",
        "research/stream_exam_kit.py",
    )
    kernel = s.c.read(
        s.path("kernel"),
        "62539ae0de1adec733e3b240371b93a82f32a5d9a3e43cf57f9dc2e6d3a8526f",
    )
    law = "research/formal/InkConfidence.lean"
    assert kernel["modules"][law]["source"] == b[law] and kernel["count"] == 9
    closed = s.read("score", pin)
    assert (closed["reader"], closed["old"], closed["panel"], closed["requests"]) == (
        s.PAGE,
        s.READ,
        256,
        5349,
    )
    rows, timed = merge(closed, 256)
    full = selection(rows)
    disjoint = selection([x for x in rows if x["clean"]])
    assert (
        full["requests"],
        full["documents"],
        full["exact"],
        disjoint["requests"],
    ) == (5349, 938, 2303, 1897)
    timing = combine(timed)
    assert timing["documents"] == 256 and timing["calls"] == 768
    s.c.rows(TIMED, timed)
    s.end(
        "result",
        t,
        b,
        [TIMED],
        score=pin,
        grades=s.GRADE,
        times=s.WARM,
        seed=SEED,
        draws=DRAWS,
        full=full,
        disjoint=disjoint,
        accounting=timing,
        information=full["added"] and disjoint["added"],
        shortcut=full["shortcut"] and disjoint["shortcut"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
