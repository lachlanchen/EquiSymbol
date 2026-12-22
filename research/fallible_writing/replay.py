"""Independent integer jump search, original decision diagnostic and selection readback."""

from __future__ import annotations
from collections import Counter
import math
import sys
from time import perf_counter
import numpy as np

from equisymbol.visual_dialogue import fallible_writing as rule
from research.visual_competition import study as past, result as judge, reference
from . import decision, fit, study as s
from .study import c

D = 1 << 60
SEED = 1200460


def lines(m, g, normalise=False):
    # Every positive finite double has integral units of the least subnormal.
    def ticks(y):
        a, b = y.as_integer_ratio()
        assert a > 0
        return a << (1075 - b.bit_length())

    x = max(m)
    left = [
        ticks(math.exp((p + q * 16.0 - x) - 16.0)) for p, q in zip(m, g, strict=True)
    ]
    right = [ticks(math.exp(p - x)) for p in m]
    shift = min((a & -a).bit_length() - 1 for a in left + right)
    left = [a >> shift for a in left]
    right = [b >> shift for b in right]
    if normalise:
        a, b = sum(left), sum(right)
        left, right = [u * b for u in left], [v * a for v in right]
    return list(zip(left, right, strict=True))


def jump(pairs, limit=D):
    step = [b - a for a, b in pairs]
    k = 0
    while k <= limit:
        values = [(limit - k) * a + k * b for a, b in pairs]
        w = values.index(max(values))
        next_k = limit + 1
        for j, m in enumerate(step):
            rate = m - step[w]
            if rate > 0:
                gap = values[w] - values[j]
                n = (gap + rate - int(j < w)) // rate
                assert n > 0
                next_k = min(next_k, k + n)
        yield k, next_k - 1, w
        k = next_k


def check(rows, style, saved):
    counts = Counter()
    lengths = Counter()
    knots = set()
    normal = style == "constant"
    for row in rows:
        measures = lines(row["map"], row["match"], normal)
        intervals = list(jump(measures))
        lengths[len(intervals)] += 1
        old = None
        for a, b, i in intervals:
            if old is not None:
                assert (
                    measures[i][1] >= measures[old][1]
                    and measures[i][0] <= measures[old][0]
                )
            old = i
            knots.add(a)
            if row["hits"][i]:
                counts[a] += 1
                counts[b + 1] -= 1
            if a <= saved["k"] <= b:
                assert row["choices"][style] == i
    t = 0
    vals = []
    for k in sorted(knots):
        t += counts[k]
        vals.append((t, -k))
    high, neg = max(vals)
    assert high == saved["hits"] and -neg == saved["k"]
    assert len(vals) == saved["knots"]
    assert {str(k): v for k, v in lengths.items()} == saved["sites_per_envelope"]
    return dict(cuts=len(vals), k=-neg, hits=high)


def diagnostic(rows):
    report = {}
    for j, name in enumerate(("all", "correct", "wrong")):
        selected = [
            x for x in rows if name == "all" or x["exact"] == (name == "correct")
        ]
        photos = {}
        for r in selected:
            p = photos.setdefault(r["rgb"], [0, 0])
            p[0] += 1
            p[1] += r["combined"]["hit"] - r["map"]["hit"]
        g = np.asarray(list(photos.values()), np.int64)
        rng = np.random.Generator(np.random.PCG64(SEED + j))
        deltas = []
        for _ in range(100):
            draw = g[rng.integers(len(g), size=(100, len(g)))].sum(1)
            deltas.extend(draw[:, 1] / draw[:, 0])
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        entries = {}
        for key in decision.ARMS:
            if key == "exchanged":
                continue
            data = [x[key] for x in selected]
            entries[key] = {
                u: sum(int(r[u]) for r in data)
                for u in ("exact", "hit", "joint", "revision")
            }
        span = np.array([x["trust"] for x in selected])
        report[name] = dict(
            questions=len(selected),
            photos=len(g),
            trust=np.percentile(span, [5, 50, 95]).tolist(),
            arms=entries,
            measure="combined minus map, conditional locations",
            seed=SEED + j,
            draws=10000,
            delta=float(g[:, 1].sum() / len(selected)),
            low=float(lo),
            high=float(hi),
            wins=sum(
                int(r["combined"]["hit"] and not r["map"]["hit"]) for r in selected
            ),
            losses=sum(
                int(r["map"]["hit"] and not r["combined"]["hit"]) for r in selected
            ),
        )
    assert [(report[k]["wins"], report[k]["losses"]) for k in report] == [
        (100, 63),
        (88, 4),
        (12, 59),
    ]
    return report


def main(pin, archive):
    t = s.begin("replay")
    row, b = s.read("fit", pin)
    model = c.read(s.MODEL / "mix.json", row["asset"])
    k, w = (int(model["positions"][name]) for name in fit.STYLES)
    data = list(c.consume(s.W / fit.LEDGER, row["ledger"]))
    started = perf_counter()
    solved = {key: check(data, key, row["models"][key]) for key in fit.STYLES}
    seconds = perf_counter() - started
    assert (k, w) == tuple(solved[key]["k"] for key in fit.STYLES)
    verified, h = past.read("recount", archive)
    assert verified["verified"]
    result, hb = past.read("result", verified["result"])
    source, raw, refs, replies, credit, _ = judge.access(result["seal"])
    obs = []
    for r, x, ref, ans, grade in zip(data, raw, refs, replies, credit, strict=True):
        measured = judge.grade(x, ref, ans, grade)
        assert r["ordinal"] == len(obs) == x["ordinal"] and r["rgb"] == x["rgb"]
        costs = [
            judge.former.evaluate(dict(box=box), ref, False)["hit"]
            for box in r["crops"]
        ]
        assert costs == r["hits"]
        f = rule.Channels.observe(r["map"], r["match"])
        rec = ans["views"]["intact"]["record"]
        text = rec["text"] or ""
        stop = rec["stop"] in c.STOP
        assert len(reference.cases(text)) == x["cases"]
        opt = x["readings"] if x["cases"] else None
        # No exchange is scored in calibration. The frozen comparison checks it.
        choices = decision.read(f, f, k, w, text, stop, opt)
        y = dict(
            rgb=r["rgb"],
            ordinal=r["ordinal"],
            exact=measured["exact"],
            trust=f.trust(k),
        )
        for key, (i, revision) in choices.items():
            if key == "exchanged":
                continue
            if key in r["choices"]:
                assert i == r["choices"][key]
            hit = bool(costs[i])
            reply = opt[i]["text"] if revision else text
            exact = bool(revision or stop) and past.pages.text(reply) == ref["name"]
            y[key] = dict(
                site=i, exact=exact, hit=hit, joint=exact and hit, revision=revision
            )
        obs.append(y)
    assert len(obs) == 1584
    digest = c.rows(s.W / "diagnostic.jsonl.gz", obs)
    summary = diagnostic(obs)
    assert summary["all"]["arms"]["return"]["hit"] == solved["return"]["hits"]
    hashes = (
        b
        | h
        | hb
        | source
        | s.bind(
            s.R / "replay.py",
            s.R / "decision.py",
            past.R / "result.py",
            past.R / "reference.py",
        )
    )
    s.publish(
        "replay",
        t,
        hashes,
        fit=pin,
        asset=row["asset"],
        ledger=digest,
        independent=solved,
        verification_s=seconds,
        training=summary,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
