"""Conditional effects of the same five course orders across literal, metric and probability objectives."""

from __future__ import annotations
from collections import defaultdict
from itertools import combinations
import sys

import numpy as np

from . import geometry as g, grade, close, replicate, fit
from .study import SEED, E, R, c, admission, receive, publish


def extract(row, saved, response, truth):
    if (
        any(response[k] != saved[k] for k in ("i", "key", "style", "source"))
        or saved["i"] != row["i"]
    ):
        raise ValueError("Address")
    status = {p: [] for p in replicate.NAMES}
    for edit in grade.EDIT:
        archive = saved["methods"][edit]
        n = len(archive["boxes"])
        for j, t in enumerate(response["views"][edit]):
            old = archive["views"]["frame"][j]
            if (
                j != t["question"]
                or t["ask"] != old["ask"]
                or set(t["arms"]) != set(status)
            ):
                raise ValueError("Missing question or reply")
            target = truth[edit][j]
            for name, m in t["arms"].items():
                choice = close.decision(m, n)
                cand = (
                    old["arms"]["predict"]
                    if choice is None
                    else archive["candidates"][choice]
                )
                if any(
                    m[k] != cand[k] for k in ("ink", "eqg", "png", "stop", "opaque")
                ):
                    raise ValueError("Pixels at another address")
                ok = (
                    choice is not None
                    and archive["boxes"][choice] == target["rect"]
                    and m["ink"] == target["key"]
                )
                status[name].append(ok)
    if any(len(z) != 4 for z in status.values()):
        raise ValueError("Need both directions")
    for k in fit.MODES:
        old = row["arms"][k]
        s = status[k + "-" + str(SEED)]
        if sum(s) != old["individual"] or all(s) != old["all"]:
            raise ValueError("Primary changed")
    return dict(
        i=row["i"],
        key=row["key"],
        source=row["source"],
        article=row["article"],
        lang=row["lang"],
        style=row["style"],
        hits={k: [int(all(status[f"{k}-{j}"])) for j in g.SEEDS] for k in g.MODES},
        correct={k: [sum(status[f"{k}-{j}"]) for j in g.SEEDS] for k in g.MODES},
    )


def interval(delta, grouped, picks):
    # Mean over the same *five* predictions and then over prints of a common article.
    cluster = delta[grouped].mean(axis=(1, 2))
    roots = np.quantile(cluster[picks].mean(1), [0.025, 0.975]).tolist()
    by_order = delta.mean(0)
    return dict(
        mean=float(cluster.mean()),
        bounds=roots,
        order=by_order.tolist(),
        low=float(by_order.min()),
        high=float(by_order.max()),
    )


def summarize(rows):
    ids = defaultdict(list)
    for i, r in enumerate(rows):
        ids[r["key"] if r["source"] == "two" else r["article"]].append(i)
    matrix = np.array(list(ids.values()))
    if matrix.shape[1] != (2 if rows[0]["source"] == "two" else 1):
        raise ValueError("Bad article structure")
    gen = np.random.Generator(np.random.PCG64(SEED))
    draws = gen.integers(len(ids), size=(grade.DRAWS, len(ids)))
    hits = {
        k: np.asarray([x["hits"][k] for x in rows], dtype=np.int64) for k in g.MODES
    }
    results = {}
    prints = [x["style"] for x in rows]
    for name, x in hits.items():
        n = x.sum(0)
        only = {
            p: x[np.array(prints) == p].sum(0).tolist() for p in sorted(set(prints))
        }
        items = np.asarray([r["correct"][name] for r in rows], dtype=np.int64)
        if not np.array_equal(x == 1, items == 4):
            raise ValueError("Mismatched counts")
        results[name] = dict(
            by_print=only,
            correct=n.tolist(),
            individual=items.sum(0).tolist(),
            mean=float(x.mean()),
            never=int((x.sum(1) == 0).sum()),
            always=int((x.sum(1) == len(g.SEEDS)).sum()),
        )
    comp = {}
    for a, b in combinations(g.MODES, 2):
        if b == "equi" and a in ("predict", "place"):
            a, b = b, a
        if (a, b) == ("equi", "scale"):
            a, b = b, a
        comp[a + "-vs-" + b] = interval(hits[a] - hits[b], matrix, draws)
    return dict(articles=len(ids), cases=len(rows), arms=results, comparisons=comp)


def gates(parts):
    required = [k + "-" + lang for k, lang in grade.DOMAINS[:4]]

    def pass_test(contrasts, delta):
        return all(
            parts[d]["articles"] >= 40
            and parts[d]["comparisons"][x]["bounds"][0] > delta
            for d in required
            for x in contrasts
        )

    return dict(
        within=pass_test(("predict-vs-scale", "predict-vs-rotate"), 0),
        scale=pass_test(("scale-vs-equi",), 0),
        equi=pass_test(("equi-vs-place", "equi-vs-predict"), -0.05),
    )


def main(pin):
    t = admission("distances")
    score = receive("result", pin)
    extra = receive("replicas", score["replicas"])
    _, _, saved, refs = grade.closed(score["freeze"], score["replicas"])
    responses = c.consume(replicate.FILE, extra["rows"])
    old = c.consume(E / "grades.jsonl.gz", score["grades"])
    rows = [extract(*x) for x in zip(old, saved, responses, refs, strict=True)]
    if len(rows) != 594:
        raise ValueError("Incomplete")
    parts = {
        k + "-" + lang: summarize(
            [r for r in rows if r["source"] == k and r["lang"] == lang]
        )
        for k, lang in grade.DOMAINS
    }
    for d, rec in parts.items():
        for arm in fit.MODES:
            if rec["arms"][arm]["correct"][0] != score["groups"][d]["arms"][arm]["all"]:
                raise ValueError("Primary outcome")
        print(d, rec["cases"], {k: v["correct"] for k, v in rec["arms"].items()})
    tests = gates(parts)
    print(tests)
    digest = c.rows(E / "distance-grades.jsonl.gz", rows)
    publish(
        "distances",
        dict(
            primary=pin,
            replicas=score["replicas"],
            grades=digest,
            groups=parts,
            gates=tests,
            seeds=g.SEEDS,
            seed=SEED,
            draws=grade.DRAWS,
        ),
        t,
        E / "result.json",
        E / "replicas.json",
        E / "distance-grades.jsonl.gz",
        E / "geometry.md",
        E / "grades.jsonl.gz",
        R / "compare.py",
        R / "grade.py",
        R / "replicate.py",
        R / "geometry.py",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
