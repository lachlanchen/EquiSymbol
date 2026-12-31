"""Evaluate the released questions only after the two-input reply seal."""

from collections import Counter, defaultdict
from itertools import combinations
import math
import sys

import numpy as np
from research.paragraph_arithmetic import grade as drop
from . import study as s
from .study import c


def score(text, valid, metric):
    if text is None:
        return dict(hit=0, f1=0.0)
    scores = [(0.0, 0.0), *(metric(text, a) for a in valid)]
    return dict(hit=int(max(v[0] for v in scores)), f1=max(float(v[1]) for v in scores))


def pair(xs, metric):
    for a, b in combinations(xs, 2):
        if a["question"] == b["question"] or not a["valid"] or not b["valid"]:
            continue
        if all(
            not metric(x, y)[0] and not metric(y, x)[0]
            for x in a["valid"]
            for y in b["valid"]
        ):
            return a, b


def table(rows):
    results = {}
    for view in s.TYPES:
        for mode in s.RULES:
            z = [x[view][mode] for x in rows]
            correct = [r for r in z if r["hit"]]
            results[view + ("_" + mode if mode != "ordinary" else "")] = dict(
                hits=len(correct),
                em=len(correct) / len(z) if z else None,
                f1=math.fsum(x["f1"] for x in z) / len(z) if z else None,
                operations=dict(Counter(r["action"] for r in z)),
                right=dict(Counter(r["action"] for r in correct)),
            )
    return dict(n=len(rows), passages=len({x["article"] for x in rows}), **results)


def interval(items, delta):
    if not items:
        return None
    groups = defaultdict(list)
    for row in items:
        groups[row["article"]].append(delta(row))
    totals = np.asarray([[math.fsum(v), len(v)] for v in groups.values()])
    n = len(totals)
    draws = np.random.Generator(np.random.PCG64(s.SEED)).integers(n, size=(10000, n))
    sums = totals[draws].sum(1)
    low, high = np.quantile(sums[:, 0] / sums[:, 1], [0.025, 0.975])
    return dict(
        change=float(totals[:, 0].sum() / totals[:, 1].sum()),
        lo=float(low),
        hi=float(high),
    )


def view(rows):
    out = table(rows)
    for v in s.TYPES:
        for control in ["masked", "single"]:
            out[v + "_over_" + control] = interval(
                rows, lambda r: r[v]["ordinary"]["hit"] - r[v][control]["hit"]
            )
    out["picture_over_typed"] = interval(
        rows, lambda r: r["pictured"]["ordinary"]["hit"] - r["typed"]["ordinary"]["hit"]
    )
    return out


def contrast(a, b, metric):
    obs = dict(
        i=a["i"],
        j=b["i"],
        article=a["article"],
        numbers=all(x["type"] == "number" for x in (a, b)),
    )
    for v in s.TYPES:
        x, y = (z[v]["ordinary"] for z in (a, b))
        t, u = (
            score(z["text"], other["valid"], metric)["hit"]
            for z, other in ((x, b), (y, a))
        )
        both = x["text"] is not None and y["text"] is not None
        assert x["hit"] + t <= 1 and y["hit"] + u <= 1
        obs[v] = dict(
            match=x["hit"] + y["hit"],
            swapped=t + u,
            both=x["hit"] * y["hit"],
            neither=int(not x["hit"] and not y["hit"]),
            returned=int(both),
            changed=int(both and x["text"] != y["text"]),
            actions=[x["action"], y["action"]],
            ids=[c.digest(z["id"]) for z in (a, b)],
        )
    return obs


def pair_scores(pairs):
    out = dict(n=len(pairs), passages=len({x["article"] for x in pairs}))
    for v in s.TYPES:
        data = (
            dict(Counter())
            if not pairs
            else {
                k: sum(x[v][k] for x in pairs)
                for k in ("match", "swapped", "both", "neither", "returned", "changed")
            }
        )
        out[v] = dict(
            **data,
            assignment=interval(pairs, lambda p: (p[v]["match"] - p[v]["swapped"]) / 2),
            joint=interval(pairs, lambda p: p[v]["both"]),
        )
    out["picture_over_typed"] = interval(
        pairs, lambda x: x["pictured"]["both"] - x["typed"]["both"]
    )
    return out


def blocks(rows, metric):
    groups = defaultdict(list)
    for x in rows:
        groups[x["article"], x["base"]].append(x)
    pairs = []
    for g in groups.values():
        item = pair(g, metric)
        if item is not None:
            pairs.append(contrast(*item, metric))
    return sorted(pairs, key=lambda r: (r["i"], r["j"])), sum(
        len(x) > 1 for x in groups.values()
    )


def aggregate(rows, pairs, count):
    families = defaultdict(list)
    for x in rows:
        families[x["base"]].append(x)
    sets = [v for v in families.values() if len(v) > 1]
    family = {
        v: sum(all(x[v]["ordinary"]["hit"] for x in group) for group in sets)
        for v in s.TYPES
    }
    main = view(rows)
    dual = pair_scores(pairs)
    p = dual["pictured"]
    checks = dict(
        pairs=dual["n"] >= 32,
        passages=dual["passages"] >= 12,
        joint=bool(pairs and 2 * p["both"] >= dual["n"]),
        assignment=bool(pairs and p["assignment"]["lo"] > 0),
        arithmetic=main["pictured_over_masked"]["lo"] > 0,
    )
    examples = {
        k: next((x["pictured"] for x in pairs if x["pictured"]["both"] == test), None)
        for k, test in (("hit", 1), ("miss", 0))
    }
    return dict(
        all=main,
        new=view([x for x in rows if x["unseen"]]),
        numerical=view([x for x in rows if x["type"] == "number"]),
        absent=view([x for x in rows if x["absent"]]),
        repeated=dict(
            n=len(sets), any=len(families), observations=sum(map(len, sets)), **family
        ),
        groups=count,
        excluded=count - len(pairs),
        comparisons=dual,
        number_pairs=pair_scores([x for x in pairs if x["numbers"]]),
        checks=checks,
        qualified=all(checks.values()),
        examples=examples,
    )


def annotate(request, actual, valid, metric):
    assert request["id"] == actual["id"] and request["i"] == actual["i"]
    if actual["result"]["failure"]:
        return {r: dict(hit=0, f1=0.0, text=None, action="error") for r in s.RULES}
    return {
        r: dict(
            text=x["output"]["text"],
            action=x["operation"],
            **score(x["output"]["text"], valid, metric),
        )
        for r, x in actual["trace"]["answers"].items()
    }


def assigned(panel, metric, decode, inputs, replies):
    source = (
        (h, k, row, q)
        for h, (k, row) in enumerate(panel.items())
        for q in row["qa_pairs"]
    )
    for i, ((h, k, d, x), asked, *answers) in enumerate(
        zip(source, inputs, *replies, strict=True)
    ):
        assert (
            asked["article"] == h
            and k == asked["name"]
            and asked["id"] == x["query_id"]
            and i == asked["i"]
        )
        assert drop.course.visible(x["question"]) == asked["question"]
        assert drop.course.visible(d["passage"]) == asked["page"]
        valid = [
            decode(a)[0] for a in [x["answer"], *(x.get("validated_answers") or [])]
        ]
        valid = [v for v in valid if v and v[0].strip()]
        yield dict(
            i=i,
            id=x["query_id"],
            base=s.qid(x),
            type=drop.course.kinds(x["answer"]),
            article=h,
            valid=valid,
            question=drop.clean(x["question"]),
            absent=bool(valid and drop.classify(x, d, valid)),
            unseen=asked["unseen"],
            **{
                v: annotate(asked, a, valid, metric)
                for v, a in zip(s.TYPES, answers, strict=True)
            },
        )


def main(pin):
    t, b = s.start(
        "result",
        s.R / "score.py",
        s.prev.R / "grade.py",
        s.path("freeze"),
        c.check(s.prev.W / "evaluator.orig", s.prev.METRIC),
    )
    joint = s.signed("freeze", pin)
    assert joint["verified"]
    inputs = s.signed("panel", joint["panel"])
    records = [s.signed(k, joint["views"][k]) for k in s.TYPES]
    replies = [s.rows(d, k + ".gz") for d, k in zip(records, s.TYPES, strict=True)]
    c.verify({str(s.W / f): k for data in records for f, k in data["files"].items()})
    metric, decode = drop.score_api()
    rows = list(
        assigned(s.raw(), metric, decode, s.rows(inputs, "sources.gz"), replies)
    )
    assert len(rows) == 947
    pairs, count = blocks(rows, metric)
    report = aggregate(rows, pairs, count)
    s.finish(
        "result",
        t,
        b,
        freeze=pin,
        serving=joint["qualified"],
        seed=s.SEED,
        draws=10000,
        files={
            "scores.gz": c.rows(s.W / "scores.gz", rows),
            "pairs.gz": c.rows(s.W / "pairs.gz", pairs),
        },
        **report,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
