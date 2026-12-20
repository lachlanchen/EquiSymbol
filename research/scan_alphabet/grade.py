"""Exact stopped, ordered quotes of original page images. One resampling unit per leaf."""

from __future__ import annotations

from collections import Counter
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import seal

d, c, p = seal.d, seal.c, seal.p


def turn(rect, size, steps):
    left, t, r, b = rect
    w, h = size
    for _ in range(steps):
        left, t, r, b = t, w - r, b, w - left
        w, h = h, w
    return (left, t, r, b)


def iou(a, b):
    left, t, r, s = a
    x, y, h, v = b
    area = max(0, min(r, h) - max(left, x)) * max(0, min(s, v) - max(t, y))
    return area / ((r - left) * (s - t) + (h - x) * (v - y) - area)


def positions(ref, cam, size):
    orig = [it["original"] for it in cam["items"]]
    gold = [turn(b, size, cam["turns"]) for b in ref["boxes"]]
    quality = np.zeros((len(orig), len(gold)))
    for i, row in enumerate(orig):
        for j, key in enumerate(gold):
            score = iou(row["box"], key)
            if score >= 0.5:
                quality[i, j] = score
    a, b = linear_sum_assignment(quality, maximize=True)
    return {
        orig[i]["digest"]: int(j)
        for i, j in zip(a, b, strict=True)
        if quality[i, j] > 0
    }


def evaluate(q, ref, match, item):
    mixed = q["kind"] == "mixed"
    first = q["language"] == "zh"
    if mixed:
        j = 0 if first else len(ref["boxes"]) - 1
        targets = [j]
        needed = ref["labels"][j]
        layout = ["text", "drawing"] if first else ["drawing", "text"]
    else:
        targets = list(d.requests.targets(q, ref["labels"]))
        needed = None
        layout = ["drawing"] * len(targets)
    marks = [match.get(h, -1) for h in item.get("marks", [])]
    words = item.get("words", [])
    seq = item.get("sequence", [])
    provided = "packet" in item
    picture = provided and marks == targets
    order = provided and seq == layout
    correct = picture and order and item["stop"]
    extras = {}
    if mixed:
        exact = needed is not None and words == [needed]
        correct = correct and exact
        extras = dict(spelling=exact, caption=needed)
    elif words:
        raise ValueError("A picture-only reply contained type")
    return dict(
        question=q["prompt"],
        kind=q["kind"],
        language=q["language"],
        targets=targets,
        received=marks,
        picture=picture,
        order=order,
        exact=correct,
        response=item,
        **extras,
    )


def row(source, ref, answers):
    i = source["ordinal"]
    assert (
        ref["png"] == source["png"]
        and i == ref["ordinal"]
        and len(ref["boxes"]) == len(ref["labels"])
    )
    q = d.questions(i)
    records = {}
    for arm in p.ACTIONS:
        rec = answers[arm][i]
        assert source["png"] == rec["source"]
        match = positions(ref, rec["camera"], source["size"])
        result = [
            evaluate(question, ref, match, turn)
            for question, turn in zip(
                q[: 8 if arm in p.MIXED else 6], rec["turns"], strict=True
            )
        ]
        records[arm] = result
    normal = answers["horizontal"][i]["camera"]
    allmatches = positions(ref, normal, source["size"])
    labels = {
        r["original"]["digest"]: r["reading"]
        for r in answers["spelling"][i]["camera"]["items"]
    }
    n = sum(
        labels[h] == ref["labels"][j] and labels[h] is not None
        for h, j in allmatches.items()
    )
    return dict(
        ordinal=i,
        book=source["book"],
        page=source["page"],
        png=source["png"],
        arms=records,
        camera=dict(
            expected=len(ref["boxes"]),
            returned=len(normal["items"]),
            matched=len(allmatches),
            all_matched=len(allmatches) == len(normal["items"]) == len(ref["boxes"]),
            typed=n,
            active=normal["status"] == "ready",
        ),
    )


def summary(rows, arm, mixed=False):
    def group(items):
        return dict(
            n=len(items),
            stopped=sum(r["response"]["stop"] for r in items),
            picture=sum(r["picture"] for r in items),
            order=sum(r["order"] for r in items),
            exact=sum(r["exact"] for r in items),
            **(dict(spelling=sum(r["spelling"] for r in items)) if mixed else {}),
        )

    items = [q for r in rows for q in r["arms"][arm] if (q["kind"] == "mixed") == mixed]
    result = dict(all=group(items))
    for k in ("language", "kind"):
        for val in sorted({q[k] for q in items}):
            result[val] = group([q for q in items if q[k] == val])
    if not mixed:
        for label, keep in [("absent", False), ("present", True)]:
            result[label] = group([q for q in items if bool(q["targets"]) == keep])
    return result


def totals(rows):
    arms = {a: summary(rows, a) for a in p.ACTIONS}
    mixed = {a: summary(rows, a, True) for a in p.MIXED}
    return dict(
        pages=len(rows),
        camera={k: sum(int(r["camera"][k]) for r in rows) for k in rows[0]["camera"]},
        named=arms,
        mixed=mixed,
    )


def paired(rows):
    rng = np.random.Generator(np.random.PCG64(1200364))
    groups = [
        np.array([i for i, r in enumerate(rows) if r["book"] == b]) for b in d.BOOKS
    ]
    assert list(map(len, groups)) == [32, 32]
    draws = np.concatenate(
        [rng.choice(g, (10000, len(g)), replace=True) for g in groups], axis=1
    )

    def outcomes(arm, mixed):
        return np.asarray(
            [
                [
                    int(q["exact"])
                    for q in r["arms"][arm]
                    if (q["kind"] == "mixed") == mixed
                ]
                for r in rows
            ]
        )

    def compare(x, y):
        delta = x - y
        pages = delta.mean(axis=1)
        draws_by_page = pages[draws].mean(axis=1)
        return dict(
            n=delta.size,
            gains=int(np.sum(delta > 0)),
            losses=int(np.sum(delta < 0)),
            difference=pages.mean().item(),
            interval=np.quantile(draws_by_page, [0.025, 0.975]).tolist(),
        )

    def panel(names, mixed=False):
        x = outcomes("horizontal", mixed)
        return {k: compare(x, outcomes(k, mixed)) for k in names if k != "horizontal"}

    return dict(named=panel(p.ACTIONS), mixed=panel(p.MIXED, True))


def passes(perbook, stats):
    def half(k, mixed=False):
        group = "mixed" if mixed else "named"
        return all(
            2 * b[group][k]["all"]["exact"] >= b[group][k]["all"]["n"]
            for b in perbook.values()
        )

    def better(k):
        return stats["named"][k]["interval"][0] > 0

    return dict(
        selection=half("horizontal") and half("rotate") and better("shift"),
        better_than_compact=better("compact"),
        better_than_vertical=better("vertical"),
        mixed=half("horizontal", True),
        half_horizontal=half("horizontal"),
        half_rotated=half("rotate"),
        beats_shift=better("shift"),
    )


def timings(answers, record):
    def describe(arm, info):
        rows = answers[arm]
        costs = {
            k: [r["time"][k] for r in rows if r["camera"]["status"] == "ready"]
            for k in info["seconds"]
        }
        return dict(
            components=info["components"],
            parameters=info["parameters"],
            seconds=info["seconds"],
            peak_allocated=info["max_allocated"],
            cost=info["cost"],
            median_s_ready_page={
                k: float(np.median(v)) if v else None for k, v in costs.items()
            },
        )

    return {
        arm: describe(arm, c.read(p.output(arm), claim["release"]))
        for arm, claim in record["audit"].items()
    }


def grade(pin):
    start = c.start()
    answers, record = seal.authorize(pin)
    info = c.read(p.REVIEW, record["bindings"][str(p.REVIEW)])
    refs = c.read(d.W / "references.json", info["private"])
    source = c.read(d.OUT, record["bindings"][str(d.OUT)])["cases"]
    rows = [row(r, g, answers) for r, g in zip(source, refs, strict=True)]
    counts = Counter(
        q["kind"] for r in rows for results in r["arms"].values() for q in results
    )
    assert counts == dict(single=768, pair=768, triple=768, mixed=384)
    books = {b: totals([r for r in rows if r["book"] == b]) for b in d.BOOKS}
    stats = paired(rows)
    gates = passes(books, stats)
    detail = c.rows(d.W / "judgments.jsonl.gz", rows)
    result = dict(
        freeze=pin,
        judgments=detail,
        all=totals(rows),
        books=books,
        paired=stats,
        gates=gates,
        usage=timings(answers, record),
        cost=c.cost(start),
    )
    print("grade", c.save(d.E / "result.json", result), gates, result["cost"])


if __name__ == "__main__":
    grade(*sys.argv[1:])
