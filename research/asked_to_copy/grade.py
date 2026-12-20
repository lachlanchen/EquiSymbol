"""Article-level differences, including every interruption, response and control."""

from collections import Counter
import math
import sys
import numpy as np

from research.visual_quote import score
from research.follow_ink import grade
from . import verify
from .study import (
    E,
    R,
    ARMS,
    CONDITIONS,
    SHAPE,
    c,
    quote,
    earlier,
    read,
    start,
    inputs,
    seal,
)

SEED = 1200398


def table(p, pin):
    proof = read("freeze", p)
    info = read("emit", proof["emit"])
    verified = quote.receipt("further", pin)
    if proof["closure"] != info["closure"] or proof["closure"] != verified["closure"]:
        raise ValueError("Visual and language decisions differ in source")
    verify.verify(info)
    docs, src, _, _ = inputs(info["closure"])
    truth = score.labels("further", src)
    chosen = verified["decision"]["selected"]
    readings = [
        r
        for r in c.consume(quote.E / "further.jsonl.gz", verified["rows"])
        if r["view"] == "photo"
    ]
    replies = {}
    for r in verify.records(info):
        index = (r["row"], r["view"], r["arm"])
        if index in replies:
            raise ValueError("Repeated source call")
        replies[index] = r
    for i, (d, y, vision) in enumerate(zip(docs, truth, readings, strict=True)):
        if d["key"] != y["key"] or d["key"] != vision["key"] or i != vision["index"]:
            raise ValueError("Mismatched reference and prediction")
        asked = vision["methods"][chosen]
        conditions = {}
        for a in ARMS:
            trial = {}
            flags = []
            for v in CONDITIONS:
                pair = []
                for j, q in enumerate(d["questions"]):
                    item = replies.pop((2 * i + j, v, a))
                    if item["id"] != q["id"] or item["key"] != d["key"]:
                        raise ValueError("Reordered answers")
                    left, right = y["sites"][j][0]
                    got = grade.grade(item["record"], d["page"][left:right], None, None)
                    pair.append(
                        dict(
                            **got,
                            seconds=item["seconds"],
                            packet=item["packet"],
                            id=item["id"],
                        )
                    )
                trial[v] = pair
                flags.append(sum(x["exact"] for x in pair))
            conditions[a] = dict(
                **trial, ok=flags == [2, 0], both=flags[0] == 2, neither=flags[1] == 0
            )
        yield dict(
            key=d["key"],
            lang=d["lang"],
            index=i,
            conditions=conditions,
            quotation=chosen,
            region_pair=asked["ok"],
            joint=asked["ok"] and conditions["write"]["ok"],
        )
    if replies:
        raise ValueError("Unexpected responses")


def summarize(items):
    data = grade.rollup(items)
    times = [x["seconds"] for x in items]
    data.update(
        seconds=math.fsum(times),
        median_s=float(np.median(times)),
        longer_answers=sum(x["contains"] and not x["exact"] for x in items),
    )
    return data


def compare(n, draws, items):
    if n != len(items) or len(set(x["key"] for x in items)) != n:
        raise ValueError("Invalid paired sample")
    scores = {}
    data = {}
    for a in ARMS:
        group = [x["conditions"][a] for x in items]
        scores[a] = np.array([q["ok"] for q in group], dtype=np.int64)
        data[a] = dict(
            **{k: sum(x[k] for x in group) for k in ("ok", "both", "neither")},
            **{v: summarize([t for r in group for t in r[v]]) for v in CONDITIONS},
        )

    def result(x):
        weights = x[draws].mean(axis=1)
        lo, hi = np.percentile(weights, [2.5, 97.5])
        return dict(
            delta=float(x.mean()),
            interval=[float(lo), float(hi)],
            histogram={str(int(k)): int(v) for k, v in Counter(x).items()},
        )

    def difference(a, b):
        return scores[a] - scores[b]

    short = difference("write_short", "base_short")
    ordinary = difference("write", "base")
    comparisons = dict(
        matched_short=result(short),
        matched_original=result(ordinary),
        ordinary_against_instruction=result(difference("write", "base_short")),
        instruction_in_writer=result(difference("write_short", "write")),
        instruction_in_base=result(difference("base_short", "base")),
        interaction=result(short - ordinary),
    )
    return dict(
        n=n,
        arms=data,
        contrasts=comparisons,
        joint=sum(x["joint"] for x in items),
        quotation=sum(x["region_pair"] for x in items),
    )


def run(closure, selected):
    tick = start("result")
    rows = list(table(closure, selected))
    rng = np.random.Generator(np.random.PCG64(SEED))
    report = {}
    for lang, n in zip(quote.EXTRA, SHAPE, strict=True):
        report[lang] = compare(
            n,
            rng.integers(0, n, size=(10000, n)),
            [r for r in rows if r["lang"] == lang],
        )
        print(lang, {a: report[lang]["arms"][a]["ok"] for a in ARMS}, flush=True)
    gained = report["en"]["contrasts"]["matched_short"]["interval"][0] > 0
    seal(
        "result",
        tick,
        dict(
            closure=closure,
            quoted=selected,
            chosen=rows[0]["quotation"],
            by_language=report,
            matched_gain=gained,
            rows=c.rows(E / "rows.jsonl.gz", rows),
        ),
        [
            R / "grade.py",
            R / "verify.py",
            earlier.R / "grade.py",
            quote.R / "score.py",
            quote.E / "further.json",
            E / "freeze.json",
        ],
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
