"""Question-independent openings. Score every early strip after the two closures."""

from collections import Counter
import sys
import numpy as np

from research.book_history.score import intersection
from research.history_inquiry import questions
from . import study as t
from .study import c, h, q
from .write import PROBES

ORIGINAL = "251c4c94464fe90ea4a8193b1a5c5376a0a77781e50556b80bf5eaf55460444b"
REQUESTS = "3de3234d9c2dee4b3a685f9045cf4aaf2b41d86e8f629af1877a34090a7f21b3"
SEED = 512217


def labels(inquiry):
    check = q.read("check", inquiry)
    assert check["verified"] is True
    close = q.read("seal", q.read("result", check["result"])["seal"])
    result = q.read("write", close["write"])
    assert REQUESTS in result.values()
    a = h.read("review", ORIGINAL)
    b = q.read("questions", REQUESTS)
    return c.read(h.file(a, "reviewed.json")) + c.read(
        q.file(b, "review.json"), questions.KEY
    )


def mark(r, gold, length):
    rec = r["record"]
    s = r["sample"]
    assert gold["ordinal"] == s["ordinal"] and gold["png"] == s["png"]
    frame = r["widths"][str(length)]
    pictured = frame["source"] is not None
    matches = [
        intersection(it["box"], box)
        for it, box in zip(rec["items"][:length], gold["boxes"][:length])
    ]
    located = pictured and len(matches) == length and min(matches) >= 0.5
    out = {}
    for k in t.METHODS:
        opts = frame["arms"][k]["suggestions"]
        first = opts[0]["text"] if opts else None
        exact = first == gold["head"]
        out[k] = dict(
            emitted=bool(opts),
            exact=exact,
            top5=any(a["text"] == gold["head"] for a in opts),
            joint=exact and located,
        )
    return dict(
        book=s["book"],
        panel=s["panel"],
        ordinal=s["ordinal"],
        length=length,
        printed=gold["labels"][:length],
        input=pictured,
        located=located,
        iou=matches,
        methods=out,
    )


def interval(rows):
    rng = np.random.Generator(np.random.PCG64(SEED))
    delta = np.array(
        [
            [
                int(r["methods"]["student"]["exact"]) - int(r["methods"][a]["exact"])
                for a in t.METHODS[1:]
            ]
            for r in rows
        ]
    )
    draw = np.concatenate(
        [
            rng.choice(
                [i for i, r in enumerate(rows) if r["book"] == name],
                size=(10000, len(rows) // 2),
            )
            for name in h.BOOKS
        ],
        axis=1,
    )
    low, high = np.percentile(delta[draw].mean(axis=1), [2.5, 97.5], axis=0)
    return {
        k: dict(
            difference=float(delta[:, i].mean()),
            gains=int((delta[:, i] > 0).sum()),
            losses=int((delta[:, i] < 0).sum()),
            interval=[float(low[i]), float(high[i])],
        )
        for i, k in enumerate(t.METHODS[1:])
    }


def counts(rows):
    return dict(
        n=len(rows),
        received=sum(r["input"] for r in rows),
        located=sum(r["located"] for r in rows),
        methods={
            k: {
                metric: sum(r["methods"][k][metric] for r in rows)
                for metric in ("emitted", "exact", "joint", "top5")
            }
            for k in t.METHODS
        },
    )


def evaluate(rows):
    out = {}
    for panel in t.TRIALS:
        out[panel] = {}
        for width in (1, 2):
            sample = [r for r in rows if r["panel"] == panel and r["length"] == width]
            assert len(sample) == (96 if panel == "initial" else 48)
            block = counts(sample)
            n = block["n"]
            paired = interval(sample)
            books = {
                name: counts([x for x in sample if x["book"] == name])
                for name in h.BOOKS
            }
            assert all(m["n"] == n // 2 for m in books.values())
            labels = [
                Counter(
                    r["printed"][i] if i < len(r["printed"]) else "absent"
                    for r in sample
                )
                for i in range(width)
            ]
            method = block["methods"]["student"]
            coverage = method["joint"] / block["located"] if block["located"] else None
            accepted = (
                2 * min(method["exact"], method["joint"]) > n
                and paired["exchanged"]["interval"][0] > 0
            )
            out[panel][str(width)] = dict(
                **block,
                contrasts=paired,
                books=books,
                periods=labels,
                identified_given_location=coverage,
                eligible=accepted,
            )
    return out, dict(
        two_form_gain=all(
            out["initial"]["2"]["contrasts"][k]["interval"][0] > 0 for k in PROBES[1:]
        ),
        suggestions={
            s: all(o[s]["eligible"] for o in out.values()) for s in ("1", "2")
        },
    )


def main(pin, inquiry):
    tick, bind = t.begin(
        "result",
        t.path("seal"),
        t.R / "grade.py",
        t.R / "write.py",
        h.R / "score.py",
        q.path("check"),
        h.path("review"),
        q.path("questions"),
        q.R / "questions.py",
    )
    seal = t.read("seal", pin)
    w = t.read("write", seal["write"])
    samples = list(c.consume(t.W / t.MARKS, w["files"][t.MARKS]))
    truth = labels(inquiry)
    scores = [
        mark(r, f, width)
        for r, f in zip(samples, truth, strict=True)
        for width in (1, 2)
    ]
    assert len(scores) == 288
    c.rows(t.W / t.GRADES, scores)
    summary, decision = evaluate(scores)
    t.publish(
        "result",
        tick,
        bind,
        (t.GRADES,),
        seal=pin,
        inquiry=inquiry,
        older=ORIGINAL,
        results=summary,
        decision=decision,
        seed=SEED,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
