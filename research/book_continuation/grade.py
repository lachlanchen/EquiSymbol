"""Count the paired natural, visible completions after masked judgement."""

from collections import Counter
import sys
import numpy as np
from . import study as s, mask, seal, books, review
from .study import c

GRADE = s.W / "judgements.jsonl.gz"
SEED = 1200728
DRAWS = 10000


def load(pin, replay=False):
    record = s.read("review", pin)
    closed, items, deck = mask.verified(record["mask"], replay)
    votes = c.read(review.BALLOT, record["ballot"])
    review.validate(votes, deck)
    lines = seal.validate(closed, restore=replay)
    panel = s.read("panel", closed["panel"])
    texts = c.read(books.TEXT, panel["private"])
    base = s.earlier.read("recount", closed["pilot"])
    assert base["passed"] and base["responses"] == 864
    prev = s.earlier.read("result", base["result"])
    return record, panel, lines, texts, items, votes, prev["decision"]


def mark(lines, texts, items, votes):
    ids = {(i["work"], i["arm"], i["view"]): i for i in items}
    assert len(items) == len(ids) == 10 * len(texts)
    for row in lines:
        k = row["work"]
        if k == -1:
            assert row["view"] == s.BLANK
            continue
        item = ids[k, row["arm"], row["view"]]
        assert row["visible"] == item["visible"]
        cat = votes[item["card"]]["grade"]
        answer = row["answer"]
        truth = texts[k]["successor"]
        clear = row["clear"]
        natural = row["stop"] in c.STOP
        assert 1 <= row["steps"] <= 640 and (natural or row["steps"] == 640)
        if clear:
            assert row["size"] == len(answer)
        within = row["size"] <= 640
        yield item | dict(
            grade=cat,
            coherent=cat == "coherent",
            clear=clear,
            stopped=natural,
            within=within,
            complete=cat == "coherent" and natural and clear and within,
            literal=truth == answer and natural and clear and within,
            opening=(answer or "")[:8] == truth[:8],
        )
    for i in items:
        if i["view"] == "control":
            cat = votes[i["card"]]["grade"]
            yield i | dict(grade=cat, coherent=cat == "coherent")


def interval(a, b, draws):
    d = a.astype(int) - b.astype(int)
    q = np.quantile(d[draws].mean(1), [0.025, 0.975])
    return dict(
        mean=float(d.mean()),
        lower=float(q[0]),
        upper=float(q[1]),
        gains=int((d == 1).sum()),
        losses=int((d == -1).sum()),
    )


def compare(rows, lines, n, previous):
    index = {(x["arm"], x["work"], x["view"]): x for x in rows}
    assert len(index) == len(rows) == 10 * n
    controls = {
        key: sum(index[key, j, "control"]["coherent"] for j in range(n))
        for key in ("genuine", "donor")
    }
    calibrated = controls["genuine"] * 4 >= 3 * n and controls["donor"] * 4 <= n
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(n, size=(DRAWS, n))
    scores = {}
    bits = {}
    counts = {}
    decisions = {}
    gaps = {}
    for a in s.ARMS:
        counts[a] = {}
        for f in s.FACES:
            cells = [index[a, j, f] for j in range(n)]
            bits[a, f] = np.array([x["complete"] for x in cells])
            counts[a][f] = {
                key: sum(x[key] for x in cells)
                for key in (
                    "complete",
                    "coherent",
                    "stopped",
                    "clear",
                    "within",
                    "literal",
                    "opening",
                )
            }
            counts[a][f]["grades"] = Counter(x["grade"] for x in cells)
        both = bits[a, "serif"] & bits[a, "kai"]
        bits[a, "both"] = both
        counts[a]["both"] = int(both.sum())
        counts[a]["same_display"] = sum(
            index[a, i, "serif"]["visible"] == index[a, i, "kai"]["visible"]
            for i in range(n)
        )
        (blank,) = [r for r in lines if r["arm"] == a and r["view"] == s.BLANK]
        counts[a]["blank"] = {k: blank[k] for k in ("steps", "stop", "clear", "size")}
        gaps[a + "/kai-serif"] = interval(bits[a, "kai"], bits[a, "serif"], draws)
        if a != "original":
            for f in (*s.FACES, "both"):
                gaps[a + "-original/" + f] = interval(
                    bits[a, f], bits["original", f], draws
                )
        threshold = 3 * int(both.sum()) >= n
        earlier = previous[a]["passed"]
        decisions[a] = dict(
            enough=n >= 12,
            calibrated=calibrated,
            one_third=threshold,
            prior_continuation=previous[a]["criteria"]["long"],
            prior_pass=earlier,
            replicates=calibrated and threshold and n >= 12 and earlier,
        )
    scores.update(
        controls=controls, by_reader=counts, intervals=gaps, decision=decisions
    )
    return scores


def main(pin):
    t = s.begin("result")
    record, panel, lines, texts, items, votes, previous = load(pin)
    rows = list(mark(lines, texts, items, votes))
    scores = compare(rows, lines, len(texts), previous)
    assert len(texts) == panel["books"]
    b = record["bindings"] | s.bind(s.R / "grade.py", s.path("review"))
    private = c.rows(GRADE, rows)
    s.publish(
        "result",
        t,
        b,
        review=pin,
        seed=SEED,
        draws=DRAWS,
        private=private,
        books=len(texts),
        questions=len(lines),
        logical=3 * len(texts) * len(s.ARMS),
        distinct=len(votes),
        **scores,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
