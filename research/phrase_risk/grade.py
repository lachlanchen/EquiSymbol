"""Score the fixed risk preferences only after every decision has been recorded."""

from collections import Counter
import json
import sys

import numpy as np
from research.stream_camera import grade as old, origin
from . import study as s, emit, source, render
from .study import c

N = 10000
POLICIES = ("local", "average", "strength", "peak", "quotes", "review")
LOG = "scores.jsonl.gz"


def loaded(pin):
    seal = s.read("seal", pin)
    assert seal["verified"]
    predictions = s.read("read", seal["read"])
    paper = s.read("render", predictions["render"])
    docs = s.read("source", paper["source"])
    item = list(s.rows(docs, source.SOURCES))
    boxes = {(r["index"], r["view"]): r for r in s.rows(paper, render.GEOMETRY)}
    assert len(boxes) == len(item) + 192
    events = list(s.rows(predictions, emit.LOG))
    advice = list(s.rows(predictions, emit.POLICY))
    assert seal["calls"] == len(events) == len(advice) == 960 + 2 * docs["stress"]
    return item, boxes, events, advice


def originals():
    return dict(
        wiki=origin.original("wiki"),
        reddit=origin.original("reddit"),
        squad=json.loads(c.check(s.SQUAD, s.DEV).read_bytes())["data"],
    )


def evaluate(pin):
    documents, drawings, replies, decisions = loaded(pin)
    refs = originals()
    attached = {}
    unavailable = Counter()
    for i, doc in enumerate(documents):
        src = doc["corpus"]
        original = refs[src][doc["document"]]["paragraphs"][doc["paragraph"]]
        assert doc["passage"] == old.select.preserve(original["context"])
        questions = {c.digest(q["id"]): q for q in original["qas"]}
        for slot, h in enumerate(doc["identifiers"]):
            question = questions[h]
            assert old.select.preserve(question["question"]) == doc["questions"][slot]
            answers = question["answers"]
            assert bool(answers) == (not question.get("is_impossible", False))
            assert answers or src == "squad"
            attached[i, slot] = old.targets(doc["passage"], answers)
            unavailable[src] += sum(not locations for _, locations in attached[i, slot])
    grades = []
    for j, (v, d) in enumerate(zip(replies, decisions, strict=True)):
        ref = v["ref"]
        i, k, u = ref["position"], ref["slot"], ref["view"]
        doc = documents[i]
        assert doc["id"] == ref["id"] and d["index"] == j
        truth = attached[i, k]
        matches = v["part"] != "other"
        assert ref["source"] == (i if matches else doc["partner"])
        tr = v["trace"]
        possible = tr is not None and tr["word"] is None
        assert possible == bool(d["scores"])
        target = None if not tr else v["reply"]["text"]
        loc = (
            old.positions(doc["passage"], drawings[i, u]["items"][0], tr["boxes"])
            if possible and matches
            else set()
        )
        supported = False
        correct = False
        for term, mark in truth:
            match = old.score(target, term)[0]
            correct |= match
            if match and mark and 5 * len(mark & loc) >= 4 * max(len(mark), len(loc)):
                supported = True
        assert not supported or possible and correct and matches
        grades.append(
            dict(
                **{k: ref[k] for k in ("id", "position", "slot", "corpus", "view")},
                index=j,
                cluster=doc["cluster"],
                part=v["part"],
                has_answer=bool(truth),
                match=matches,
                quoted=possible,
                exact=bool(correct),
                supported=supported,
                accepted=d["accepted"],
                scores=d["scores"],
            )
        )
    return grades, dict(unavailable)


def benefit(row, method):
    if method not in row["accepted"]:
        return 0
    return 1 if row["supported"] else -3


def same_size(rows, method, size):
    # Fractional score when the last selected rank lies in a tied group.
    if size == 0:
        return 0.0
    ranks = sorted(
        ((e["scores"][method], e["supported"]) for e in rows if e["quoted"]),
        reverse=True,
    )
    cutoff = ranks[size - 1][0]
    high = [int(x) for z, x in ranks if z > cutoff]
    tied = [int(x) for z, x in ranks if z == cutoff]
    hits = sum(high) + sum(tied) * (size - len(high)) / len(tied)
    return (4 * hits - 3 * size) / len(rows)


def summarize(rows):
    group = {}
    n = len(rows)
    assert n
    size = sum("local" in r["accepted"] for r in rows)
    available = sum(int(r["supported"]) for r in rows)
    for k in POLICIES:
        selected = [r for r in rows if k in r["accepted"]]
        m = len(selected)
        hits = sum(v["supported"] for v in selected)
        fails = m - hits
        group[k] = dict(
            n=n,
            accepted=m,
            share=m / n,
            supported=hits,
            supported_fraction=hits / m if m else None,
            false=fails,
            missed=available - hits,
            value=(hits - 3 * fails) / n,
            same_size=same_size(rows, k, size),
        )
    return group


def statistic(records, stress):
    rng = np.random.Generator(np.random.PCG64(30270201))
    comparisons = POLICIES[1:]
    effects = []
    for src in ["squad"] if stress else ["wiki", "reddit"]:
        raw = [r for r in records if r["corpus"] == src]
        unit = "cluster" if stress else "position"
        clusters = list(dict.fromkeys(r[unit] for r in raw))
        n = len(clusters)
        width = 1
        starts = rng.integers(0, n, size=(N, (n + width - 1) // width))
        chosen = ((starts[:, :, None] + np.arange(width)) % n).reshape(N, -1)[:, :n]
        sizes = []
        blocks = []
        for name in clusters:
            part = [e for e in raw if e[unit] == name]
            assert len(part) % 2 == 0 if stress else len(part) == 5
            sizes.append(len(part))
            blocks.append(
                [
                    sum(benefit(e, "local") - benefit(e, k) for e in part)
                    for k in comparisons
                ]
            )
        freq = np.apply_along_axis(np.bincount, 1, chosen, minlength=n)
        total = np.vstack([np.ones(n, dtype="i8"), freq])
        effects.append((total @ blocks) / (total @ sizes)[:, None])
    z = np.stack(effects).mean(0)
    return {
        k: [float(seq[0]), *np.percentile(seq[1:], [2.5, 97.5]).tolist()]
        for k, seq in zip(comparisons, z.T, strict=True)
    }


def assessment(grades):
    main = [g for g in grades if g["part"] != "stress"]
    stress = [g for g in grades if g["part"] == "stress"]
    subsets = dict(
        main=main,
        stress=stress,
        intact=[g for g in main if g["match"]],
        other=[g for g in main if not g["match"]],
        wiki=[g for g in main if g["corpus"] == "wiki"],
        reddit=[g for g in main if g["corpus"] == "reddit"],
        page=[g for g in main if g["match"] and g["view"] == "page"],
        phone=[g for g in main if g["match"] and g["view"] == "phone"],
        positive=[g for g in stress if g["has_answer"]],
        impossible=[g for g in stress if not g["has_answer"]],
    )
    summary = {k: summarize(v) for k, v in subsets.items()}
    paired = dict(main=statistic(main, False), stress=statistic(stress, True))
    tests = dict(
        stress=all(paired["stress"][k][1] > 0 for k in ("review", "strength", "peak")),
        main=paired["main"]["review"][1] > 0 and paired["main"]["strength"][1] > -0.03,
        coverage=summary["intact"]["local"]["share"] >= 0.15
        and summary["positive"]["local"]["share"] >= 0.1,
        precision=all(
            (summary[k]["local"]["supported_fraction"] or 0) >= 0.80
            for k in ("main", "stress")
        ),
        negatives=all(
            summary[k]["local"]["share"] <= 0.1 for k in ("impossible", "other")
        ),
    )
    return (
        summary,
        paired,
        dict(
            gates=tests,
            application=all(tests.values()),
            aggregation=paired["stress"]["average"][1] > 0,
        ),
    )


def main(pin):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "source.py",
        s.R / "emit.py",
        s.R / "render.py",
        "research/stream_camera/origin.py",
        "research/stream_camera/grade.py",
        c.check(s.path("seal"), pin),
        c.check(s.SQUAD, s.DEV),
    )
    rows, unlocated = evaluate(pin)
    results, paired, decision = assessment(rows)
    files = {LOG: c.rows(s.W / LOG, rows)}
    assert list(c.consume(s.W / LOG, files[LOG])) == rows
    s.finish(
        "result",
        t,
        b,
        seal=pin,
        summary=results,
        contrasts=paired,
        files=files,
        unlocated=unlocated,
        decision=decision,
    )


if __name__ == "__main__":
    main(sys.argv[1])
