"""Read the reference keys only after checking the masked review receipt."""

import sys
from collections import Counter, defaultdict
import numpy as np
from . import study as s, seal, review, project
from research.ink_prediction import study as ink
from research.visual_dialogue import common as c

KEYS = "71f6d150dec27e14a928a12577f8e2956a8cffb509410eec85214c873a9f9835"
CMRC = "5497aa2f81908e31d6b0e27d99b1f90ab63a8f58fa92fffe5d17cf62eba0c212"
BOOKS = "76048753b52735d14c98f0d9e4eb8d751401fe8810e82eaaaebff517f6866c03"
PRIOR = {
    "proportional": ("04_a", "07_a", "09_a", "09_b", "10_a", "14_b", "15_b", "16_b"),
    "fixed_cells": ("09_a", "09_b"),
}
PARSED = s.W / "grades.jsonl.gz"
DRAWS = 10000
SEED = 1200482


def normalized(t):
    return "".join(t.split())


def load(pin, restore=False):
    receipt = s.read("review", pin)
    assert not receipt["unmasked_answers"]
    order = s.read("sealed", receipt["sealed"])
    answers = seal.validate(order, restore=restore)
    votes = c.read(review.BALLOT, receipt["ballot"])
    review.validate(order, votes)
    assert len(votes) == receipt["distinct"]
    assert len(answers) == order["responses"] == 864
    assert {a["card"] for a in answers if a["card"] is not None} == set(votes)
    for source in project.SOURCES.values():
        p = s.PARENT / "artifacts" / source / "references.json"
        refs = c.read(p, KEYS)["reference_rows"]
    pool = {r["id"]: r for r in refs}
    assert len(refs) == len(pool) == 44
    assert Counter(r["kind"] for r in refs) == {"book": 12, "qa": 32}
    assert len(set(r["group"] for r in refs if r["kind"] == "book")) == 2
    assert len(set(r["group"] for r in refs if r["kind"] == "qa")) == 16
    return receipt, answers, votes, pool


def exposure(pool):
    """Re-derive each source, then check whole fields in the fitted course."""
    data = s.PARENT / "data"
    qmap = {}
    for title in c.read(data / "raw/cmrc2018/cmrc2018_train.json", CMRC)["data"]:
        for p in title["paragraphs"]:
            for q in p["qas"]:
                qmap[q["id"]] = (q, p["context"])
    source = c.check(
        data / "visual_grammar/chinese_wikisource_public_domain.jsonl", BOOKS
    )
    docs = {r["id"]: r for r in map(c.orjson.loads, source.read_bytes().splitlines())}
    matches = defaultdict(set)
    spec = c.read(c.E / "training.json", ink.TRAIN)
    for i, row in enumerate(c.consume(c.W / "training.jsonl.gz", spec["training"])):
        for name in ("page", "question", "answer"):
            value = row.get(name)
            if isinstance(value, str) and value.strip():
                matches[c.identity(value)].add((name, i))
    assert i + 1 == 32768
    hits = Counter()
    totals = Counter()
    fields = defaultdict(set)
    for ref in pool.values():
        i = ref["source_id"]
        if ref["kind"] == "qa":
            q, text = qmap[i]
            assert c.digest(normalized(text)) == ref["group"]
            assert q["question"] == ref["question"]
            assert ref["answer"] in [r["text"] for r in q["answers"]]
            fields["passage"].add(text)
            fields["question"].add(q["question"])
            fields["span"].add(ref["answer"])
        else:
            book = docs[i]
            assert book["source_title"] == ref["group"]
            assert book["text"][ref["prefix_glyphs"] :] == ref["answer"]
            fields["prefix"].add(book["text"][: ref["prefix_glyphs"]])
            fields["continuation"].add(ref["answer"])
    for key, items in fields.items():
        for x in items:
            totals[key] += 1
            h = c.identity(x)
            hits[key] += int(h in matches)
    return dict(
        whole_fields=totals,
        training_collisions=hits,
        scope="Exact whitespace-insensitive case-folded NFKC fields in the 32768-row adaptation. Inherited pretraining unknown.",
    )


def evaluate(answers, votes, pool):
    results = []
    for a in answers:
        layout, key = a["case"].split("__")
        t, condition = key.split("_", 1)
        if t == "qa":
            no, q, view = condition.split("_", 2)
            ident = f"qa_{no}_{q}"
        else:
            no, view = condition.split("_", 1)
            ident = "book_" + no
        ref = pool[ident]
        assert ref["kind"] == t
        clear = a["clear"]
        natural = a["stop"] in c.STOP
        actual = 128 if t == "qa" else 640
        assert 1 <= a["steps"] <= actual and (natural or a["steps"] == actual)
        eligible = natural and clear and a["size"] <= actual
        if t == "qa":
            complete = eligible and normalized(a["answer"]) == normalized(ref["answer"])
            pair = ref["paired_group"]
            assert pair == int(no)
        else:
            assert bool(a["card"]) == (view == "normal")
            complete = (
                eligible
                and view == "normal"
                and votes[a["card"]]["grade"] == "coherent"
            )
            pair = c.digest(ref["group"])
        results.append(
            dict(
                arm=a["arm"],
                case=a["case"],
                layout=layout,
                key=ident,
                task=t,
                view=view,
                unit=pair,
                steps=a["steps"],
                size=a["size"],
                clear=clear,
                stopped=natural,
                eligible=eligible,
                complete=complete,
                short=complete and max(a["size"], a["steps"]) <= 128,
                seconds=a["seconds"],
            )
        )
    return results


def vector(rows):
    order = sorted(rows, key=lambda v: v["key"])
    marks = np.array([int(r["complete"]) for r in order])
    keys = sorted({r["unit"] for r in order})
    assert len(order) == len({r["key"] for r in order})
    clusters = np.array(
        [[int(r["complete"]) for r in order if r["unit"] == k] for k in keys]
    )
    assert clusters.shape == ((2, 6) if len(marks) == 12 else (16, 2))
    return marks, clusters


def summary(rows):
    a, b = vector(rows)
    correct = {v["key"] for v in rows if v["complete"]}
    return dict(
        n=len(rows),
        complete=int(a.sum()),
        complete_at_128=sum(r["short"] for r in rows),
        paired=int(b.all(1).sum()) if len(rows) == 32 else None,
        stopped=sum(r["stopped"] for r in rows),
        decision_cap=sum(not r["stopped"] for r in rows),
        character_excess=sum(
            r["size"] > (128 if r["task"] == "qa" else 640) for r in rows
        ),
        readable=sum(r["clear"] for r in rows),
        eligible=sum(r["eligible"] for r in rows),
        steps=sum(r["steps"] for r in rows),
        characters=sum(r["size"] for r in rows),
        seconds=sum(r["seconds"] for r in rows),
        previous=sum("qa_" + k in correct for k in PRIOR[rows[0]["layout"]])
        if len(rows) == 32
        else None,
    )


def decision(groups):
    q = groups["proportional/normal"]
    erased = {
        k: max(
            groups[k + "/" + v + "_blank"]["complete"] for v in ("passage", "question")
        )
        for k in PRIOR
    }
    gaps = {k: groups[k + "/normal"]["complete"] - b for k, b in erased.items()}
    flags = dict(
        exact=q["complete"] >= 12,
        pairs=q["paired"] >= 4,
        readable=q["readable"] >= 24,
        long=groups["book/normal"]["complete"] >= 4,
        all_proportional=q["previous"] == 8,
        both_fixed=groups["fixed_cells/normal"]["previous"] == 2,
        erased=max(erased.values()) <= 2,
        gap=gaps["proportional"] >= 8,
    )
    return dict(gaps=gaps, criteria=flags, passed=all(flags.values()))


def diff(control, rows):
    a, b = vector(control)
    x, y = vector(rows)
    assert b.shape == y.shape
    n = len(y)
    indices = np.random.Generator(np.random.PCG64(SEED)).integers(0, n, size=(DRAWS, n))

    def calc(u, v, values):
        lower, upper = np.quantile(values[indices].mean(1), [0.025, 0.975])
        return dict(
            gains=int((v > u).sum()),
            losses=int((v < u).sum()),
            same_right=int(((u == 1) & (v == 1)).sum()),
            same_wrong=int(((u == 0) & (v == 0)).sum()),
            delta=float(values.mean()),
            lower=float(lower),
            upper=float(upper),
        )

    return dict(
        answers=calc(a, x, (y - b).mean(1)),
        pairs=calc(b.all(1), y.all(1), y.all(1) * 1 - b.all(1) * 1)
        if n == 16
        else None,
    )


def stats(rows):
    assert len(rows) == 864
    arms = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = "book" if r["task"] == "book" else r["layout"]
        arms[r["arm"]][key + "/" + r["view"]].append(r)
    groups = {arm: {k: summary(v) for k, v in a.items()} for arm, a in arms.items()}
    assert len(groups) == 4 and all(len(g) == 8 for g in groups.values())
    return dict(
        groups=groups,
        decision={k: decision(v) for k, v in groups.items()},
        compared={
            arm: {k: diff(arms["original"][k], rows) for k, rows in arms[arm].items()}
            for arm in s.ARMS[1:]
        },
    )


def main(pin):
    t = s.begin("result")
    receipt, answers, votes, pool = load(pin)
    bound = receipt["bindings"] | s.bind(
        s.path("review"), s.R / "grade.py", ink.R / "study.py", c.E / "training.json"
    )
    overlap = exposure(pool)
    rows = evaluate(answers, votes, pool)
    result = stats(rows)
    current = c.rows(PARSED, rows)
    s.publish(
        "result",
        t,
        bound,
        review=pin,
        private=current,
        prior_fields=overlap,
        keys=KEYS,
        sources=[CMRC, BOOKS],
        draws=DRAWS,
        seed=SEED,
        **result,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
