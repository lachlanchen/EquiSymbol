"""Grade exact numbers separately from recovery of the operation and values."""

from collections import Counter
import sys
import numpy as np
from equisymbol import number_places as g
from research.reading_quantities import grade as last, study as cu
from research.reading_quantities.grade import content
from research.answer_address import grade as prior
from research.variable_questions import data
from research.retained_answers import worked
from . import emit, study as s
from .study import c

VIEWS = ("pictured", "typed", "moved")
CLASSES = ("direct", "arithmetic")


def open_labels(pin):
    frozen = s.read("freeze", pin)
    d = s.read("read", frozen["read"])
    assert frozen["verified"] and frozen["course"] == d["course"]
    assert frozen["files"] == d["files"] and frozen["weights"] == d["weights"]
    for k in frozen["files"]:
        s.file(frozen, k)
    course = s.read("course", frozen["course"])
    refs = list(s.rows(course, "labels.gz"))
    n = course["details"]["rows"]
    assert frozen["outputs"] == len(s.ALL) * 3 * n + 929 and len(refs) == n
    return frozen, course, refs


def old_labels():
    a, _ = emit.prev.panels()
    measure, decoder = prior.drop.score_api()
    tests, _ = prior.drop.reference_rows(a, decoder)
    books = prior.paired.keys()
    earlier = emit.past.read("result", s.EARLIER)
    base = {
        (z["corpus"], z["i"]): z
        for z in emit.past.rows(earlier, "outcomes.gz")
        if z["view"] == "pictured"
    }
    assert len(base) == 887

    def grade(row):
        k = row["corpus"]
        i = row["i"]
        prev = base[k, i]
        assert (row["id"], row["group"]) == (prev["id"], prev["group"])
        gold = tests[i]["valid"] if k == "drop" else books[i][0]
        scores = {arm: prior.outcome(row, arm, gold, measure) for arm in s.ARMS}
        # The historical picture table used CUDA for the final reader. The
        # current series uses one CPU for every arm, including the control.
        scores["historical_gpu"] = prev["paired"]
        return scores

    return grade


def trials(frozen, course, refs):
    assign = old_labels()
    for row in s.rows(frozen, emit.LOG):
        i, k = row["i"], row["corpus"]
        shell = {f: row[f] for f in ("i", "corpus", "group", "view", "id")}
        if k == "switch":
            ref = refs[i]
            assert row["id"] == ref["id"] and ref["i"] == i
            other = refs[row["mate"]]
            assert ref["values"] == other["values"]
            label = ref["label"]
            op, a, b, y = label
            text = g.decimal(y)
            wrong = g.decimal(other["label"][-1])
            assert wrong != text
            points = [p[2] for p in row.get("points", [])]
            if row["view"] == "typed" and not row.get("error"):
                assert points == ref["values"]
            fields = {}
            for arm in s.ALL:
                out, got, status = content(row, arm)
                values = [a] if op == g.READ else [a, b]
                supported = (
                    got == text
                    and status == g.NAMES[op]
                    and sorted(p["units"] for p in out["operands"]) == values
                )
                fields[arm] = dict(
                    hit=int(got == text),
                    supported=int(supported),
                    swapped=int(got == wrong),
                    packet=out["output"]["packet"] if out else None,
                    status=status,
                )
            yield dict(
                shell,
                mate=row["mate"],
                operation=g.NAMES[op],
                category="direct" if op == g.READ else "arithmetic",
                ocr=points == ref["values"],
                kind=data.pair_type(op, other["label"][0]),
                fields=fields,
            )
        elif k == "report":
            responses = {}
            for arm in s.ARMS:
                out, text, status = content(row, arm)
                exact = (
                    status == "decline"
                    if worked.EXPECTED[i] is None
                    else text == worked.EXPECTED[i]
                )
                responses[arm] = dict(
                    text=text,
                    status=status,
                    exact=int(exact),
                    packet=out["output"]["packet"] if out else None,
                )
            yield dict(shell, fields=responses)
        else:
            yield dict(shell, fields=assign(row))


def metric(items, arm):
    singles = [a["fields"][arm] for a in items]
    pairs = list(zip(singles[::2], singles[1::2], strict=True))
    both = [x["hit"] * y["hit"] for x, y in pairs]
    result = dict(
        n=len(singles),
        pairs=len(pairs),
        hits=sum(x["hit"] for x in singles),
        supported=sum(x["supported"] for x in singles),
        both=sum(both),
        justified=sum(x["supported"] * y["supported"] for x, y in pairs),
        reverse=sum(x["swapped"] * y["swapped"] for x, y in pairs),
        stable=sum(
            x["packet"] is not None and x["packet"] == y["packet"] for x, y in pairs
        ),
        decisions=dict(Counter(x["status"] for x in singles)),
    )
    return result, both, [x["swapped"] * y["swapped"] for x, y in pairs]


def decisions(qualified, score, effects, retain):
    ready = dict(qualified=qualified)
    for kind in s.GROUPS:
        p = score["pictured"]["groups"][kind]
        ready[kind + "-floor"] = 3 * p["cloze"]["both"] >= p["cloze"]["pairs"]
        for k in (*s.PILOTS, "moved", "reverse"):
            label = kind + "-" + k
            if kind == "calculation" and k in s.PILOTS:
                ready[label] = (
                    20 * (p["cloze"]["both"] - p[k]["both"]) >= -p[k]["pairs"]
                )
            else:
                ready[label] = effects[kind][k]["ci"][0] > 0
    for v in ("typed", "pictured"):
        for cat in CLASSES:
            z = score[v]["questions"][cat]["cloze"]
            ready[v + "-" + cat] = 5 * z["hits"] >= 3 * z["n"]
    for k, r in retain.items():
        ready["keep-" + k] = 20 * (r["cloze"] - r["retained"]) >= -r["n"]
    return dict(release=all(ready.values()), requirements=ready)


def score_pairs(rows, counts):
    scores, raw = {}, {}
    for v in VIEWS:
        cases = [r for r in rows if r["corpus"] == "switch" and r["view"] == v]
        groups, questions = {}, {}
        assert [x["i"] for x in cases] == list(range(len(cases)))
        assert [x["kind"] for x in cases] == [
            k for k in s.GROUPS for _ in range(counts[k] * 2)
        ]
        for x, y in zip(cases[::2], cases[1::2], strict=True):
            assert (
                x["mate"] == y["i"] and x["i"] == y["mate"] and x["group"] == y["group"]
            )
        for k in s.GROUPS:
            subset = [x for x in cases if x["kind"] == k]
            group = {}
            for arm in s.ALL:
                group[arm], raw[v, k, arm], flipped = metric(subset, arm)
                if v == "pictured" and arm == "cloze":
                    raw[v, k, "reverse"] = flipped
            groups[k] = group
        for k in CLASSES:
            subset = [r for r in cases if r["category"] == k]
            questions[k] = {}
            for arm in s.ALL:
                obs = [x["fields"][arm] for x in subset]
                questions[k][arm] = dict(
                    n=len(obs),
                    hits=sum(z["hit"] for z in obs),
                    supported=sum(z["supported"] for z in obs),
                    actions=dict(Counter(z["status"] for z in obs)),
                )
        aggregate = {}
        for arm in s.ALL:
            stats = [groups[k][arm] for k in s.GROUPS]
            aggregate[arm] = dict(
                both=sum(r["both"] for r in stats),
                pairs=len(cases) // 2,
                pooled=sum(r["both"] for r in stats) / (len(cases) // 2),
                macro=sum(r["both"] / r["pairs"] for r in stats) / 3,
            )
        scores[v] = dict(
            groups=groups,
            questions=questions,
            summary=aggregate,
            correct_numbers=sum(int(t["ocr"]) for t in cases),
        )
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    effects = {}
    for k in s.GROUPS:
        count = counts[k]
        draw = rng.integers(0, count, (10000, count))
        x = raw["pictured", k, "cloze"]
        effects[k] = {
            ref: last.comparison(
                x,
                raw["moved", k, "cloze"] if ref == "moved" else raw["pictured", k, ref],
                draw,
            )
            for ref in (*s.PILOTS, "moved", "reverse")
        }
    return scores, effects


def compute(rows, course):
    prior = cu.read("result", cu.read("check", s.CHECK)["result"])
    retained = prior["retention"]
    for name, rec in retained.items():
        sub = [z for z in rows if z["corpus"] == name]
        assert len(sub) == rec["n"]
        rec["cloze"] = sum(int(z["fields"]["cloze"]["em"]) for z in sub)
    assert sum(r["n"] for r in retained.values()) == 887
    scores, effects = score_pairs(rows, course["coverage"]["test"]["selected"])
    decision = decisions(course["qualification"], scores, effects, retained)
    examples = {}
    for row in rows:
        if row["corpus"] == "report":
            r = row["fields"]["cloze"]
            examples.setdefault(row["group"] + "-" + row["view"], []).append(r)
    assert len(examples) == 6 and all(len(v) == 7 for v in examples.values())
    return dict(
        scores=scores,
        contrasts=effects,
        retention=retained,
        decision=decision,
        example=examples,
    )


def main(pin):
    tick, b = s.begin(
        "result",
        s.path("read"),
        s.path("course"),
        s.path("freeze"),
        prior.s.R / "grade.py",
        prior.calc.R / "grade.py",
        prior.bp.R / "grade.py",
        emit.past.path("result"),
        emit.past.R / "worked.py",
    )
    f, course, refs = open_labels(pin)
    ledger = list(trials(f, course, refs))
    assert len(ledger) == 3 * len(refs) + 929
    report = compute(ledger, course)
    print(report["scores"]["pictured"]["summary"], report["decision"], flush=True)
    k = "outcomes.gz"
    s.finish(
        "result",
        tick,
        b,
        freeze=pin,
        files={k: c.rows(s.W / k, ledger)},
        seed=s.SEED,
        draws=10000,
        verified=True,
        **report,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
