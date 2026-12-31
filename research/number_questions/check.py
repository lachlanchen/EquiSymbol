"""Reconstruct scores from the returned packet texts and original ID relationships."""

from collections import defaultdict
import sys
from zipfile import ZipFile
import numpy as np
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from research.paragraph_arithmetic import grade as evaluator
from . import study as s


def open_reply(z, packet):
    data = z.read(packet)
    if s.c.digest(data) != packet:
        raise ValueError("Answer hash mismatch")
    reply = Carrier.receive(lexicon(), data)
    assert not reply.corrections
    return None if reply.unidentified else "".join(reply.characters)


def boot(selected, topic, observed):
    if not selected:
        assert observed is None
        return 0
    names = list(dict.fromkeys(x["article"] for x in selected))
    a = np.array([[topic(x), 1] for x in selected])
    pos = np.array([names.index(x["article"]) for x in selected])
    matrix = np.stack([a[pos == i].sum(axis=0) for i in range(len(names))])
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    values = []
    for _ in range(100):
        pick = rng.choice(len(names), (100, len(names)), replace=True)
        weights = np.apply_along_axis(np.bincount, 1, pick, minlength=len(names))
        t = weights @ matrix
        values.extend((t[:, 0] / t[:, 1]).tolist())
    lo, hi = np.percentile(values, [2.5, 97.5])
    assert np.allclose(
        [a[:, 0].mean(), lo, hi],
        [observed[k] for k in ("change", "lo", "hi")],
        atol=1e-12,
        rtol=0,
    )
    return 1


def inspect_group(blocks, where, data):
    rows = list(filter(where, data))
    assert blocks["n"] == len(rows)
    n = 0
    for view in s.TYPES:
        for mode in s.RULES:
            obj = blocks[view if mode == "ordinary" else view + "_" + mode]
            assert obj["hits"] == sum(x[view][mode]["hit"] for x in rows)
            if rows:
                assert (
                    abs(obj["f1"] - np.mean([x[view][mode]["f1"] for x in rows]))
                    < 1.0e-12
                )
            if mode != "ordinary":
                n += boot(
                    rows,
                    lambda x: x[view]["ordinary"]["hit"] - x[view][mode]["hit"],
                    blocks[view + "_over_" + mode],
                )
    return n + boot(
        rows,
        lambda x: x["pictured"]["ordinary"]["hit"] - x["typed"]["ordinary"]["hit"],
        blocks["picture_over_typed"],
    )


def samples(blocks, data):
    assert blocks["n"] == len(data)
    keys = ("both", "neither", "changed", "match", "swapped")
    n = 0
    for view in s.TYPES:
        if data:
            for k in keys:
                assert blocks[view][k] == sum(x[view][k] for x in data)
        n += boot(
            data,
            lambda x: (x[view]["match"] - x[view]["swapped"]) * 0.5,
            blocks[view]["assignment"],
        )
        n += boot(data, lambda x: x[view]["both"], blocks[view]["joint"])
    return n + boot(
        data,
        lambda x: x["pictured"]["both"] - x["typed"]["both"],
        blocks["picture_over_typed"],
    )


def main(pin):
    t, b = s.start(
        "verification",
        s.path("result"),
        s.R / "check.py",
        s.prev.R / "grade.py",
        s.c.check(s.prev.W / "evaluator.orig", s.prev.METRIC),
    )
    reports = s.signed("result", pin)
    rel = s.signed("freeze", reports["freeze"])
    rows = list(s.rows(reports, "scores.gz"))
    known = list(s.rows(reports, "pairs.gz"))
    score, decoder = evaluator.score_api()
    groups = defaultdict(list)
    families = defaultdict(list)
    for v in s.TYPES:
        actual = s.signed(v, rel["views"][v])
        reviewed = 0
        with ZipFile(s.file(actual, v + ".zip")) as images:
            for x, row in zip(rows, s.rows(actual, v + ".gz"), strict=True):
                assert row["id"] == x["id"]
                for rule in s.RULES:
                    output = x[v][rule]
                    text = (
                        None
                        if not row["trace"]
                        else open_reply(
                            images, row["trace"]["answers"][rule]["output"]["packet"]
                        )
                    )
                    assert output["text"] == text
                    accepted = (
                        [(0.0, 0.0)]
                        if text is None
                        else [(0.0, 0.0)] + [score(text, ans) for ans in x["valid"]]
                    )
                    em, f = zip(*accepted)
                    assert output["hit"] == max(em) and output["f1"] == max(f)
                reviewed += 1
            assert reviewed == 947
    questions = [q for d in s.raw().values() for q in d["qa_pairs"]]
    for i, q in enumerate(questions):
        row = rows[i]
        assert q["query_id"] == row["id"]
        v = [
            list(decoder(ans)[0])
            for ans in [q["answer"], *(q.get("validated_answers") or [])]
        ]
        assert [x for x in v if x and x[0].strip()] == row["valid"]
        base = q["query_id"].partition("_")[0]
        groups[(row["article"], base)].append(i)
        families[base].append(i)
    assert reports["groups"] == sum(len(g) > 1 for g in groups.values())
    for v in s.TYPES:
        assert reports["repeated"][v] == sum(
            len(g) > 1 and all(rows[i][v]["ordinary"]["hit"] == 1 for i in g)
            for g in families.values()
        )
    selected = []
    for ids in groups.values():
        candidates = [
            (i, j)
            for i in ids
            for j in ids
            if i < j
            and rows[i]["valid"]
            and rows[j]["valid"]
            and evaluator.clean(questions[i]["question"])
            != evaluator.clean(questions[j]["question"])
            and not any(
                score(x, y)[0] or score(y, x)[0]
                for x in rows[i]["valid"]
                for y in rows[j]["valid"]
            )
        ]
        if candidates:
            selected.append(min(candidates))
    assert sorted(selected) == [(r["i"], r["j"]) for r in known]
    for k in known:
        a, d = rows[k["i"]], rows[k["j"]]
        assert k["numbers"] == (a["type"] == d["type"] == "number")
        for v in s.TYPES:
            match = swapped = 0
            for u, o in ((a, d), (d, a)):
                p = u[v]["ordinary"]
                match += p["hit"]
                if p["text"] is not None:
                    swapped += int(any(score(p["text"], g)[0] for g in o["valid"]))
            assert k[v]["match"] == match and k[v]["swapped"] == swapped
            assert k[v]["both"] == (match == 2) and k[v]["neither"] == (match == 0)
            assert k[v]["changed"] == (
                None not in (a[v]["ordinary"]["text"], d[v]["ordinary"]["text"])
                and a[v]["ordinary"]["text"] != d[v]["ordinary"]["text"]
            )
    intervals = sum(
        inspect_group(reports[name], test, rows)
        for name, test in [
            ("all", lambda x: True),
            ("absent", lambda x: x["absent"]),
            ("new", lambda x: x["unseen"]),
            ("numerical", lambda x: x["type"] == "number"),
        ]
    )
    intervals += samples(reports["comparisons"], known) + samples(
        reports["number_pairs"], [r for r in known if r["numbers"]]
    )
    s.finish(
        "verification",
        t,
        b,
        result=pin,
        verified=True,
        replies=6 * len(rows),
        contrasts=len(known),
        intervals=intervals,
        qualified=reports["qualified"],
        serving=reports["serving"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
