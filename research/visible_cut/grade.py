"""Compare the same intact articles and recompute hits against publisher addresses."""

import sys
import numpy as np
from research.press_test import cmrc, review, grade
from .study import s, c, R, P, FORMS, DIRECT, read, reopen, start, finish, file


def difference(now, old, selection):
    assert len(now) == len(old) == 192
    for a, b in zip(now, old, strict=True):
        assert (a["article"], a["question"]) == (b["article"], b["question"])
    x = grade.values(now)
    y = grade.values(old)
    delta = x - y
    samples = delta[selection].mean(1)
    return dict(
        pairs=int(x.sum()),
        earlier=int(y.sum()),
        gains=int(sum(delta == 1)),
        losses=int(sum(delta == -1)),
        delta=float(delta.mean()),
        interval=np.quantile(samples, [0.025, 0.975]).tolist(),
    )


def reviewed(row, page, meta, original, asked, gold):
    result = row["record"]
    form = row["form"]
    src = result["fields"].get("source", {}).get("boxes", [])
    raw = dict(
        form=form,
        route="highlight",
        seconds=row["seconds"],
        frame=row["frame"],
        source=src,
        boxes=result["boxes"],
        interval=result.get("location", {}).get("answer"),
        status="quoted" if result["complete"] else "rejected",
        stop=result["stop"],
        complete=result["complete"],
        text=result["copy"],
    )
    text = page["passage"]
    q = next(z for z in original["qas"] if z["id"] == asked["id"])
    assert original["context"] == text and q["question"] == asked["q"]
    if form in DIRECT:
        assert not src or len(src) == len(text)
        area = src if src else meta["areas"]["typed"]
    else:
        area = meta["areas"][form]
    outcome = grade.gloss(text, area, gold, raw)
    first = q["answers"][0]
    a = first["answer_start"]
    b = a + len(first["text"])
    assert text[a:b] == first["text"]
    hit, top, score, support = review.inspect(q, raw, text, review.Page(area), (a, b))
    assert hit == outcome["hit"] and top == outcome["first"]
    assert abs(score - outcome["ordered"]) < 1e-12
    assert support == tuple(
        outcome[k] for k in ("cells", "visible", "first_marks", "present", "support")
    )
    return dict(outcome, arm=form, article=row["id"], question=asked["id"])


def decide(tapes, counts, summary, deltas):
    return dict(
        identity=tapes == 192,
        reversible=all(counts[k] == summary[k]["complete"] for k in FORMS),
        typed=all(summary[k]["hit_pairs"] >= 45 for k in DIRECT),
        pictures=all(deltas[k]["pairs"] >= deltas[k]["earlier"] - 2 for k in s.PHOTOS),
    )


def main(pin, previous):
    t, b = start(
        "result",
        R / "grade.py",
        file("seal"),
        s.R / "grade.py",
        s.R / "review.py",
        s.path("review"),
    )
    checks = read("seal", pin)
    assert checks["calls"] == 1152 and checks["verified"]
    written = read("write", checks["write"])
    c.check(P / "outputs.zip", written["files"]["outputs.zip"])
    original = s.read("review", previous)
    assert original["verified"]
    old = s.read("result", original["result"])
    assert old["source"] == checks["reservation"] == written["reservation"]
    controls = s.records(old, "grades.gz")
    data, docs = s.inputs(old["source"])
    answers = s.records(data, "answers.gz")
    publisher = {
        p["id"]: p
        for a in c.read(c.check(s.DEV, s.CHECKS[s.DEV]))["data"]
        for p in a["paragraphs"]
    }
    issued = iter(reopen(written))
    grouped = {k: [] for k in FORMS}
    for page, meta in zip(docs, answers, strict=True):
        assert page["id"] == meta["id"]
        for q, gold in zip(page["questions"], meta["questions"], strict=True):
            for k in FORMS:
                response = next(issued)
                assert response["id"] == page["id"] and response["form"] == k
                assert response["question"] == q["id"] == gold["id"]
                grouped[k].append(
                    reviewed(response, page, meta, publisher[page["id"]], q, gold)
                )
    assert next(issued, None) is None
    summary = {k: grade.public(v) for k, v in grouped.items()}
    draws = np.random.default_rng(20261230).integers(0, 96, (10000, 96))
    diffs = {
        k: difference(
            rows,
            [
                r
                for r in controls
                if r["arm"] == "transfer/" + ("typed" if k in DIRECT else k)
            ],
            draws,
        )
        for k, rows in grouped.items()
    }
    tests = decide(checks["tapes"], checks["replayed"], summary, diffs)
    scores = c.rows(P / "scores.gz", [z for v in grouped.values() for z in v])
    print(
        {k: (v["hit"], v["hit_pairs"]) for k, v in summary.items()}, tests, flush=True
    )
    finish(
        "result",
        t,
        b,
        seal=pin,
        prior=previous,
        scores=scores,
        calls=1152,
        articles=96,
        questions=192,
        summary=summary,
        differences=diffs,
        decision=tests,
        verified=True,
        available=all(tests.values()),
    )


if __name__ == "__main__":
    with cmrc.edition():
        main(*sys.argv[1:])
