"""Select by source identity with the old document, run, print and disjoint-answer screens."""

from collections import Counter
import sys
from research.reading_confirmation import reserve as r, exposure
from research.reading_confirmation.reserve import (
    first,
    old,
    load_rows,
    norm,
    remember,
    course,
    corpus,
    Both,
    FONTS,
    NAMES,
    uid,
)
from . import study as s
from .study import c


def limit(name):
    assert name[:2] in ("en", "zh")
    return 96 if name[:2] == "en" else 24


def select():
    raw = [(k, d, p, qa) for k in NAMES for d, p, qa in first.records(k)]
    overlaps, blocked, census = first.overlap(raw)
    earlier = [
        (r.inputs(s.FIRST), r.uid),
        (first.inputs(old.PREVIOUS), first.uid),
        (old.inputs(r.PREVIOUS), old.uid),
    ]
    print("earlier", len(overlaps), flush=True)
    meta = corpus.verified(r.POPULATION)
    rejected, hits = course(
        [p for k, d, p, qs in raw],
        load_rows(corpus.ROWS, meta["private"][corpus.ROWS.name]),
    )
    print("course", len(rejected), len(hits), flush=True)
    history = old.History(blocked)
    history.questions.update(rejected)
    for cohort, identify in earlier:
        remember(history, raw, cohort, identify)
    fonts = {k: Both(k) for k in FONTS}
    eligible = {k: [] for k in NAMES}
    counts = {k: Counter() for k in NAMES}
    for j, (k, d, p, qs) in enumerate(raw):
        count = counts[k]
        count["source"] += 1
        if j in overlaps:
            count["earlier"] += 1
        elif norm(d) in history.documents:
            count["prior_document"] += 1
        elif len(norm(p)) < old.RUN:
            count["short"] += 1
        elif history.overlaps(p):
            count["prior_run"] += 1
        elif j in hits:
            count["training_run"] += 1
        elif not fonts[k[:2]].supports(p):
            count["unsupported"] += 1
        else:
            eligible[k].append((uid(k, p), d, p, qs))
    x, y = [], []
    for k, rows in eligible.items():
        count = counts[k]
        count["eligible"] = len(rows)
        for u, d, p, qs in sorted(rows, key=lambda row: (s.enroll(row[0]), row[0])):
            count["visited"] += 1
            if norm(d) in history.documents or history.overlaps(p):
                count["overlap"] += 1
                continue
            choice = first.choose(p, qs, fonts[k[:2]], history.questions, count)
            if not choice:
                count["unpaired"] += 1
                continue
            questions, spans = choice
            texts = [q["question"] for q in questions]
            assert all(norm(q) not in history.questions for q in texts)
            x.append(
                dict(
                    key=k, id=u, document=c.digest(norm(d)), passage=p, questions=texts
                )
            )
            y.append(dict(key=k, id=u, ids=[q["id"] for q in questions], targets=spans))
            history.remember(d, p, texts)
            count["enrolled"] += 1
            if count["enrolled"] == limit(k):
                break
    return (
        x,
        y,
        counts,
        dict(
            census=census,
            earlier_printed=[len(r) for r, _ in earlier],
            training_questions=len(rejected),
            training_hits=len(hits),
        ),
    )


def main(pin):
    assert pin == s.RULE
    t, b = s.begin(
        "roster",
        s.ROOT / "roster.py",
        s.CP / "reserve.py",
        s.CP / "exposure.py",
        c.check(r.OUT, s.FIRST),
        c.check(exposure.PUBLIC, s.EARLY),
        c.check(r.X, c.read(r.OUT, s.FIRST)["inputs"]),
    )
    first.originals()
    exposure.verify(s.EARLY, s.FIRST)
    x, y, counts, prior = select()
    assert prior["earlier_printed"][0] == 288
    assert (
        len(x) == len(y) == len({a["document"] for a in x}) == len({a["id"] for a in x})
    )
    assert not set(a["id"] for a in r.inputs(s.FIRST)).intersection(a["id"] for a in x)
    assert len({norm(q) for a in x for q in a["questions"]}) == 2 * len(x)
    assert all(len(a["passage"]) + len(q) <= 960 for a in x for q in a["questions"])
    assert all(a["id"] == z["id"] for a, z in zip(x, y, strict=True))
    for name in NAMES:
        order = [(s.enroll(a["id"]), a["id"]) for a in x if a["key"] == name]
        assert order == sorted(order) and len(order) <= limit(name)
    prior.pop("census")
    s.end(
        "roster",
        t,
        b,
        counts=counts,
        prior=prior,
        selected=Counter(a["key"] for a in x),
        questions=c.rows(s.WORK / s.WORDS, x),
        targets=c.rows(s.WORK / s.REFERENCES, y),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
