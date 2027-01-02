"""Join only the verified region predictions to the sealed source and reference ledgers."""

import sys
from zipfile import ZipFile
import numpy as np
from research.mixed_quotes import grade as earlier, study as prior, read, print_pages
from research.marked_paragraphs import capture
from . import study as s, course, emit, reopen
from .study import c

ARMS = ("read", "before", "change", "writer", "after")
CODE = [
    *reopen.CODE,
    s.R / "grade.py",
    prior.R / "grade.py",
    c.check(prior.path("result"), s.RESULT),
    c.check(prior.path("check"), s.CHECK),
]
SCORES = "outcomes.gz"


def attainable(names, text):
    """Exact theoretical availability in this picture for the scoring comparison."""
    gold = earlier.compact(text)
    if not gold or "\ufffc" in gold:
        return False
    surface = "".join(names)
    assert len(surface) == len(names)
    if len(text) <= 128 and text in surface:
        return True
    # Remove no glyph ahead of normalization. Intervals crossing an unnamed
    # mark can never be an exact word answer.
    for part in surface.split("\ufffc"):
        for i in range(len(part)):
            for j in range(i + 1, min(len(part), i + 128) + 1):
                if earlier.compact(part[i:j]) == gold:
                    return True
    return False


def hits(q, drawing, gold, row, slot):
    if q["status"] != "answered":
        return False, False
    left, right = q["interval"]["start"], q["interval"]["stop"]
    if drawing:
        correct = (
            slot is not None
            and left == row["positions"][slot]
            and right == left + 1
            and q["text"] == "\ufffc"
        )
        return correct, correct
    a, b = q["text"], gold["answer"]
    return bool(earlier.compact(a)) and "\ufffc" not in a and earlier.compact(
        a
    ) == earlier.compact(b), a == b


def assess(key, comparison, pages, replies, targets, views, book):
    values = []
    caps = []
    for idx in range(2):
        i = 2 * key + idx
        original = comparison["pages"][idx]
        gold = targets[i]
        page = pages[i]
        assert gold["mark"] == gold["printing"] == idx and gold["index"] == key
        assert (
            comparison["family"] == gold["group"]
            and gold["photo"] == original["source"] == page["photo"]
        )
        slot = earlier.true_position(gold, page)
        raw = capture.get(views, page["page"]) if page.get("page") else None
        labels = reopen.labels(book, raw) if raw else []
        can = attainable(labels, gold["answer"])
        for j in range(2):
            record = replies[2 * i + j]
            prior_row = original["requests"][j]
            draw = j == idx
            assert (
                record["photo"] == page["photo"]
                and record["j"] == prior_row["j"] == j
                and draw == prior_row["drawing"]
            )
            bound = (
                (slot is not None and labels[page["positions"][slot]] == "\ufffc")
                if draw
                else can
            )
            arms = {}
            for name in ARMS:
                if name in ("read", "before"):
                    x = record["arms"][name]
                    correct, strict = hits(x, draw, gold, page, slot)
                    assert not correct or bound
                else:
                    item = prior_row["arms"][name]
                    correct, strict = item["exact"], item["literal"]
                arms[name] = [int(correct), int(strict)]
            values.append(arms)
            caps.append(int(bound))
    return dict(
        family=comparison["family"],
        lang=comparison["lang"],
        ordinal=key,
        possible=caps,
        hits=values,
    )


def summarize(a):
    complete = a.all(axis=1)
    return dict(
        all4=int(complete.sum()),
        both=int(a.reshape(-1, 2).all(axis=1).sum()),
        drawing=int(a[:, [0, 3]].sum()),
        words=int(a[:, [1, 2]].sum()),
        all=int(a.sum()),
    )


def tab(rows):
    groups = [r["family"] for r in rows]
    array = np.array([[[q[k] for q in r["hits"]] for k in ARMS] for r in rows])
    assert array.shape == (len(rows), len(ARMS), 4, 2)
    summary = {
        k: dict(**summarize(array[:, j, :, 0]), literal=summarize(array[:, j, :, 1]))
        for j, k in enumerate(ARMS)
    }
    return dict(
        n=len(rows),
        linked=len(set(groups)),
        arms=summary,
        possible=summarize(np.array([r["possible"] for r in rows])),
    )


def paired(rows):
    keys, indices = np.unique([r["family"] for r in rows], return_inverse=True)
    draws = np.random.default_rng(s.SEED).integers(len(keys), size=(10000, len(keys)))
    sizes = np.bincount(indices)[draws].sum(axis=1)
    out = {}

    def measurement(k):
        q = np.array([[h[k][0] for h in r["hits"]] for r in rows])
        return np.stack(
            [q.all(axis=1), q[:, [0, 3]].sum(axis=1) / 2, q[:, [1, 2]].sum(axis=1) / 2],
            axis=1,
        ).astype(float)

    source = measurement("read")
    for k in ARMS[1:]:
        delta = source - measurement(k)
        vals = {}
        for name, h in zip(("all4", "drawing", "words"), delta.T, strict=True):
            stats = np.bincount(indices, weights=h)
            lo, hi = np.percentile(stats[draws].sum(1) / sizes, [2.5, 97.5])
            vals[name] = dict(
                gains=int((h > 0).sum()),
                losses=int((h < 0).sum()),
                difference=float(h.mean()),
                low=float(lo),
                high=float(hi),
            )
        out[k] = vals
    return out


def main(pin):
    t, b = s.begin("grade", *CODE, c.check(s.path("reopen"), pin))
    audit = s.read("reopen", pin)
    doc = s.read("emit", audit["emit"])
    result = prior.read("result", s.RESULT)
    assert (
        prior.read("check", s.CHECK)["result"] == s.RESULT
        and result["read"] == doc["source"] == s.HELD
    )
    camera = prior.read("read", s.HELD)
    rows = list(prior.rows(camera, read.DATA))
    targets = list(
        prior.rows(prior.read("print", result["source"]), print_pages.LABELS)
    )
    reference = list(prior.rows(result, earlier.DETAIL))
    replies = list(s.rows(doc, emit.REPLIES))
    assert (
        len(rows) == len(targets) == 676
        and len(reference) == 338
        and len(replies) == 1352
    )
    book = course.Book(course.previous.marks.extend(course.previous.structure.tapes()))
    with ZipFile(prior.file(camera, read.PAGES)) as v:
        cases = [
            assess(i, old, rows, replies, targets, v, book)
            for i, old in enumerate(reference)
        ]
    sections = {"all": tab(cases)}
    for k in sorted(set(r["lang"] for r in cases)):
        sections[k] = tab([q for q in cases if q["lang"] == k])
    contrasts = paired(cases)
    all_ = sections["all"]["arms"]
    for name in ("writer", "after", "change"):
        assert all_[name]["all4"] == result["groups"]["all"]["arms"][name]["all4"]
    trained = all_[ARMS[0]]
    criteria = dict(
        complete=all(contrasts[k]["all4"]["low"] > 0 for k in ("change", "writer")),
        question=contrasts["before"]["all4"]["low"] > 0,
        words=trained["words"] >= 338,
        drawing=trained["drawing"] >= 338,
        retain=trained["drawing"] >= all_["change"]["drawing"] - 0.05 * 676,
        physical=audit["counts"]["verified"] == 2704,
    )
    print(trained, criteria, flush=True)
    s.finish(
        "grade",
        t,
        b,
        reopen=pin,
        emit=audit["emit"],
        reference=s.RESULT,
        check=s.CHECK,
        files={SCORES: c.rows(s.W / SCORES, cases)},
        sections=sections,
        comparisons=contrasts,
        criteria=criteria,
        eligible=all(criteria.values()),
        draws=10000,
        seed=s.SEED,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
