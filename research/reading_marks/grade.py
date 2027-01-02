"""Exact answers to all four visual questions on each underlying article."""

from collections import Counter
import sys
import numpy as np

from research.mixed_intervals import grade as base, study as mi
from research.mixed_quotes import grade as first, read, print_pages, study as photo
from . import emit, study as s
from .study import c

ARMS = tuple(reversed(s.LABELS)) + ("change", "read")
OUT = "grades.gz"
SEED = s.SEED + 1
CODE = [
    *emit.CODE,
    s.R / "grade.py",
    s.R / "reopen.py",
    mi.R / "grade.py",
    mi.R / "check.py",
    c.check(mi.path("check"), s.PREVIOUS),
    photo.R / "grade.py",
    "tests/test_reading_marks_results.py",
]


def archive(doc):
    audit = mi.read("check", s.PREVIOUS)
    earlier = mi.read("grade", audit["grade"])
    comparison = photo.read("result", earlier["reference"])
    assert doc["source"] == comparison["read"] == s.PRINTS
    old = list(mi.rows(earlier, base.SCORES))
    pages = list(photo.rows(photo.read("read", s.PRINTS), read.DATA))
    responses = list(s.rows(doc, emit.LOG))
    gold = list(
        photo.rows(photo.read("print", comparison["source"]), print_pages.LABELS)
    )
    assert len(responses) == 1352 and len(pages) == len(gold) == 676 and len(old) == 338
    return old, pages, responses, gold, earlier


def assess(prior, pages, answers, targets):
    i = prior["ordinal"]
    hits = []
    issued = []
    for printing in (0, 1):
        index = i * 2 + printing
        truth = targets[index]
        assert truth["mark"] == truth["printing"] == printing and truth["index"] == i
        assert truth["group"] == prior["family"] and truth["lang"] == prior["lang"]
        sheet = pages[index]
        assert sheet["photo"] == truth["photo"]
        where = first.true_position(truth, sheet)
        for j in (0, 1):
            rec = answers[2 * index + j]
            assert (
                rec["photo"] == sheet["photo"] and rec["i"] == index and rec["j"] == j
            )
            old = prior["hits"][2 * printing + j]
            row = {k: old[k] for k in ("change", "read")}
            issued.append(rec["arms"]["mixed"]["status"])
            for arm in s.LABELS:
                ok, strict = base.hits(
                    rec["arms"][arm], printing == j, truth, sheet, where
                )
                row[arm] = [int(ok), int(strict)]
            hits.append(row)
    return dict(
        lang=prior["lang"], family=prior["family"], ordinal=i, hits=hits, status=issued
    )


def summarize(rows):
    out = {}
    for k in ARMS:
        v = np.asarray([[item[k] for item in r["hits"]] for r in rows], dtype="i4")
        assert v.shape == (len(rows), 4, 2)
        out[k] = dict(**base.summarize(v[:, :, 0]), literal=base.summarize(v[:, :, 1]))
    return dict(
        arms=out,
        n=len(rows),
        linked=len({r["family"] for r in rows}),
        submitted=Counter(k for r in rows for k in r["status"]),
    )


def rates(items):
    return np.column_stack(
        (
            items.all(1),
            items[:, [0, 3]].mean(1),
            items[:, [1, 2]].mean(1),
            items.reshape(-1, 2, 2).all(2).mean(1),
            items.mean(1),
        )
    )


def intervals(rows):
    groups, inv = np.unique([r["family"] for r in rows], return_inverse=True)
    rng = np.random.Generator(np.random.PCG64(SEED))
    sample = rng.integers(len(groups), size=(10000, len(groups)))
    den = np.bincount(inv)[sample].sum(1)
    raw = {
        k: rates(np.asarray([[e[k][0] for e in r["hits"]] for r in rows])) for k in ARMS
    }
    results = {}
    for k in ARMS[1:]:
        d = raw["mixed"].astype(float) - raw[k]
        item = {}
        for col, line in zip(
            ("all4", "drawing", "words", "both", "all"), d.T, strict=True
        ):
            dist = np.bincount(inv, weights=line)[sample].sum(1) / den
            lo, hi = np.quantile(dist, [0.025, 0.975])
            item[col] = dict(
                gains=int(np.sum(line > 0)),
                losses=int(np.sum(line < 0)),
                delta=float(line.mean()),
                lower=float(lo),
                upper=float(hi),
            )
        results[k] = item
    return results


def criteria(full, changes, cuts):
    info = full["arms"]
    m = info["mixed"]
    return dict(
        **{k: changes[k]["all4"]["lower"] > 0 for k in ("words", "prior", "change")},
        drawings=m["drawing"] >= 338,
        words_answered=m["words"] >= 338,
        retained=m["drawing"] >= info["change"]["drawing"] - 0.05 * 676,
        verified=all(
            v.get("verified", 0) == v.get("answered", 0) > 0 for v in cuts.values()
        ),
    )


def main(pin):
    t, b = s.begin("grade", *CODE, c.check(s.path("reopen"), pin))
    audit = s.read("reopen", pin)
    doc = s.read("emit", audit["emit"])
    old, pages, answers, targets, reference = archive(doc)
    rows = [assess(r, pages, answers, targets) for r in old]
    assert [r["ordinal"] for r in rows] == list(range(len(old)))
    sections = {"all": summarize(rows)}
    for lang in sorted({r["lang"] for r in rows}):
        sections[lang] = summarize([r for r in rows if r["lang"] == lang])
    for k, d in sections.items():
        before = reference["sections"][k]
        assert all(d["arms"][a] == before["arms"][a] for a in ("change", "read"))
        assert d["n"] == before["n"] and d["linked"] == before["linked"]
    full = sections["all"]
    assert full["linked"] == 307 and full["n"] == 338
    comparisons = intervals(rows)
    gate = criteria(full, comparisons, audit["counts"])
    print(full, gate, flush=True)
    s.finish(
        "grade",
        t,
        b,
        reopen=pin,
        emit=audit["emit"],
        previous=s.PREVIOUS,
        files={OUT: c.rows(s.W / OUT, rows)},
        sections=sections,
        comparisons=comparisons,
        criteria=gate,
        eligible=all(gate.values()),
        draws=10000,
        seed=SEED,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
