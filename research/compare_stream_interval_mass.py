"""Paired comparison of interval and surface decisions at exactly the same saved weights."""

from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from collections import Counter, defaultdict
import sys
import numpy as np

from radial.stream_selection_base import lexicon
from research import grade_stream_visual_selection as grade
from research import audit_stream_visual_selection as audit
from research import check_stream_interval_mass as exhaustive
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, write, read
from research.emit_stream_inline import cpu, receipt

OUT = grade.OUT.parent / "comparison.json"
PRIVATE = grade.PRIVATE.parent / "pooled-scores"
SCRIPT = "research/compare_stream_interval_mass.py"


def replaced(old, changes):
    out = []
    changed = set()
    for i, (y, r) in enumerate(zip(old, changes, strict=True)):
        orig = y["arms"]["joint"]
        assert i == r["index"] and orig["source"] == r["reply"]["source"]
        result = r["reply"]
        if result["sha256"] != orig["sha256"]:
            changed.add(i)
            assert r["summary"]["occurrences"] > 1
        else:
            assert all(
                result[k] == orig[k]
                for k in (
                    "surface",
                    "left",
                    "right",
                    "coordinate",
                    "projection",
                    "anonymous",
                    "cells",
                    "stop",
                )
            )
        out.append({**y, "arms": {**y["arms"], "joint": result}})
    return out, changed


def aligned(articles, titles, old, early, changed):
    """Two records per question, sorted in source order. Compare every unchanged control."""
    qs = []
    subjects = []
    for a, b in zip(articles, old, strict=True):
        if a["arm"] != "joint" or a["index"] not in changed:
            assert a == b
        if a["arm"] == "joint":
            assert all(a[k] == b[k] for k in ("index", "doc", "arm", "task", "slot", "lang", "view"))
            qs.extend([dict(a, arm="pooled"), dict(b, arm="individual")])
    for a, b in zip(titles, early, strict=True):
        assert {**a, "hits": {}} == {**b, "hits": {}}
        for k, v in a["hits"].items():
            if k != "joint" or a["index"] + 3078 not in changed:
                assert b["hits"][k] == v
        subjects.append(dict(a, hits=dict(pooled=a["hits"]["joint"], individual=b["hits"]["joint"])))
    return qs, subjects


def paired(rows, predicate):
    groups = defaultdict(list)
    for r in rows:
        groups[r["doc"]].append(predicate(r))
    a, b = np.asarray([groups[i] for i in sorted(groups)], dtype=bool).transpose(2, 0, 1)
    n = len(groups)
    draws = np.random.Generator(np.random.PCG64(grade.SEED)).integers(n, size=(grade.N, n))

    def measure(u, v):
        x = grade.interval(u, v, draws)
        assert x == audit.interval(u, v, draws)
        return x

    def numbers(m):
        return dict(
            exact=int(m.sum()), both_or_all=int(m.all(1).sum()), neither_or_none=int((~m.any(1)).sum())
        )

    return dict(
        records=n,
        questions=int(a.size),
        pooled=numbers(a),
        individual=numbers(b),
        gains=int((a & ~b).sum()),
        losses=int((b & ~a).sum()),
        mean=measure(a.mean(1), b.mean(1)),
        both_or_all=measure(a.all(1), b.all(1)),
    )


def article_groups(qs, changed):
    out = {}
    for task in (grade.sources.FRESH, grade.sources.PREVIOUS):
        for lang in grade.sources.LANGS:
            for view in grade.marks.KINDS:
                rows = [r for r in qs if (r["task"], r["lang"], r["view"]) == (task, lang, view)]
                assert rows and len(rows) % 4 == 0
                new, prior = rows[::2], rows[1::2]
                result = dict(changes=sum(r["index"] in changed for r in new))
                for tag in ("exact", "normalized", "literal"):
                    result[tag] = paired(
                        [
                            dict(doc=r["doc"], values=(r[tag], p[tag]))
                            for r, p in zip(new, prior, strict=True)
                        ],
                        lambda x: x["values"],
                    )
                for arm, records in [("pooled", new), ("individual", prior)]:
                    result[arm] = dict(
                        collisions=sum(r["collision"] for r in records),
                        exact_with_unencoded=sum(r["exact"] and r["unencoded"] for r in records),
                        unencoded=sum(r["unencoded"] for r in records),
                        exact_needs_ink=sum(r["exact"] and r["needs_ink"] for r in records),
                        other=sum(r["other"] for r in records),
                    )
                assert result["changes"] >= result["exact"]["gains"] + result["exact"]["losses"]
                out.setdefault(task, {}).setdefault(lang, {})[view] = result
    return out


def titles(rows, changed):
    out = {}
    for group in sorted({x["group"] for x in rows}):
        for lang in ("all", *grade.sources.LANGS):
            choices = [x for x in rows if group == x["group"] and (lang == "all" or x["lang"] == lang)]
            if not choices:
                continue
            a = paired(choices, lambda v: (v["hits"]["pooled"], v["hits"]["individual"]))
            a["visible"] = sum(x["present"] for x in choices)
            a["changes"] = sum(x["index"] + 3078 in changed for x in choices)
            out.setdefault(group, {})[lang] = a
    return out


def main(freeze, surface, verifier, scores, review):
    start = perf_counter()
    cg = cpu()
    assert not OUT.exists() and not PRIVATE.exists()
    assert sha(grade.OUT) == scores and sha(audit.REPORT) == review
    official = read(grade.OUT)
    verified = read(audit.REPORT)
    assert official["freeze"] == verified["freeze"] == freeze and verified["scores"] == scores
    assert official["scorer"] == sha(grade.SCRIPT) and verified["script"] == sha(audit.SCRIPT)
    assert official["secondary"] == dict(decisions=surface, exhaustive=verifier)
    d, records = grade.trial.verify(freeze)
    pooled = exhaustive.verified(freeze, surface, verifier)
    chosen, changed = replaced(records, pooled)
    codec, joint = lexicon()
    old = list(load_rows(grade.ARTICLES, official["files"][grade.ARTICLES.name]))
    early = list(load_rows(grade.TITLES, official["files"][grade.TITLES.name]))
    assert grade.answers(old) == official["results"] and grade.by_title(early) == official["title"]
    qs, subjects = aligned(
        grade.passages(codec, joint, d, chosen), grade.titles(d, chosen, joint), old, early, changed
    )
    assert (
        len(qs) == 6156
        and len(subjects) == 2688
        and len(changed) == read(exhaustive.REPORT)["counts"]["strict"]
    )
    analysis = article_groups(qs, changed)
    title = titles(subjects, changed)
    required = {k: v["mixed"]["exact"]["both_or_all"] for k, v in analysis[grade.sources.FRESH].items()}
    passed = len(required) == 2 and all(r["lower"] > 0 for r in required.values())
    directions = Counter("title" if i >= 3078 else "passage" for i in sorted(changed))
    with TemporaryDirectory(dir=PRIVATE.parent) as temp:
        base = Path(temp)
        files = {
            name: save_rows(base / name, values)
            for name, values in [("articles.jsonl.gz", qs), ("titles.jsonl.gz", subjects)]
        }
        base.rename(PRIVATE)
    result = dict(
        freeze=freeze,
        pooled=surface,
        exhaustive=verifier,
        original=scores,
        verification=review,
        script=sha(SCRIPT),
        changes=dict(directions),
        files=files,
        results=analysis,
        title=title,
        condition=required,
        improved=passed,
        bootstrap=dict(draws=grade.N, seed=grade.SEED),
        runtime=receipt(cg, start),
    )
    write(OUT, result)
    print("paired", sha(OUT), len(changed), passed, required, result["runtime"])


if __name__ == "__main__":
    main(*sys.argv[1:])
