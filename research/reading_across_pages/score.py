"""Whole-bundle measures. Gold titles and wording require a joint output release."""

from __future__ import annotations

from collections import Counter
import math
import re
import string
import os
from time import perf_counter
import sys

import numpy as np
import pyarrow.parquet as pq

from research.stream_legend import sha, write
from research.stream_exam_kit import save_rows, load_rows
from . import data, emit, paper, seal

OUT = data.PUB / "result.json"
ITEMS = data.PRIVATE / "scores.jsonl.gz"
REPS = 10000
CATEGORIES = ("exact", "f1", "correct_pair", "recall", "joint")
DELETE = str.maketrans("", "", string.punctuation)
CONTROL = frozenset(("yes", "no", "noanswer"))


def normalize(text):
    """HotpotQA evaluator v1, English answer convention."""
    spaced = re.sub(r"\b(?:the|an|a)\b", " ", text.lower().translate(DELETE))
    return " ".join(spaced.split())


def lexical(answer, expected):
    if answer is None:
        return 0, 0.0
    a, b = normalize(answer), normalize(expected)
    em = int(a == b)
    if not em and CONTROL.intersection((a, b)):
        return 0, 0.0
    x, y = a.split(), b.split()
    z = sum((Counter(x) & Counter(y)).values())
    return em, (2 * z) / (len(x) + len(y)) if z else 0.0


def _gold(pin, roster):
    """These fields are first opened by score(), after verification of both complete arms."""
    seal.verify(pin)
    path = data.files()[-1]
    names = ("id", "context", "question", "answer", "type", "supporting_facts.title")
    pf = pq.ParquetFile(path)

    def examples():
        for batch in pf.iter_batches(batch_size=128, columns=list(names), use_threads=False):
            yield from batch.to_pylist()

    for original, ref in zip(examples(), roster, strict=True):
        uid = original["id"]
        question = original["question"]
        pages = data.documents(original["context"])
        assert uid == ref["id"] and data.fingerprint(question, pages) == ref["source"]
        titles = tuple(sorted(set(original["supporting_facts"]["title"])))
        ids = data.support([title for title, _ in pages], titles)
        goal = original["answer"]
        standard = normalize(goal)
        present = [
            i for i, (x, y) in enumerate(pages) if bool(standard) and standard in normalize(x + " " + y)
        ]
        yield dict(
            id=uid,
            kind=original["type"],
            answer=goal,
            boolean=standard in {"yes", "no"},
            pair=ids,
            cluster=titles,
            seen_question=ref["seen_question"],
            seen_body=ref["seen_body"],
            index_body=ref["index_body"],
            present=present,
        )


def measure(call, datum, indexed=True):
    exact, f = lexical(call["text"], datum["answer"])
    z = set(call["chosen"])
    common = dict(
        exact=exact,
        f1=f,
        issue=bool(call["issue"]),
        contains=bool(z.intersection(datum["present"])),
        windows=call["address"]["windows"] if call["address"] else 0,
    )
    if indexed:
        pair = datum["pair"]
        n = len(z.intersection(pair)) if pair is not None else 0
        common.update(correct_pair=int(n == 2), joint=int(n == 2 and exact), recall=n / 2.0)
    return common


def column(rows, arm, name):
    return np.array([r["scores"][arm][name] for r in rows], dtype=float)


def summarize(rows):
    if not rows:
        return dict(size=0)
    stats = {}
    for arm in emit.LAYERS:
        record = rows[0]["scores"][arm]
        stats[arm] = {k: math.fsum(column(rows, arm, k)) for k in record}
    return dict(
        size=len(rows),
        scores=stats,
        boolean=sum(r["boolean"] for r in rows),
        support_groups=len(set(tuple(r["cluster"]) for r in rows)),
        valid_titles=sum(r["assigned"] for r in rows),
        contains=sum(r["contained"] for r in rows),
    )


def interval(rows, cluster, draws=REPS):
    # Do not recompute predictions or choose a threshold during resampling.
    # Retain the question-weighted mean even in the article cluster resample.
    names = [(arm, key) for arm in emit.LAYERS for key in CATEGORIES if key in rows[0]["scores"][arm]]
    values = np.stack([column(rows, a, k) for a, k in names], axis=1)
    keys = {}
    codes = np.array(
        [
            keys.setdefault(tuple(r["cluster"]) if cluster else row, len(keys))
            for row, r in enumerate(rows)
        ],
        np.int32,
    )
    n = len(keys)
    totals = np.zeros((n, values.shape[1]))
    np.add.at(totals, codes, values)
    units = np.bincount(codes, minlength=n).astype(float)
    rng = np.random.Generator(np.random.PCG64(data.SEED))
    samples = []
    for start in range(0, draws, 128):
        count = min(128, draws - start)
        chosen = rng.integers(n, size=(count, n))
        idx = chosen + np.arange(count)[:, None] * n
        occurrences = np.bincount(idx.ravel(), minlength=n * count).reshape(count, n).astype(float)
        samples.append((occurrences @ totals) / (occurrences @ units)[:, None])
    curve = np.vstack(samples)

    def info(x, y):
        output = dict(mean=float(np.mean(x)), interval=np.percentile(y, [2.5, 97.5]).tolist())
        output.update(
            positive=int((x > 0).sum()), negative=int((x < 0).sum()), equal=int((x == 0).sum())
        )
        return output

    scores = {a: {} for a in emit.LAYERS}
    gap = {k: {} for k in emit.LAYERS[1:]}
    for i, (arm, k) in enumerate(names):
        scores[arm][k] = info(values[:, i], curve[:, i])
        if arm != "linked":
            j = names.index(("linked", k))
            gap[arm][k] = info(values[:, j] - values[:, i], curve[:, j] - curve[:, i])
    return dict(units=n, questions=len(rows), scores=scores, linked_minus=gap)


def decision(primary, seconds):
    stats = primary["scores"]["linked"]
    comparisons = primary["linked_minus"]
    checks = dict(
        individual_pair=comparisons["individual"]["correct_pair"]["interval"][0] > 0,
        individual_f1=comparisons["individual"]["f1"]["interval"][0] > 0,
        unindexed_f1=comparisons["all"]["f1"]["mean"] > 0,
        erased_f1=comparisons["erased"]["f1"]["interval"][0] > 0,
        retained=comparisons["all"]["exact"]["interval"][0] >= -0.03 - 1e-12,
        absolute_pair=stats["correct_pair"]["mean"] >= 0.5,
        absolute_answers=stats["exact"]["mean"] >= 0.25,
    )
    return dict(
        checks=checks,
        evidence=bool(checks["individual_pair"] and checks["individual_f1"]),
        quality=all(checks.values()),
        ratio=seconds["all"]["seconds"] / seconds["linked"]["seconds"],
        faster=seconds["all"]["seconds"] > seconds["linked"]["seconds"],
        recommend=all(checks.values()) and seconds["all"]["seconds"] > seconds["linked"]["seconds"],
    )


def collection(rows, timing):
    primary = interval(rows, False)
    questions = [r for r in rows if not r["seen_question"]]
    counts = summarize(rows)
    return dict(
        all=counts,
        by_type={
            k: summarize([r for r in rows if r["kind"] == k]) for k in sorted({r["kind"] for r in rows})
        },
        comparison_answers=summarize([r for r in rows if r["boolean"]]),
        other_answers=summarize([r for r in rows if not r["boolean"]]),
        fresh_questions=summarize(questions),
        fresh_intervals=primary
        if len(rows) == len(questions)
        else interval(questions, False)
        if questions
        else None,
        no_complete_body=summarize([r for r in questions if not (r["seen_body"] or r["index_body"])]),
        primary=primary,
        clustered=interval(rows, True),
        decision=decision(primary, timing),
    )


def main(pin):
    start = perf_counter()
    root = data.src.bounds(10, False)
    os.umask(0o077)
    if OUT.exists() or ITEMS.exists():
        raise FileExistsError("Keep the signed scores")
    digest = sha(__file__)
    spec = seal.verify(pin)
    b = spec["binding"]
    roster = paper.requests(data.verify(b["pins"][0]))
    _, priority = paper.verify(b["pins"][1])
    # Both output sets have passed the original page and address replay.
    answers = {d["id"]: d for d in _gold(pin, roster)}
    assert len(answers) == data.N_DEV
    all_rows = []
    result = {}
    for view in emit.VIEWS:
        report = emit.confirmed(view, spec["receipts"][view], b)
        actual = load_rows(emit.paths(view)[1], report["rows"])
        summaries = []
        for (row, _), pred in zip(emit.order(view, roster, priority), actual, strict=True):
            assert pred["id"] == row["id"] and pred["source"] == row["source"]
            ref = answers[row["id"]]
            fields = {
                k: ref[k]
                for k in ("id", "kind", "cluster", "seen_question", "seen_body", "index_body", "boolean")
            }
            scores = {k: measure(pred["answers"][k], ref, k != "all") for k in emit.LAYERS}
            summaries.append(
                dict(
                    view=view,
                    **fields,
                    assigned=ref["pair"] is not None,
                    contained=bool(ref["present"]),
                    scores=scores,
                )
            )
        result[view] = collection(summaries, report["summary"]["timing"])
        print("scored", view, len(summaries), result[view]["decision"], flush=True)
        all_rows.extend(summaries)
    # Same question comparison in the same order as the original printed roster.
    shadow = {r["id"]: r["scores"] for r in all_rows if r["view"] == "digital"}
    pair = {}
    for method in emit.LAYERS:
        records = [
            (shadow[r["id"]][method], r["scores"][method]) for r in all_rows if r["view"] == "print"
        ]
        assert len(records) == data.COUNT
        pair[method] = {
            key: dict(
                digital=sum(a[key] for a, b in records),
                printed=sum(b[key] for a, b in records),
                gained=sum(b[key] > a[key] for a, b in records),
                lost=sum(a[key] > b[key] for a, b in records),
                retained=sum(a[key] == b[key] == 1 for a, b in records),
            )
            for key in ("exact", "correct_pair", "joint")
            if key in records[0][0]
        }
    assert sha(__file__) == digest and spec == seal.verify(pin)
    ledger = save_rows(ITEMS, all_rows)
    assert len(list(load_rows(ITEMS, ledger))) == data.COUNT + data.N_DEV
    cost = data.src.receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        OUT,
        dict(
            views=result,
            matched=pair,
            freeze=pin,
            ledger=ledger,
            code=digest,
            seed=data.SEED,
            draws=REPS,
            transfer=bool(
                result["digital"]["decision"]["recommend"] and result["print"]["decision"]["quality"]
            ),
            cost=cost,
        ),
    )
    print("terminal", sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
