"""Compare free answer quality and physical reading on paired articles and pages."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys

import numpy as np
from rapidfuzz.distance import Levenshtein
from research import read_stream_flow as out
from research import grade_stream_reading_transfer as earlier
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows, save_rows

base = out.base
SCORE = base.PUBLIC / "result.json"
HERE = "research/grade_stream_flow.py"
FOLDER = base.DEVICE / "graded"
CONTRASTS = out.flow.POLICIES[:-1]
LANG = ("en", "zh")
N = 10000
SEED = 770806


def differences(delta):
    values = np.asarray(delta, dtype=np.float64)
    assert values.ndim == 1 and len(values)
    rng = np.random.Generator(np.random.PCG64(SEED))
    index = rng.integers(len(values), size=(N, len(values)))
    limits = np.percentile(values[index].mean(1), [2.5, 97.5])
    return dict(
        delta=float(values.mean()),
        interval=limits.tolist(),
        positive=int((values > 0).sum()),
        negative=int((values < 0).sum()),
        ties=int((values == 0).sum()),
    )


def paired(m):
    return {k: differences(np.asarray(m["learned"]) - np.asarray(m[k])) for k in CONTRASTS}


def edit(source, hyp):
    assert source
    actions = Levenshtein.editops(source, hyp)
    same = 0
    # Retention uses one optimal global alignment. It need not be unique.
    for tag, i, j, k, later in actions.as_opcodes():
        if tag == "equal":
            assert source[i:j] == hyp[k:later]
            same += source[i:j].count("\n")
    return dict(
        chars=len(source),
        edits=len(actions),
        cer=len(actions) / len(source),
        correct=int(source == hyp),
        breaks=source.count("\n"),
        returns=hyp.count("\n"),
        retained=same,
    )


def details(readings, labels):
    for row in readings:
        rid = row["id"]
        orig = labels[rid]
        for sensor in out.SENSORS:
            for method in out.flow.POLICIES:
                word = row["versions"][method + "-" + sensor]
                yield dict(
                    id=rid,
                    style=row["style"],
                    sensor=sensor,
                    method=method,
                    collection=orig["collection"],
                    **edit(orig["text"], word),
                )


def summarize(rows):
    total = {
        field: sum(r[field] for r in rows)
        for field in ("chars", "edits", "correct", "breaks", "returns", "retained")
    }
    return dict(
        **total,
        n=len(rows),
        micro=total["edits"] / total["chars"],
        macro=float(np.mean([r["cer"] for r in rows])),
    )


def sheet(rows, order):
    metrics = {}
    for sensor in out.SENSORS:
        sample = [r for r in rows if r["sensor"] == sensor]
        arm = {}
        values = {}
        for p in out.flow.POLICIES:
            data = [r for r in sample if r["method"] == p]
            assert [(r["id"], r["style"]) for r in data] == [(i, q) for i in order for q in out.STYLES]
            estimates = {
                style: summarize([r for r in data if r["style"] == style]) for style in out.STYLES
            }
            arm[p] = dict(versions=estimates, overall=summarize(data))
            values[p] = -np.array([r["cer"] for r in data]).reshape(len(order), 2).mean(1)
        metrics[sensor] = dict(arms=arm, reduction=paired(values))
    return metrics


def answers(scored, order):
    outliers = {}
    for sensor in out.SENSORS:
        outliers[sensor] = {}
        for style in out.STYLES:
            by_lang = {}
            for lang in LANG:
                idx = [k for k, v in order if v == lang]
                counters = {}
                a, b = {}, {}
                for m in out.flow.POLICIES:
                    rows = [
                        r
                        for r in scored
                        if r["arm"] == style + "-" + m + "-" + sensor and r["lang"] == lang
                    ]
                    assert [(r["id"], r["number"]) for r in rows] == [
                        (i, k) for i in idx for k in (0, 1)
                    ]
                    x = np.asarray([r["exact"] for r in rows]).reshape(-1, 2)
                    a[m] = x.mean(1)
                    b[m] = x.min(1)
                    counters[m] = dict(
                        n=len(rows),
                        exact=int(x.sum()),
                        both=int(x.min(1).sum()),
                        f1=float(np.mean([r["f1"] for r in rows])),
                        eos=sum(r["eos"] for r in rows),
                        clipped=sum(r["truncated"] for r in rows),
                    )
                by_lang[lang] = dict(answers=counters, change=paired(a), both=paired(b))
            outliers[sensor][style] = by_lang
    return outliers


def gates(fresh, tasks):
    improvements = fresh["line"]["reduction"]
    measured = tasks["line"]
    pages = all(m["interval"][0] > 0 for m in improvements.values())
    bilingual = all(row["change"]["camera"]["interval"][0] > 0 for row in measured["noisy"].values())
    retention = all(
        r["change"]["camera"]["delta"] >= -0.02 for bucket in measured.values() for r in bucket.values()
    )
    return dict(
        documents=pages,
        damaged_answers=bilingual,
        no_large_regression=retention,
        can_test_option=pages and retention,
    )


def labels(sealed):
    tag = read(base.RECEIPT)
    assert sha(base.RECEIPT) == sealed["preparation"]
    name = "held.jsonl.gz"
    gold = list(load_rows(base.SOURCE / name, tag["files"][name]))
    assert len(gold) == tag["held"]["documents"]
    assert all(r["id"] == i and base.h(r["text"]) == r["address"] for i, r in enumerate(gold))
    return gold


def run(pin):
    t = perf_counter()
    group = cpu()
    if not __debug__ or SCORE.exists() or FOLDER.exists():
        raise ValueError("Keep previous grading")
    sealed, asked, records = out.verify(pin)
    assert len(records["requests"]) == 5504 and len(asked) == 344
    unit = out.flow.Model.load(sealed["weights"])
    check = [out.interpret(unit, r) for r in [*asked, *records["sources"]]]
    for a, b in zip(check, records["boundaries"], strict=True):
        assert a["versions"] == b["versions"]
        assert [(r["at"], r["choice"]) for r in a["decisions"]] == [
            (r["at"], r["choice"]) for r in b["decisions"]
        ]
    query, batch = out.pool(check[: len(asked)], asked, out.old.lexicon()[0])
    assert records["requests"] == query and len(batch["read"]) == len(records["replies"])
    assert all(batch["read"][r["key"]] == r["prompt"] for r in records["replies"])
    gold = labels(sealed)
    _, articles, requests, previous, _ = out.prior.confirmed(out.ANONYMOUS, out.PROOF)
    refs = earlier.reference(articles)
    main = [r for r in articles if r["task"] == "read"]
    original = {r["id"]: dict(text=r["source"], collection=r["lang"]) for r in main}
    old_rows = list(details(records["boundaries"][: len(asked)], original))
    new_rows = list(details(records["boundaries"][len(asked) :], gold))
    for z in new_rows:
        if not z["chars"]:
            raise ValueError("No published text")
    order = [(r["id"], r["lang"]) for r in main]
    language = list(earlier.scores(query, articles, records["replies"], refs))
    previous_scores = list(
        earlier.scores(
            [
                q
                for q in requests
                if q["task"] == "read"
                and q["arm"]
                in ("typed", "clean-camera", "noisy-camera", "clean-projection", "noisy-projection")
            ],
            articles,
            previous,
            refs,
        )
    )
    original_scores = {
        lang: {
            m: sum(r["exact"] for r in previous_scores if r["lang"] == lang and r["arm"] == m)
            for m in ("typed", "clean-camera", "noisy-camera", "clean-projection", "noisy-projection")
        }
        for lang in LANG
    }
    fresh = sheet(new_rows, [r["id"] for r in gold])
    questions = answers(language, order)
    subset = {
        lang: sheet([r for r in old_rows if r["collection"] == lang], [j for j, z in order if z == lang])
        for lang in LANG
    }
    verdict = gates(fresh, questions)
    with TemporaryDirectory(dir=base.DEVICE) as tmp:
        path = Path(tmp)
        keep = {
            k: save_rows(path / (k + ".jsonl.gz"), v)
            for k, v in dict(older=old_rows, pages=new_rows, answers=language).items()
        }
        result = dict(
            freeze=pin,
            script=sha(HERE),
            earlier=sha(earlier.HERE),
            files=keep,
            bootstrap=dict(seed=SEED, repetitions=N),
            references=original_scores,
            documents=fresh,
            articles=subset,
            reading=questions,
            camera_failures=dict(Counter(r["error"] for r in records["sources"] if r["error"])),
            decision=verdict,
            cost=receipt(group, t),
        )
        path.rename(FOLDER)
    write(SCORE, result)
    print(sha(SCORE), verdict, flush=True)
    for z in LANG:
        print(z, questions["line"]["noisy"][z]["answers"], flush=True)
    print("New", fresh["line"]["reduction"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
