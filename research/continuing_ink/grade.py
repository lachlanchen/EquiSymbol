"""Scoring under intact, typed and displaced conditions after output verification."""

from collections import Counter
from itertools import islice
import math
import re
import string
import sys

import numpy as np
from . import emit, reserve, study as s
from .study import c

GRADES = "scores.jsonl.gz"
DRAWS = 10000
KEYS = (
    "f1",
    "lcs",
    "exact",
    "literal",
    "valid",
    "stop",
    "page",
    "question",
    "training",
    "words",
    "novel",
    "crossed",
)
METHODS = (
    *["stream_" + arm for arm in s.ARMS],
    *["clean_" + arm for arm in s.ARMS],
    "displaced",
)
PRIMARY = ("stream_restart", "stream_root", "displaced")
PAIRS = tuple(
    ("stream_continue", q) for q in (*PRIMARY, "stream_off", "clean_continue")
) + tuple(("clean_continue", "clean_" + q) for q in ("restart", "root", "off"))
FILTERS = (
    "all",
    "new",
    "no_span",
    "neither",
    "span",
    "question",
    "trained",
    "new_wording",
)


def normal(value):
    plain = value.lower().translate(str.maketrans("", "", string.punctuation))
    return tuple(re.sub(r"\b(a|an|the)\b", " ", plain).split())


def common(x, y):
    tally = [0] * (len(y) + 1)
    for a in x:
        prev = 0
        for j, b in enumerate(y, 1):
            old = tally[j]
            tally[j] = prev + 1 if a == b else max(old, tally[j - 1])
            prev = old
    return tally[-1]


def credit(out, keys, refs, raw, bank, source, trial):
    msg = out.get("answer")
    text = msg["text"] if msg else None
    stopped = out["stop"] == ("complete" if "turn" in out else "eos")
    valid = bool(stopped and text and text.strip())
    toks = normal(text) if valid else ()
    hist = Counter(toks)
    best = ordered = 0.0
    if toks:
        for ref in keys:
            n = len(toks) + len(ref)
            best = max(best, 2 * sum((hist & Counter(ref)).values()) / n)
            ordered = max(ordered, 2 * common(toks, ref) / n)
    copies = [
        bool(valid and text in p) for p in (source["passage"], raw["question"], bank)
    ]
    return dict(
        f1=best,
        lcs=ordered,
        exact=int(valid and toks in keys),
        literal=int(valid and text in refs),
        valid=int(valid),
        stop=int(stopped),
        page=int(copies[0]),
        question=int(copies[1]),
        training=int(copies[2]),
        words=len(toks),
        novel=int(valid and not any(copies)),
        crossed=int(bool(out.get("crossings"))),
        cost=out["seconds"],
        trial=trial,
        end=out["stop"],
    )


def inputs(pin):
    guard = s.read("seal", pin)
    assert guard["verified"]
    frozen = s.read("read", guard["read"])
    tables, pages = emit.inventory(frozen["restore"], frozen["screens"])
    doc = pages[0]
    assert guard["source"] == tables[0]["source"]
    info = tables[0]["palette"]
    assert info["coqa_dropped"] == info["stories_dropped"] == 0
    bank = set()
    for name, number in ((reserve.FABLE, info["stories"]), (reserve.QA, info["coqa"])):
        xs = [x["answer"] for x in s.records(doc, name)]
        assert len(xs) == number
        bank.update(xs)
    items = list(s.records(doc, reserve.INPUT))
    assert guard["checked"] == len(items) * 3
    return (doc, items, bank, frozen)


def grade(doc, items, bank, frozen):
    replies = iter(s.records(frozen, emit.ROWS))
    for row, ref in zip(items, s.records(doc, s.SECRET), strict=True):
        assert row["id"] == ref["id"]
        refs = ref["answers"]
        keys = list(map(normal, refs))
        span, q, train = (
            any(t in value for t in refs)
            for value in (row["passage"], row["question"], bank)
        )
        flags = dict(
            all=True,
            new=not row["prior"],
            span=span,
            no_span=not span,
            neither=not span and not q,
            question=q,
            trained=train,
            new_wording=not train,
        )
        votes = {}
        for trial, item in zip(emit.TRIALS, islice(replies, 3), strict=True):
            assert item["id"] == row["id"] and item["trial"] == trial
            src = items[item["source"]]
            data = item["writers"].copy()
            if trial != "displaced":
                data["root"] = item["root"]
            for arm, reply in data.items():
                method = trial + "_" + arm if trial != "displaced" else trial
                votes[method] = credit(reply, keys, refs, row, bank, src, trial)
                votes[method]["clock"] = reply["seconds"] + (
                    item["root"]["seconds"] if arm != "root" else 0
                )
        assert set(votes) == set(METHODS)
        yield dict(
            id=row["id"],
            group=row["group"],
            title=row["title"],
            eligible=flags,
            scores=votes,
        )
    assert next(replies, None) is None


def pairs(examples):
    groups = {}
    for row in examples:
        groups.setdefault(row["title"], []).append(row["scores"])
    weights = np.array([len(v) for v in groups.values()], dtype=np.int64)
    summed = np.array(
        [
            [math.fsum(x[a]["f1"] - x[b]["f1"] for x in members) for a, b in PAIRS]
            for members in groups.values()
        ]
    )
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    index = rng.integers(len(groups), size=(DRAWS, len(groups)))
    sample = summed[index].sum(axis=1) / weights[index].sum(axis=1)[:, None]
    lo, hi = np.percentile(sample, (2.5, 97.5), axis=0, method="linear")
    contrasts = {}
    for i, (a, b) in enumerate(PAIRS):
        diffs = [x["scores"][a]["f1"] - x["scores"][b]["f1"] for x in examples]
        contrasts[a + "-" + b] = dict(
            delta=math.fsum(diffs) / len(diffs),
            interval=[float(lo[i]), float(hi[i])],
            gains=sum(x > 0 for x in diffs),
            losses=sum(x < 0 for x in diffs),
        )
    return contrasts


def reduce(group, panel):
    examples = [r for r in group if r["eligible"][panel]]
    n = len(examples)
    if not n:
        return dict(questions=0, stories=0)
    report = {}
    for arm in METHODS:
        out = [r["scores"][arm] for r in examples]
        tot = {k: math.fsum(v[k] for v in out) for k in KEYS}
        report[arm] = dict(
            totals=tot,
            means={k: v / n for k, v in tot.items()},
            ends=Counter(v["end"] for v in out),
            seconds=math.fsum(v["clock"] for v in out),
            median=float(np.median([v["clock"] for v in out])),
            p95=float(np.percentile([v["clock"] for v in out], 95)),
        )
    return dict(
        questions=n,
        stories=len({r["title"] for r in examples}),
        methods=report,
        contrasts=pairs(examples)
        if panel in ("all", "new", "no_span", "neither")
        else None,
    )


def decide(results):
    checks = {}
    for split in ("val", "test"):
        a = results[split]["all"]
        for arm in PRIMARY:
            checks[split + "-" + arm] = (
                a["contrasts"]["stream_continue-" + arm]["interval"][0] > 0
            )
        checks[split + "-legible"] = (
            a["methods"]["stream_continue"]["means"]["valid"] >= 0.95
        )
    return dict(checks=checks, offer=all(checks.values()))


def main(pin):
    start = s.start(
        "result",
        s.path("seal"),
        s.path("read"),
        s.R / "grade.py",
        s.R / "seal.py",
        *emit.bindings(),
    )
    case = inputs(pin)
    assert not (s.W / GRADES).exists()
    results = list(grade(*case))
    reports = {}
    for split in s.GROUPS:
        subset = [x for x in results if x["group"] == split]
        reports[split] = {tag: reduce(subset, tag) for tag in FILTERS}
        main = reports[split]["all"]
        print(
            split,
            main["questions"],
            {k: round(v["means"]["f1"], 4) for k, v in main["methods"].items()},
            flush=True,
        )
    decision = decide(reports)
    print(decision, flush=True)
    checksum = c.rows(s.W / GRADES, results)
    s.finish(
        "result",
        start,
        seal=pin,
        files={GRADES: checksum},
        count=len(results),
        groups=reports,
        decision=decision,
        draws=DRAWS,
        seed=s.SEED,
        unique_training=len(case[2]),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
