"""Second implementation of all word scores and the story bootstrap.

Decode from the saved anonymous glyphs once again, independently of the
stored readbacks. Only the validation and test splits decide admission.
"""

from collections import defaultdict
import re
import string
import sys
from zipfile import ZipFile

import numpy as np
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from . import emit, reserve, study as s
from .study import c

KEYS = (
    "stop",
    "valid",
    "f1",
    "lcs",
    "literal",
    "exact",
    "training",
    "page",
    "question",
    "novel",
    "words",
    "crossed",
)
KEEP = ("stream_restart", "stream_root", "displaced")
DIFF = [("stream_continue", key) for key in (*KEEP, "stream_off", "clean_continue")] + [
    ("clean_continue", "clean_" + key) for key in ("restart", "root", "off")
]


def words(text):
    value = "".join(
        letter for letter in text.lower() if letter not in string.punctuation
    )
    return re.sub(r"\b(?:the|an|a)\b", " ", value).split()


def common(a, b):
    # Longest increasing subsequence of destination addresses, traversing
    # all occurrences of each new word from right to left.
    from bisect import bisect_left

    locations = defaultdict(list)
    for j in range(len(b) - 1, -1, -1):
        locations[b[j]].append(j)
    tail = []
    for word in a:
        for q in locations[word]:
            k = bisect_left(tail, q)
            if k == len(tail):
                tail.append(q)
            else:
                tail[k] = q
    return len(tail)


def grade(answer, text, refs, page, question, training):
    ok = answer["stop"] in ("complete", "eos")
    valid = ok and bool(text.strip())
    a = words(text) if valid else []
    overlap = ordered = 0.0
    exact = literal = False
    if valid:
        for x in refs:
            b = words(x)
            exact |= a == b
            literal |= text == x
            if a and b:
                den = (len(a) + len(b)) / 2
                overlap = max(
                    overlap, sum(min(a.count(t), b.count(t)) for t in set(a)) / den
                )
                ordered = max(ordered, common(a, b) / den)
    ith = valid and text in training
    inq = valid and text in question
    inp = valid and text in page
    return dict(
        stop=ok,
        valid=valid,
        f1=overlap,
        lcs=ordered,
        literal=literal,
        exact=exact,
        training=ith,
        page=inp,
        question=inq,
        novel=valid and not (ith or inp or inq),
        words=len(a),
        crossed=bool(answer.get("crossings")),
    )


def assess(index, records, stories, refs, training, computed):
    pooled = []
    answered = 0
    for i, (row, ref, recounted) in enumerate(
        zip(stories, refs, computed, strict=True)
    ):
        assert (
            row["id"] == ref["id"] == recounted["id"]
            and row["group"] == recounted["group"]
        )
        result = {}
        for tag in ("clean", "stream", "displaced"):
            rec = next(records)
            assert (
                rec["ordinal"] == i and rec["trial"] == tag and rec["id"] == row["id"]
            )
            expected = i if tag != "displaced" else row["donor"]
            assert rec["source"] == expected
            page = stories[expected]["passage"]
            methods = (
                ("root", "continue", "off", "restart")
                if tag != "displaced"
                else ("continue",)
            )
            for name in methods:
                key = tag if tag == "displaced" else tag + "_" + name
                answer = rec["root"] if name == "root" else rec["writers"][name]
                packet = answer.get("answer")
                text = ""
                if packet is not None:
                    b = index.read(packet["sha"])
                    assert c.digest(b) == packet["sha"]
                    tape = Carrier.receive(lexicon(), b)
                    assert not tape.corrections and len(tape.ink) == packet["marks"]
                    if not tape.unidentified:
                        text = "".join(tape.characters)
                    assert (text or None) == packet["text"]
                    answered += 1
                result[key] = grade(
                    answer, text, ref["answers"], page, row["question"], training
                )
                observed = recounted["scores"][key]
                assert all(result[key][m] == observed[m] for m in KEYS)
                assert result[key]["lcs"] <= result[key]["f1"] <= 1.0
        can = any(t in row["passage"] for t in ref["answers"])
        query = any(t in row["question"] for t in ref["answers"])
        train = not training.isdisjoint(ref["answers"])
        subset = dict(
            all=True,
            new=not row["prior"],
            span=can,
            no_span=not can,
            question=query,
            neither=not can and not query,
            trained=train,
            new_wording=not train,
        )
        assert subset == recounted["eligible"] and recounted["title"] == row["title"]
        pooled.append((row["group"], row["title"], subset, result))
    assert next(records, None) is None
    return pooled, answered


def intervals(selected, ref):
    table = defaultdict(list)
    for _, title, _, answers in selected:
        table[title].append([answers[a]["f1"] - answers[b]["f1"] for a, b in DIFF])
    sums = np.asarray([np.sum(v, axis=0) for v in table.values()])
    sizes = np.asarray([len(v) for v in table.values()])
    n = len(table)
    indices = np.random.default_rng(30270138).integers(0, n, (10000, n))
    bins = np.stack([np.bincount(j, minlength=n) for j in indices])
    values = (bins @ sums) / (bins @ sizes)[:, None]
    values.sort(axis=0)

    def limit(f):
        x = 9999 * f
        a = int(x)
        return (1 - (x - a)) * values[a] + (x - a) * values[a + 1]

    lo, hi = limit(0.025), limit(0.975)
    dev = 0.0
    tests = []
    for j, (a, b) in enumerate(DIFF):
        out = ref[a + "-" + b]
        lost = np.asarray([q[j] for rows in table.values() for q in rows])
        assert (
            int((lost < 0).sum()) == out["losses"]
            and int((lost > 0).sum()) == out["gains"]
        )
        dev = max(
            dev,
            abs(float(lost.mean()) - out["delta"]),
            abs(float(lo[j]) - out["interval"][0]),
            abs(float(hi[j]) - out["interval"][1]),
        )
        if a == "stream_continue" and b in KEEP:
            tests.append(lo[j] > 0)
    assert len(tests) == 3 and len(ref) == len(DIFF)
    return dev, all(tests)


def confirm(pooled, report):
    error = 0.0
    decisions = []
    cells = contrasts = 0
    for part, tables in report["groups"].items():
        for key, target in tables.items():
            selected = [row for row in pooled if row[0] == part and row[2][key]]
            n = len(selected)
            assert (
                n == target["questions"]
                and len({row[1] for row in selected}) == target["stories"]
            )
            if not n:
                continue
            for mode, census in target["methods"].items():
                for field in KEYS:
                    observed = sum(row[3][mode][field] for row in selected) / n
                    error = max(error, abs(observed - census["means"][field]))
                    cells += 1
            if key in {"all", "new", "neither", "no_span"}:
                dev, better = intervals(selected, target["contrasts"])
                error = max(error, dev)
                contrasts += len(DIFF)
                if part in ("val", "test") and key == "all":
                    hit = sum(r[3]["stream_continue"]["valid"] for r in selected)
                    decisions.append(better and 20 * hit >= 19 * n)
    assert len(decisions) == 2 and all(decisions) == report["decision"]["offer"]
    assert error < 1e-11
    return dict(
        verified=True,
        mean_checks=cells,
        interval_checks=contrasts,
        maximum=error,
        decision=report["decision"],
    )


def main(pin):
    start = s.start(
        "check",
        s.path("result"),
        s.path("seal"),
        s.path("read"),
        s.R / "check.py",
        s.R / "grade.py",
        s.R / "seal.py",
        *emit.bindings(),
    )
    report = s.read("result", pin)
    gate = s.read("seal", report["seal"])
    assert gate["verified"]
    release = s.read("read", gate["read"])
    source = s.read("source", gate["source"])
    stories = list(s.records(source, reserve.INPUT))
    training = {
        q["answer"] for f in (reserve.QA, reserve.FABLE) for q in s.records(source, f)
    }
    assert len(training) == report["unique_training"]
    rows = iter(s.records(release, emit.ROWS))
    with ZipFile(s.file(release, emit.ART)) as ink:
        pooled, n = assess(
            ink,
            rows,
            stories,
            s.records(source, s.SECRET),
            training,
            s.records(report, "scores.jsonl.gz"),
        )
    outcome = confirm(pooled, report)
    print(outcome, flush=True)
    s.finish(
        "check",
        start,
        **outcome,
        questions=len(pooled),
        replies=len(pooled) * 9,
        decoded=n,
        result=pin,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
