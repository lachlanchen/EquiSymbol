"""Reopen the existing per-position grades only after the two new releases."""

from __future__ import annotations
from time import perf_counter
from zipfile import ZipFile
import sys
import numpy as np
from research import grade_stream_individual as old, grade_stream_hands as previous
from research import emit_stream_script_ink as trial
from research.stream_legend import sha, write, read
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

BASE = "a31f53c92f97ce3d78e677851240955ec8e81cd7889e77b202650278a20f1e83"
ALONE = "db7879560cceb19405716aa5a28f18bd97e4ce1c5dfaa3c0755a38b7849c36b9"
OUT = trial.HERE / "result.json"
LEDGER = trial.HERE / "questions.jsonl.gz"
SCRIPT = "research/grade_stream_script_ink.py"
SEED = 125399
NEW = ("ink-dense", "ink-field")
EYES = (*previous.EYES, *NEW)


def increment(first, second):
    return dict(gain=int((first & ~second).sum()), loss=int((second & ~first).sum()))


def individual(doc):
    if sha(old.OUT) != ALONE:
        raise ValueError("Retain the original isolated grades")
    source = read(old.OUT)
    assert source["images"] == trial.ink.BASE
    a = load_rows(old.LEDGER, source["ledger"])
    b = load_rows(trial.ink.OUTPUT, doc["ledger"])
    counts = []
    names = []
    for first, second in zip(a, b, strict=True):
        assert all(first[k] == second[k] for k in ("raw", "camera", "source", "ordinal"))
        assert set(second["readings"]) == set(trial.ARMS)
        names.append(first["source"])
        values = [second["readings"][k] for k in trial.ARMS]
        counts.append(
            [
                first["codepoint"],
                first["expected"],
                first["in_bank"],
                *[first["readings"][k][0] for k in previous.EYES],
                *values[0],
                *values[1],
            ]
        )
    assert len(names) == 130024
    x = np.asarray(counts)
    assert x.shape == (130024, 16) and np.isfinite(x).all()
    tags = np.array(names)
    totals = {}
    for name in (*old.source.NAMES, "history"):
        subset = tags == name if name != "history" else tags != "EMNIST"
        part = x[subset]
        y = part[:, 1]
        labels, groups, counts = np.unique(part[:, 0], return_inverse=True, return_counts=True)
        roster = source["history"] if name == "history" else source["collections"][name]
        assert len(y) == roster["all"]
        summary = totals[name] = dict(
            all=len(y), labels=len(labels), known=int((y >= 0).sum()), readers={}
        )
        hits = {}
        for k, col in zip(EYES, (3, 4, 5, 6, 11), strict=True):
            hit = hits[k] = part[:, col] == y
            info = summary["readers"][k] = dict(
                correct=int(hit.sum()),
                accuracy=float(hit.mean()),
                balanced_accuracy=float(np.mean(np.bincount(groups, weights=hit) / counts)),
                correct_without_historical_or_handwriting_examples=int((hit & (part[:, 2] == 0)).sum()),
            )
            if k not in NEW:
                assert roster[k]["correct"] == info["correct"]
                continue
            p = part[:, col + 1 : col + 5]
            assert (p >= 0).all() and (p <= 1).all() and np.allclose(p[:, 1:].sum(1), 1)
            accept = (p[:, 0] >= 0.5) & (p[:, 2:].astype("f4").sum(1) >= 0.95)
            info.update(
                accepted=int(accept.sum()),
                correct_accepted=int((hit & accept).sum()),
                high=int((p[:, 0] >= 0.9).sum()),
                high_correct=int((hit & (p[:, 0] >= 0.9)).sum()),
                changes={s: increment(hit, h) for s, h in hits.items() if s != k},
            )
    return totals


def delta(a, b):
    d = np.asarray(a) - np.asarray(b)
    index = np.random.Generator(np.random.PCG64(SEED)).integers(len(d), size=(10000, len(d)))
    lo, hi = np.percentile(d[index].mean(1), [2.5, 97.5])
    return dict(n=len(d), mean=float(d.mean()), lower=float(lo), upper=float(hi))


def metrics(rows):
    result = {}
    for lang, articles in (("en", 96), ("zh", 76)):
        selected = [r for r in rows if r["lang"] == lang]
        assert len(selected) == 2 * articles and len({r["doc"] for r in selected}) == articles
        assert all(
            a["doc"] == b["doc"] and a["slot"] == 0 and b["slot"] == 1
            for a, b in zip(selected[::2], selected[1::2], strict=True)
        )
        result[lang] = {}
        for view in trial.VIEWS:
            counts, values = {}, {}
            for k in EYES:
                rows_by_mode = [r["editions"][view][k] for r in selected]
                counts[k], values[k] = previous.measurement(rows_by_mode, k)
            comparisons = {
                a: {b: {f: delta(v, values[b][f]) for f, v in values[a].items()} for b in EYES if b != a}
                for a in NEW
            }
            result[lang][view] = dict(readers=counts, gains=comparisons)
    return result


def decide(tables, alone, params):
    both = ("EMNIST", "history")
    multiple = params["dense"]["total"] / params["field"]["total"]

    def score(s, k):
        return alone[s]["readers"][k]["accuracy"]

    def aggregate(view, k):
        v = view["readers"][k]
        return sum(v[f]["correct"] for f in ("edited", "unaffected")) / sum(
            v[f]["all"] for f in ("edited", "unaffected")
        )

    limits = ("field", "print")
    qualify = {}
    for k in NEW:
        checks = dict(
            isolated=all(score(s, k) > score(s, "hands") for s in both),
            positions=all(
                t["matched"]["gains"][k][p]["edited"]["lower"] > 0
                for p in limits
                for t in tables.values()
            ),
            mixed=all(
                aggregate(t["mixed"], k) >= aggregate(t["mixed"], p) - 0.01
                for p in limits
                for t in tables.values()
            ),
            retention=all(
                t[v]["gains"][k][p]["native"]["mean"] >= -0.02
                for p in limits
                for v in ("mixed", "matched")
                for t in tables.values()
            ),
        )
        qualify[k] = dict(
            **checks,
            eligible=all(checks.values()),
            answer=all(
                t["matched"]["gains"][k]["print"]["native"]["lower"] > 0 for t in tables.values()
            ),
        )
    economical = (
        multiple >= 2
        and qualify["ink-field"]["isolated"]
        and all(score(s, "ink-field") >= score(s, "ink-dense") - 0.02 for s in both)
    )
    chosen = ["ink-field", "ink-dense"] if economical else list(NEW)
    return dict(
        readers=qualify,
        parameter_factor=multiple,
        economical=economical,
        option=next((k for k in chosen if qualify[k]["eligible"]), None),
        requires_browser=True,
    )


def rows_for(report, release):
    assert sha(previous.OUT) == BASE
    previous_result = read(previous.OUT)
    assert previous_result["freeze"] == report["bindings"]["prior"]
    original = list(load_rows(previous.LEDGER, previous_result["ledger"]))
    fixed = report["bindings"]
    source = previous.source
    links = trial.addresses(fixed["sources"])
    cases = source.inputs(fixed["sources"])
    _, joint = source.lexicon()
    assert len(original) == len(cases) == 344
    summary = {}
    with ZipFile(source.LOCAL / "pages.zip") as bank:
        for k in trial.ARMS:
            path = trial.ROOT / k
            with ZipFile(path / "answers.zip") as archive:
                summary[k] = previous.verify_packets(release[k], joint, archive, bank, path)
                print("verified", k, summary[k], flush=True)
        articles = source.cases.panel.inputs(source.cases.data.SOURCES)
        assert sha(source.cases.panel.KEY) == read(source.cases.panel.REPORT)["references"]
        key = read(source.cases.panel.KEY)
        fetch = trial.pages(bank, joint)
        for j, (case, row) in enumerate(zip(cases, original, strict=True)):
            assert all(case[k] == row[k] for k in ("slot", "lang", "doc", "index"))
            record = articles[case["doc"]]
            assert record["track"] == "new" and record["language"] == case["lang"]
            question = record["questions"][case["slot"]]
            text = record["context"]
            edited = set(case["edits"])
            labels = key[case["doc"]]["labels"][case["slot"]]
            for m, view in enumerate(trial.VIEWS):
                index = 3 * j + m
                link = links[index]
                assert link["edition"] == view and link["initial"] == case["index"]
                q, p = fetch(link)
                pixels = previous.audit.content(p)
                for k, arm in zip(NEW, trial.ARMS, strict=True):
                    item = release[arm][index]
                    raw_q, raw_p = item["words"]
                    assert len(q) == len(question) == len(raw_q) and len(p) == len(text) == len(raw_p)
                    scores = {
                        s: previous.prior.answer(
                            item, s, text, raw_p, edited, labels, pixels, release[arm][3 * j]
                        )
                        for s in previous.ARMS
                    }
                    row["editions"][view][k] = dict(
                        question=previous.cells(question, raw_q, edited),
                        passage=previous.cells(text, raw_p, edited),
                        answers=scores,
                    )
    return original, summary


def main(pin):
    start = perf_counter()
    root = cpu()
    if not __debug__ or OUT.exists() or LEDGER.exists():
        raise ValueError("Keep the original results")
    report, release = trial.checked(pin)
    photo = trial.ink.check(report["bindings"]["isolated"])
    alone = individual(photo)
    rows, stat = rows_for(report, release)
    table = metrics(rows)
    params = photo["bindings"]["parameters"]
    decision = decide(table, alone, params)
    digest = save_rows(LEDGER, rows)
    write(
        OUT,
        dict(
            script=sha(SCRIPT),
            parent=sha(previous.SCRIPT),
            freeze=pin,
            previous=BASE,
            prior_isolated=ALONE,
            ledger=digest,
            seed=SEED,
            packet_checks=stat,
            parameters=params,
            isolated=alone,
            results=table,
            decision=decision,
            cost=receipt(root, start),
        ),
    )
    print("terminal", sha(OUT), decision, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
