"""Reopen the existing per-position grades only after the two new releases."""

from __future__ import annotations
from time import perf_counter
from zipfile import ZipFile
import sys
import numpy as np
from research import grade_stream_script_ink as old, grade_stream_hands as previous
from collections import Counter
from base64 import b64decode
from contextlib import ExitStack

from research import emit_stream_joined_ink as trial
from research.stream_legend import sha, write, read
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

audit = previous.audit
source = previous.source
parent = previous.parent
BASE = "d6bb7099d3fef9627d3db229be6374395a71bd719bf0e61e02178b49b4087f51"
OUT = trial.HERE / "result.json"
LEDGER = trial.HERE / "questions.jsonl.gz"
SCRIPT = "research/grade_stream_joined_ink.py"
SEED = 125412
ACTIVE = ("fusion-dense", "fusion-field")
NEW = (*ACTIVE, *trial.VARIANTS[2:])
EYES = (*old.EYES, *NEW)
assert len(set(EYES)) == len(EYES)


def arms(name):
    return ("native",) if name.startswith("suppress-") else previous.ARMS


def verify_packets(new, joint, archive, pages, path, name):
    """Independent edge recovery, log-sum and pixel check across all new inputs."""
    stat = Counter()
    largest = 0.0
    with ExitStack() as stack:
        files = {k: stack.enter_context((path / k).open("rb")) for k in trial.measures(name)[1]}
        fetch = trial.pages(pages, joint)
        for row in new:
            q, p = fetch(row)
            assert (len(q), len(p)) == tuple(map(len, row["words"]))
            for arm, w in (("native", 160), ("partner", 448)):
                if arm not in row["arms"]:
                    continue
                audit.checked(
                    files[arm + ".u8"], row["cells"] * w, row["observations"][arm]["attention"]
                )
            for arm, item in row["arms"].items():
                data = audit.checked(files[arm + ".logits"], len(p) * 384, row["scores"][arm])
                addr, a, b, n, ties = audit.replay(data, len(p))
                stat["laws"] += 1
                stat["addresses"] += n
                stat["ties"] += int(ties > 1)
                if item is None:
                    assert row["observations"][arm]["missing"]
                    stat["missing"] += 1
                    continue
                assert audit.coordinate(b64decode(item["code"], validate=True)) == addr
                largest = max(largest, abs(a - item["probability"]), abs(b - item["runner_up"]))
                wire = archive.read(item["surface"] + ".eqg")
                obs = parent.old.packet(joint, p, item, wire)
                again = source.cases.checked(joint, source.dumps(joint.encode(obs)))
                assert audit.content(again) == audit.content(obs) == audit.content(p)[addr[0] : addr[1]]
                stat["reentered"] += 1
                stat["cells"] += len(obs)
        assert all(not handle.read(1) for handle in files.values())
    assert (
        stat["laws"] == 1032 * len(arms(name)) == stat["reentered"] + stat["missing"] and largest < 5e-5
    )
    return dict(stat, max_probability_error=largest)


def measurement(sequence, name):
    n = len(sequence) // 2
    out = {}
    scores = {}
    for k in ("edited", "unaffected"):
        a = np.array(
            [
                [sum(v[p][k][f] for p in ("question", "passage")) for f in ("all", "correct")]
                for v in sequence
            ],
            np.int64,
        )
        b = a.reshape(n, 2, 2).sum(1)
        keep = b[:, 0] > 0
        has = a[:, 0] > 0
        scores[k] = b[keep, 1] / b[keep, 0]
        out[k] = dict(
            all=int(a[:, 0].sum()),
            correct=int(a[:, 1].sum()),
            articles=int(keep.sum()),
            macro=float(scores[k].mean()),
            complete=int(((a[:, 1] == a[:, 0]) & has).sum()),
            with_positions=int(has.sum()),
            empty=int((~has).sum()),
        )
    out["answers"] = {}
    for arm in arms(name):
        exact = np.array([v["answers"][arm]["exact"] for v in sequence], np.int8).reshape(n, 2)
        scores[arm] = exact.mean(1)
        scores[arm + "_both"] = exact.prod(1)
        out["answers"][arm] = dict(
            exact=int(exact.sum()),
            both=int(exact.prod(1).sum()),
            with_mark=sum(
                v["answers"][arm]["uses_mark"] and v["answers"][arm]["exact"] for v in sequence
            ),
            despite_misreading=sum(
                v["answers"][arm]["mistaken_mark"] and v["answers"][arm]["exact"] for v in sequence
            ),
        )
    return out, scores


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
                counts[k], values[k] = measurement(rows_by_mode, k)
            comparisons = {
                a: {
                    b: {f: delta(v, values[b][f]) for f, v in values[a].items() if f in values[b]}
                    for b in EYES
                    if b != a
                }
                for a in NEW
            }
            transitions = {}
            for arm in NEW:
                transitions[arm] = {}
                for other in EYES:
                    if other == arm:
                        continue
                    a, b = [
                        np.array(
                            [r["editions"][view][mode]["answers"]["native"]["exact"] for r in selected],
                            bool,
                        )
                        for mode in (arm, other)
                    ]
                    transitions[arm][other] = dict(up=int((a & ~b).sum()), down=int((~a & b).sum()))
            result[lang][view] = dict(readers=counts, gains=comparisons, transitions=transitions)
    return result


def decide(tables):
    def hits(k, lang, view="matched"):
        return tables[lang][view]["readers"][k]["answers"]["native"]["exact"]

    def total(k):
        return sum(hits(k, lang) for lang in tables)

    decisions = {}
    for method in ACTIVE:
        lower = {
            lang: r["matched"]["gains"][method]["hands"]["native"]["lower"] for lang, r in tables.items()
        }
        checks = dict(
            gains_context=total(method) >= total("hands") + 6,
            gains_vote=total(method) >= total("ink-dense") + 6,
            english=hits(method, "en") >= hits("hands", "en") - 4,
            chinese=hits(method, "zh") >= hits("ink-dense", "zh") - 2,
            mixed_en=hits(method, "en", "mixed") >= hits("hands", "en", "mixed") - 0.02 * 192,
            mixed_zh=hits(method, "zh", "mixed") >= hits("hands", "zh", "mixed") - 0.02 * 152,
        )
        decisions[method] = dict(
            test=lower["en"] > -0.03 and lower["zh"] > 0,
            eligible=all(checks.values()),
            checks=checks,
            total=total(method),
            lower=lower,
        )
    option = "fusion-dense" if decisions["fusion-dense"]["eligible"] else None
    if decisions["fusion-field"]["eligible"] and (
        option is None
        or all(hits("fusion-field", lang) >= hits("fusion-dense", lang) - 2 for lang in tables)
    ):
        option = "fusion-field"
    return dict(by_encoder=decisions, option=option, require_live_intervention=True)


def rows_for(report, release):
    assert sha(old.OUT) == BASE
    previous_result = read(old.OUT)
    assert previous_result["freeze"] == report["bindings"]["prior"]
    original = list(load_rows(old.LEDGER, previous_result["ledger"]))
    fixed = report["bindings"]
    source = previous.source
    links = trial.addresses(fixed["sources"])
    cases = source.inputs(fixed["sources"])
    _, joint = source.lexicon()
    assert len(original) == len(cases) == 344
    summary = {}
    with ZipFile(source.LOCAL / "pages.zip") as bank:
        for k in trial.VARIANTS:
            path = trial.ROOT / k
            with ZipFile(path / "answers.zip") as archive:
                summary[k] = verify_packets(release[k], joint, archive, bank, path, k)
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
                for k, arm in zip(NEW, trial.VARIANTS, strict=True):
                    item = release[arm][index]
                    raw_q, raw_p = item["words"]
                    assert len(q) == len(question) == len(raw_q) and len(p) == len(text) == len(raw_p)
                    scores = {
                        s: previous.prior.answer(
                            item, s, text, raw_p, edited, labels, pixels, release[arm][3 * j]
                        )
                        for s in arms(k)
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
    rows, stat = rows_for(report, release)
    table = metrics(rows)
    decision = decide(table)
    digest = save_rows(LEDGER, rows)
    write(
        OUT,
        dict(
            script=sha(SCRIPT),
            parent=sha(previous.SCRIPT),
            freeze=pin,
            previous=BASE,
            control=sha(old.SCRIPT),
            ledger=digest,
            seed=SEED,
            packet_checks=stat,
            results=table,
            decision=decision,
            cost=receipt(root, start),
        ),
    )
    print("terminal", sha(OUT), decision, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
