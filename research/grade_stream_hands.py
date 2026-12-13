"""Positions read, physical intervals located and authenticated original marks returned."""

from __future__ import annotations
from base64 import b64decode
from collections import Counter
from contextlib import ExitStack
from time import perf_counter
from zipfile import ZipFile
import sys
import numpy as np

from research import grade_stream_editions as prior, emit_stream_hands as trial
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt

audit = prior.audit
parent = prior.parent
source = trial.data
ARMS = trial.earlier.ARMS
EYES = ("field", "print", "hands")
OUT = trial.HERE / "result.json"
LEDGER = trial.HERE / "questions.jsonl.gz"
SEED = 125397
SCRIPT = "research/grade_stream_hands.py"


def verify_packets(new, joint, archive, pages, path):
    """Independent edge recovery, log-sum and pixel check across all new inputs."""
    stat = Counter()
    largest = 0.0
    with ExitStack() as stack:
        files = {k: stack.enter_context((path / k).open("rb")) for k in trial.earlier.MEASURED}
        fetch = trial.pages(pages, joint)
        for row in new:
            q, p = fetch(row)
            assert (len(q), len(p)) == tuple(map(len, row["words"]))
            for arm, w in (("native", 160), ("partner", 448)):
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
    assert stat["laws"] == 1032 * 3 == stat["reentered"] + stat["missing"] and largest < 5e-5
    return dict(stat, max_probability_error=largest)


def cells(s, text, changed):
    score = prior.cell_metric(s, text, changed)
    other = prior.cell_metric(s, text, set(s) - changed)
    assert score["all"] + other["all"] == len(s)
    return dict(edited=score, unaffected=other)


def grade(cases, releases, links, truth, joint, bank):
    src = source.cases.panel.inputs(source.cases.data.SOURCES)
    assert sha(source.cases.panel.KEY) == read(source.cases.panel.REPORT)["references"]
    key = read(source.cases.panel.KEY)
    fetch = trial.pages(bank, joint)
    result = []
    for j, r in enumerate(cases):
        article = src[r["doc"]]
        lang = article["language"]
        assert lang == r["lang"] and article["track"] == "new"
        text = article["context"]
        question = article["questions"][r["slot"]]
        marked = set(r["edits"])
        primary = truth[r["index"]]
        assert (
            primary["index"] == r["index"]
            and primary["slot"] == r["slot"]
            and primary["doc"] == r["doc"]
        )
        answers = key[r["doc"]]["labels"][r["slot"]]
        saved = dict(index=r["index"], lang=lang, doc=r["doc"], slot=r["slot"], editions={})
        for offset, view in enumerate(trial.VIEWS):
            n = j * 3 + offset
            printer = releases["field"][n]
            assert (links[n]["edition"], links[n]["initial"]) == (view, r["index"])
            q, doc = fetch(links[n])
            assert len(question) == len(q) and len(doc) == len(text)
            picture = audit.content(doc)
            checked = saved["editions"][view] = {}
            for model in EYES:
                current = releases[model][n]
                raw_q, raw_doc = current["words"]
                assert (
                    current["source"] == printer["source"] and current["question"] == printer["question"]
                )
                info = checked[model] = dict(
                    question=cells(question, raw_q, marked),
                    passage=cells(text, raw_doc, marked),
                    answers={},
                )
                for arm in ARMS:
                    ans = prior.answer(
                        current, arm, text, raw_doc, marked, answers, picture, releases[model][j * 3]
                    )
                    info["answers"][arm] = ans
                if model == "field":
                    prev = primary["editions"][view]
                    assert prev["arms"] == info["answers"]
                    assert all(prev[k] == info[k]["edited"] for k in ("question", "passage"))
        result.append(saved)
    return result


def delta(a, b):
    assert a.ndim == b.ndim == 1 and len(a) == len(b) > 0
    d = a - b
    sample = np.random.Generator(np.random.PCG64(SEED)).integers(len(d), size=(10000, len(d)))
    lo, hi = np.percentile(d[sample].mean(1), [2.5, 97.5])
    return dict(n=len(d), mean=float(d.mean()), lower=float(lo), upper=float(hi))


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
    for arm in ARMS:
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


def metrics(rows):
    tables = {}
    claims = {}
    for lang, families in [("en", 96), ("zh", 76)]:
        selected = [x for x in rows if x["lang"] == lang]
        assert len(selected) == 2 * families
        assert len({r["doc"] for r in selected}) == families
        assert all(
            a["doc"] == b["doc"] and [a["slot"], b["slot"]] == [0, 1]
            for a, b in zip(selected[::2], selected[1::2], strict=True)
        )
        views = tables[lang] = {}
        for view in trial.VIEWS:
            counts = {}
            rolls = {}
            for mode in EYES:
                units = [r["editions"][view][mode] for r in selected]
                counts[mode], rolls[mode] = measurement(units, mode)
            comparisons = {
                mode: {k: delta(v, rolls[mode][k]) for k, v in rolls["hands"].items()}
                for mode in ("field", "print")
            }
            views[view] = dict(readers=counts, gains=comparisons)
        whole = views["mixed"]["readers"]

        def original(k):
            a = whole[k]
            return sum(a[m]["correct"] for m in ("edited", "unaffected")) / sum(
                a[m]["all"] for m in ("edited", "unaffected")
            )

        changed = views["matched"]["gains"]["print"]
        claims[lang] = dict(
            gains=changed["edited"]["lower"] > 0,
            spelling_retained=original("hands") >= original("print") - 0.01,
            improved_answers=changed["native"]["lower"] > 0,
            retained=all(
                views[v]["gains"][k]["native"]["mean"] >= -0.02
                for k in ("field", "print")
                for v in ("mixed", "matched")
            ),
        )
    reading = all(v["gains"] and v["spelling_retained"] for v in claims.values())
    return tables, dict(
        by_language=claims,
        reading=reading,
        answer=all(v["improved_answers"] for v in claims.values()),
        eligible=reading and all(v["retained"] for v in claims.values()),
        requires_browser=True,
    )


def main(pin, previous):
    start = perf_counter()
    cg = cpu()
    if not __debug__ or OUT.exists() or LEDGER.exists() or sha(prior.OUT) != previous:
        raise ValueError("Require original labels and first comparison")
    release, new = trial.checked(pin)
    fixed = release["bindings"]
    gate = read(prior.OUT)
    assert gate["freeze"] == fixed["prior"] and gate["sources"] == fixed["sources"]
    info, converted = trial.earlier.closed(fixed["prior"])
    original, base = trial.run.verify(info["original"])
    _, joint = source.lexicon()
    cases = source.inputs(fixed["sources"])
    links = trial.addresses(fixed["sources"])
    truth = {r["index"]: r for r in load_rows(prior.LEDGER, gate["ledger"])}
    assert len(truth) == len(cases) == 344
    new["field"] = []
    for i, q in enumerate(cases):
        idx = q["index"]
        assert original[idx]["view"] == "mixed"
        new["field"].extend((base[idx], converted[2 * i], converted[2 * i + 1]))
    summary = {}
    with ZipFile(source.LOCAL / "pages.zip") as bank:
        for k in trial.train.ARMS:
            path = trial.ROOT / k
            with ZipFile(path / "answers.zip") as archive:
                summary[k] = verify_packets(new[k], joint, archive, bank, path)
                print("verified", k, summary[k], flush=True)
        data = grade(cases, new, links, truth, joint, bank)
    tables, claims = metrics(data)
    digest = save_rows(LEDGER, data)
    result = dict(
        script=sha(SCRIPT),
        parent=sha(prior.SCRIPT),
        freeze=pin,
        previous=previous,
        ledger=digest,
        seed=SEED,
        packet_checks=summary,
        results=tables,
        decision=claims,
        cost=receipt(cg, start),
    )
    write(OUT, result)
    print("terminal", sha(OUT), claims, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
