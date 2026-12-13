"""Paired change on additional documents, matched older questions and the isolated deck."""

from __future__ import annotations

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
from rapidfuzz.distance import Levenshtein

from research import emit_stream_crop_readings as out, grade_stream_flow as prior
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write

HERE = "research/grade_stream_crop_readings.py"
OUT = out.m.PUBLIC / "result.json"
ROOT = out.m.STORE / "scores"
SEED = 770809
SAMPLES = 10000
ARMS = out.fit.ARMS
COMPARE = (("cuts", "field"), ("tone", "field"), ("tone", "cuts"), ("cuts", "line"), ("tone", "line"))
STYLES = out.flow.STYLES
LANG = prior.LANG


def contrast(v, *, lower=False):
    results = {}
    for i, j in COMPARE:
        delta = (np.asarray(v[i], dtype=np.float64) - v[j]) * (-1 if lower else 1)
        assert len(delta) > 0 and delta.ndim == 1 and np.isfinite(delta).all()
        rng = np.random.Generator(np.random.PCG64(SEED))
        draws = rng.integers(len(delta), size=(SAMPLES, len(delta)))
        results[i + "_vs_" + j] = dict(
            n=len(delta),
            mean=float(delta.mean()),
            limits=np.percentile(delta[draws].mean(1), [2.5, 97.5]).tolist(),
            wins=int(sum(delta > 0)),
            losses=int(sum(delta < 0)),
        )
    return results


def references(sign, asked, source):
    flow = out.flow
    fixed = read(flow.OUT)
    labels = prior.labels(fixed)
    extra = read(out.m.TEST)
    new = list(load_rows(out.test.STORE, extra["files"][out.test.STORE.name]))
    assert len(source) == len(new) and sign["pages"] == sha(out.m.TEST)
    assert all(v["id"] == i and v["digest"] == flow.base.h(v["text"]) for i, v in enumerate(new))
    _, articles, _, _, _ = flow.prior.confirmed(flow.ANONYMOUS, flow.PROOF)
    used = [v for v in articles if v["task"] == "read"]
    assert [v["key"] for v in asked] == [r["id"] for r in used for _ in STYLES]
    books = {
        "old": labels,
        "additional": new,
        "article": {r["id"]: dict(text=r["source"], collection=r["lang"]) for r in used},
    }
    return books, articles, prior.earlier.reference(articles)


def spacing(x, y):
    count = dict(space_error=0, space_added=0)
    for step, i, j in Levenshtein.editops(x, y):
        if step != "insert" and x[i] == " ":
            count["space_error"] += 1
        if step != "delete" and y[j] == " ":
            count["space_added"] += 1
    return count


def errors(rows, refs, logs):
    old = logs["boundaries"]
    for i, r in enumerate(rows):
        book = refs[r["kind"]][r["key"]]
        source = book["text"]
        for reader in out.METHODS:
            if i < len(old) and reader in ("line", "field"):
                previous = old[i]
                assert r["kind"] != "additional" and previous["photo"] == r["photo"]
                pred = previous["versions"]["learned-" + reader]
            else:
                pred = r["versions"][reader]
            yield dict(
                kind=r["kind"],
                key=r["key"],
                reader=reader,
                style=r["style"],
                collection=book["collection"],
                replay_change=int(r["versions"][reader] != pred),
                failure=int(bool(r["error"])),
                **prior.edit(source, pred),
                **spacing(source, pred),
            )


def documents(data):
    stats = {}
    for kind in ("article", "old", "additional"):
        cases = [r for r in data if r["kind"] == kind]
        assert len(cases) % 8 == 0 and len(cases)
        store = {}
        for edition in (*STYLES, "paired"):
            chosen = [r for r in cases if r["style"] == edition or edition == "paired"]
            raw = {}
            rate = {}
            for mode in out.METHODS:
                matched = [x for x in chosen if x["reader"] == mode]
                keys = [(r["key"], r["style"]) for r in matched]
                if mode == "line":
                    baseline = keys
                    assert len(set(keys)) == len(keys)
                assert keys == baseline
                raw[mode] = dict(
                    **prior.summarize(matched),
                    **{
                        k: sum(r[k] for r in matched)
                        for k in ("failure", "space_error", "space_added", "replay_change")
                    },
                )
                each = np.asarray([r["cer"] for r in matched])
                if edition == "paired":
                    assert all(
                        b[0] == c[0] and (b[1], c[1]) == STYLES
                        for b, c in zip(keys[::2], keys[1::2], strict=True)
                    )
                    each = each.reshape(-1, 2).mean(1)
                rate[mode] = each
            store[edition] = dict(readers=raw, saved=contrast(rate, lower=True))
        store["sources"] = {
            t: {
                s: prior.summarize([r for r in cases if r["collection"] == t and r["reader"] == s])
                for s in out.METHODS
            }
            for t in sorted({r["collection"] for r in cases})
        }
        stats[kind] = store
    return stats


def evaluate_questions(logs, release, articles, ref):
    selected = [
        dict(r, arm=r["arm"].replace("-learned-", "-"))
        for r in logs["requests"]
        if "-learned-" in r["arm"]
    ]
    assert len(selected) == len(release["requests"]) == 1376
    for prompts, replies in [(selected, logs["replies"]), (release["requests"], release["replies"])]:
        yield from prior.earlier.scores(prompts, articles, replies, ref)


def replies(rows):
    book = {}
    for style in STYLES:
        for lang in LANG:
            methods, correct, both, quality = {}, {}, {}, {}
            for method in out.METHODS:
                view = [r for r in rows if r["arm"] == style + "-" + method and r["lang"] == lang]
                keys = [(r["id"], r["number"]) for r in view]
                if method == "line":
                    order = keys
                    assert len(set(keys)) == len(keys) and all(
                        x[0] == y[0] and (x[1], y[1]) == (0, 1)
                        for x, y in zip(keys[::2], keys[1::2], strict=True)
                    )
                assert keys == order and len(view) == {"en": 192, "zh": 152}[lang]
                x = np.array([r["exact"] for r in view]).reshape(-1, 2)
                correct[method] = x.mean(1)
                both[method] = x.min(1)
                quality[method] = np.array([r["f1"] for r in view]).reshape(-1, 2).mean(1)
                methods[method] = dict(
                    n=len(view),
                    exact=int(x.sum()),
                    both=int(x.min(1).sum()),
                    f1=float(quality[method].mean()),
                    eos=sum(r["eos"] for r in view),
                    clipped=sum(r["truncated"] for r in view),
                )
            book[style + "_" + lang] = dict(
                scores=methods, exact=contrast(correct), both=contrast(both), f1=contrast(quality)
            )
    return book


def retention():
    test = out.earlier
    gold = np.fromfile(test.FILES / "dev.u16", dtype="<u2")
    loc = np.load(test.FILES / "dev.npy", allow_pickle=False)["offset"].astype(np.int64)
    assert len(gold) == 1738284
    reply = {}
    with np.load(test.COSTS, allow_pickle=False) as orig, np.load(
        out.ROOT / "single.npz", allow_pickle=False
    ) as now:
        for mode in out.READERS:
            answer = orig["field_pred"] if mode == "field" else now[mode]
            assert all(v.shape == gold.shape for v in (answer, now[mode]))
            correct = (answer == gold) & (answer != test.UNK)
            reply[mode] = dict(
                n=len(gold),
                correct=int(correct.sum()),
                readable=int(np.count_nonzero(answer != test.UNK)),
                pieces=len(loc),
                complete=int(np.logical_and.reduceat(correct, loc).sum()),
                replay_change=int(np.count_nonzero(answer != now[mode])),
            )
    return reply


def decide(document, language, deck):
    new = document["additional"]["paired"]
    base = new["readers"]["field"]["edits"]
    tests = {}
    for name in ARMS:
        item = new["readers"][name]
        y = deck[name]
        assert deck["field"]["n"] == y["n"]
        tests[name] = dict(
            reduce=new["saved"][name + "_vs_field"]["limits"][0] > 0,
            half=2 * item["edits"] <= base,
            letters=200 * (deck["field"]["correct"] - y["correct"]) <= y["n"],
        )
    passed = {k: all(v.values()) for k, v in tests.items()}
    choice = "cuts" if passed["cuts"] else None
    if passed["tone"] and (not choice or new["saved"]["tone_vs_cuts"]["limits"][0] > 0):
        choice = "tone"
    wins = bool(
        choice
        and new["saved"][choice + "_vs_line"]["limits"][0] > 0
        and all(language["noisy_" + k]["exact"][choice + "_vs_line"]["limits"][0] > 0 for k in LANG)
    )
    return dict(
        tests=tests,
        passes=passed,
        permitted=choice,
        replace_line=wins,
        continuous=choice if wins else "line",
    )


def main(frozen):
    t = perf_counter()
    cg = cpu()
    if not __debug__ or OUT.exists() or ROOT.exists():
        raise ValueError("Keep original scores")
    sig, asked, logs, extra, release = out.verify(frozen)
    refs, articles, key = references(sig, asked, extra)
    recs = list(errors(release["pages"], refs, logs))
    language = list(evaluate_questions(logs, release, articles, key))
    printed = documents(recs)
    qa = replies(language)
    held = retention()
    decision = decide(printed, qa, held)
    with TemporaryDirectory(dir=out.m.STORE) as tmp:
        d = Path(tmp)
        files = {
            name: save_rows(d / name, items)
            for name, items in [("reading.jsonl.gz", recs), ("answers.jsonl.gz", language)]
        }
        d.rename(ROOT)
    record = dict(
        stamp=frozen,
        rule=out.m.STUDY,
        script=sha(HERE),
        files=files,
        seed=SEED,
        draws=SAMPLES,
        documents=printed,
        questions=qa,
        separate=held,
        decision=decision,
        cost=receipt(cg, t),
    )
    write(OUT, record)
    print(sha(OUT), decision, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
