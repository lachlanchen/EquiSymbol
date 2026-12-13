"""Paired effects of the page and of the reading with equal visual-prefix length."""

from __future__ import annotations
from time import perf_counter
import sys
import numpy as np
from research import emit_stream_image_controls as active
from research import grade_stream_page_language as baseline
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows
from research.stream_legend import sha, write, read

data = active.data
OUT = data.OUT / "result.json"
HERE = "research/grade_stream_image_controls.py"
TAGS = data.HISTORY + data.ARMS
BASE = data.HISTORY[0]
MARKS = data.FOLDER / "scores.jsonl.gz"
SEED = 125398


def contrast(v, draws):
    d = np.asarray(v, dtype=float)
    lo, hi = np.quantile(d[draws].mean(1), (0.025, 0.975))
    return dict(
        delta=float(d.mean()),
        interval=[float(lo), float(hi)],
        gain=int((d > 0).sum()),
        loss=int((d < 0).sum()),
    )


def analyze(records):
    s = baseline.split(records)
    estimates = {}
    for lang, n in (("en", 96), ("zh", 76)):
        rows = s["read/" + lang]
        units = sorted(rows[BASE])
        assert len(units) == n and set(rows) == set(TAGS)
        draws = np.random.default_rng(SEED).integers(n, size=(10000, n))
        result = {}
        arrays = {}
        for name in TAGS:
            batch = rows[name]
            assert sorted(batch) == units and all(
                [r["number"] for r in batch[u]] == [0, 1] for u in units
            )
            flat = [r for u in units for r in batch[u]]
            counts = {k: sum(q[k] for q in flat) for k in baseline.STAT_COUNT}
            a = {
                k: np.array([r[k] for r in flat], float).reshape(n, 2)
                for k in ("exact", "f1", "eos", "length", "characters")
            }
            arrays[name] = {k: v.mean(1) for k, v in a.items()} | {"both": a["exact"].min(1)}
            result[name] = dict(
                n=2 * n,
                **counts,
                both=int(arrays[name]["both"].sum()),
                **{k: float(a[k].mean()) for k in ("f1", "length", "characters")},
            )
        effects = {
            m: {k: contrast(v - arrays[m][k], draws) for k, v in arrays[BASE].items()} for m in TAGS[1:]
        }
        estimates[lang] = dict(articles=n, scores=result, intact_minus=effects)
    return estimates


def judge(initial, present):
    _, articles, _, _, _ = data.old.old.verify(data.old.TRANSFER)
    gold = baseline.original.reference(articles)
    values = []
    for names, items in ((data.HISTORY, initial), (data.ARMS, present)):
        _, roster, _, responses = items
        filtered = [r for r in roster if r["arm"] in names and r["task"] == "read"]
        by = {r["key"]: r for r in responses}
        for q, r in zip(
            filtered,
            baseline.original.scores(baseline.mark(filtered), articles, responses, gold),
            strict=True,
        ):
            v = by[q["key"]]
            values.append(dict(r, length=len(v["ids"]), characters=len(v["text"]), request=q["key"]))
    assert len(values) == 344 * len(TAGS)
    return values


def main(pin):
    start = perf_counter()
    cg = cpu()
    assert __debug__ and not OUT.exists() and not MARKS.exists()
    present = active.verify(pin)
    initial = active.run.verified(data.PRIOR)
    rows = judge(initial, present)
    result = analyze(rows)
    old = read(baseline.PUB)["summary"]
    for lang, record in result.items():
        for k in data.HISTORY:
            prior = old["read/" + lang]["methods"][k]
            assert all(record["scores"][k][j] == p for j, p in prior.items())
    action = {
        lang + "_" + m: result[lang]["intact_minus"][m]["exact"]["interval"][0] > 0
        for lang in ("en", "zh")
        for m in ("blank", "exchange")
    }
    digest = save_rows(MARKS, rows)
    release = dict(
        freeze=pin,
        prior=data.PRIOR,
        score=digest,
        checks=action,
        both_help=all(action.values()),
        records=len(rows),
        results=result,
        seed=SEED,
        bindings={k: sha(k) for k in (active.HERE, HERE, baseline.HERE, baseline.original.HERE)},
        cost=receipt(cg, start),
    )
    write(OUT, release)
    print("score", sha(OUT), action, release["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
