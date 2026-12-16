"""Bounded drawing search, scored on free, physically committed answers."""

from collections import Counter
import sys
from time import perf_counter
import numpy as np
from research.glyph_law.paths import emit as e, replay
from research.glyph_law import translations as base
from research.glyph_law.translations import grade, redraw
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows, save_rows

RESULT = e.PUBLIC / "result.json"
LEDGER = e.PRIVATE / "grades.jsonl.gz"
WAYS = ("one", "two", "four")
ALSO = ("shared", "assistant")
COMPARE = tuple(
    (a, b) for a in WAYS for b in (*ALSO, a + "_mismatch", a + "_inverse", *WAYS[: WAYS.index(a)])
)


def qualify(freeze, verified, original):
    prompts, parent, cards = e.check(freeze)
    if not original or not verified or sha(replay.DEST) != verified or sha(base.RESULT) != original:
        raise ValueError("Require the new replay and the original sealed assessment")
    original_doc = read(base.RESULT)
    assert original_doc["source"] == read(e.FREEZE)["prior"] and original_doc["code"] == sha(
        base.__file__
    )
    assert original_doc["file"] == sha(base.LEDGER)
    checks = read(replay.DEST)
    assert checks["pin"] == freeze and checks["code"] == sha(replay.__file__)
    assert checks["parity"] == replay.parity(prompts, parent, cards)
    return prompts, cards, original_doc, checks


def grade_rows(known, prompts, cards, prior):
    labels = base.targets(prompts)
    groups, donors = grade.organize(labels)
    assert {len(g) for g in groups.values()} == {512}
    lexicon = grade.gen.tokens.lexicon()
    reading = redraw.FeedbackPen().readout
    physical = base.banks()["shared"]
    original = load_rows(base.LEDGER, prior["file"])
    observed = [load_rows(e.files(k)[1], cards[k]["file"]) for k in e.ARMS]
    for i, (q, r, old, *records) in enumerate(zip(prompts, labels, original, *observed, strict=True)):
        assert all(old[key] == r[key] for key in ("id", "key", "corpus", "direction"))
        assert r["corpus"] + "_" + r["direction"] == e.strata(i)
        donor = donors[r["id"]]
        assert old["donor"] == donor["id"]
        outputs = {a: old["outputs"][a] for a in ALSO}
        for method, record in zip(WAYS, records, strict=True):
            assert r["id"] == record["id"] == q["id"]
            reply = record["reply"]
            a, inverse, events, digest = grade.marks(q, reply, reading, physical, lexicon, enforce=True)
            cells = grade.gen.record.read(grade.gen.page(q).page, reply).cells
            assert cells.fingerprint == digest == reply["answer"]
            loop = base.physical_loop(cells.cells)
            events.update(
                loop=int(loop > 0), loop_ended=int(loop > 0 and a["stop"] == "eos" and a["valid"])
            )
            outputs[method] = dict(
                answer=a, ink=digest, events=events, period=loop, grades=grade.translated(r, a, donor)
            )
            outputs[method + "_inverse"] = dict(
                answer=inverse, grades=grade.translated(r, inverse, donor)
            )
        row = dict(
            id=q["id"],
            key=r["key"],
            corpus=r["corpus"],
            direction=r["direction"],
            donor=donor["id"],
            outputs=outputs,
        )
        known.append(row)
        yield row


def checks(stats):
    diff = stats["macro"]["differences"]
    test = {a: diff["four_minus_" + a]["lo"] > 0 for a in ("one", "shared")}
    text = {}
    for key, result in stats["groups"].items():
        counts = result["observed"]
        totals = counts["arms"]["four"]["scores"]
        d = result["differences"]
        test[key + "_valid"] = 10 * totals["ended"] >= 9 * counts["n"]
        test[key + "_source"] = d["four_minus_four_mismatch"]["lo"] > 0
        test[key + "_one"] = d["four_minus_one"]["mean"] >= -0.02
        text[key] = d["four_minus_assistant"]["lo"] > -0.02
    assert len(test) == 14 and len(text) == 4
    return dict(criteria=test, passed=all(test.values()), text=text, text_parity=all(text.values()))


def one_stats(x, y):
    names = (*WAYS, *ALSO, *(a + "_mismatch" for a in WAYS), *(a + "_inverse" for a in WAYS))
    obs = dict(zip(names, x.T, strict=True))
    repeat = dict(zip(names, y.T, strict=True))
    return dict(
        scores={a: float(v.mean()) for a, v in obs.items()},
        differences={
            a + "_minus_" + b: base.describe(obs[a] - obs[b], repeat[a] - repeat[b]) for a, b in COMPARE
        },
    )


def estimate(rows, trials=base.N, n=512):
    rng = np.random.Generator(np.random.PCG64(base.SEED))
    values, boots, groups = [], [], {}
    assert len(rows) == 4 * n
    for corpus in ("opus", "flores"):
        draw = rng.integers(n, size=(trials, n))
        order = None
        block = []
        for lang in ("en", "zh"):
            subset = [r for r in rows if r["corpus"] == corpus and r["direction"] == lang]
            keys = [r["key"] for r in subset]
            assert len(set(keys)) == len(keys) == n and (order is None or order == keys)
            order = keys
            x = []
            transitions = Counter()
            for r in subset:
                o = r["outputs"]
                x.append(
                    [o[a]["grades"]["ended_chrf"] for a in (*WAYS, *ALSO)]
                    + [o[a]["grades"]["ended_wrong"] for a in WAYS]
                    + [o[a + "_inverse"]["grades"]["ended_chrf"] for a in WAYS]
                )
                b, d = o["one"], o["four"]
                old, new = b["grades"]["ended"], d["grades"]["ended"]
                transitions.update(
                    same_ink=int(b["ink"] == d["ink"]),
                    neither=int(not old and not new),
                    both=int(old and new),
                    ended_gain=int(new and not old),
                    ended_loss=int(old and not new),
                )
            x = np.asarray(x, dtype=np.float64)
            assert np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1 + 1e-12
            v = np.concatenate([x[idx].mean(1) for idx in np.array_split(draw, max(1, trials // 100))])
            groups[corpus + "_" + lang] = dict(
                observed=base.group_summary(subset), transitions=dict(transitions), **one_stats(x, v)
            )
            block.append(x)
            boots.append(v)
        values.append(np.mean(block, axis=0))
    return dict(groups=groups, macro=one_stats(np.concatenate(values), np.mean(boots, axis=0)))


def main(freeze, verified, original):
    start = perf_counter()
    cg = e.src.bounds(8, False)
    if RESULT.exists() or LEDGER.exists():
        raise FileExistsError("Keep the original grade")
    prompts, cards, prior, credentials = qualify(freeze, verified, original)
    rows = []
    log = save_rows(LEDGER, grade_rows(rows, prompts, cards, prior))
    stats = estimate(rows)
    decision = checks(stats)
    cost = e.src.receipt(cg, start)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        RESULT,
        dict(
            code=sha(__file__),
            source=freeze,
            replay=verified,
            prior=original,
            parity=credentials["parity"],
            seed=base.SEED,
            trials=base.N,
            file=log,
            n=len(rows),
            decision=decision,
            **stats,
            cost=cost,
        ),
    )
    print("terminal", sha(RESULT), decision["passed"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
