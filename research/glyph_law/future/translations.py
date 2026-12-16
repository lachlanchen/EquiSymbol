"""Compare fixed signatures over the exact same held prompts and donors."""

from time import perf_counter
import sys
import numpy as np

from radial.ilm import redraw
from research import score_ilm_external as grade
from research.glyph_law import translations as base, inputs as src
from research.glyph_law.translations import TASK, N, SEED
from research.glyph_law.future import engine, emit
from research.glyph_law.future.emit import VISUAL
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write

ARMS = (*base.ARMS, *VISUAL)
RESULT = engine.PUBLIC / TASK / "result.json"
LEDGER = engine.LOCAL / TASK / "grades.jsonl.gz"


def interpret(considered, registry, reports, parent):
    fresh = grade.gen
    labels = base.targets(registry[TASK])
    groups, other = grade.organize(labels)
    assert {len(g) for g in groups.values()} == {512}
    spelling = fresh.tokens.lexicon()
    reading = redraw.FeedbackPen().readout
    physical = base.banks()["shared"]
    original = [load_rows(emit.raw(TASK, a, TASK), reports[a]["outputs"][TASK]["file"]) for a in VISUAL]
    for i, (q, r, prior, *observed) in enumerate(
        zip(registry[TASK], labels, parent, *original, strict=True)
    ):
        assert all(prior[k] == r[k] for k in ("id", "key", "corpus", "direction"))
        donor = other[r["id"]]
        assert prior["donor"] == donor["id"]
        out = dict(prior["outputs"])
        for arm, u in zip(VISUAL, observed, strict=True):
            assert q["id"] == r["id"] == u["id"]
            reply = u["reply"]
            a, z, events, digest = grade.marks(q, reply, reading, physical, spelling, enforce=True)
            original_sheet = fresh.record.read(fresh.page(q).page, reply).cells
            assert original_sheet.fingerprint == digest
            period = base.physical_loop(original_sheet.cells)
            events.update(
                loop=int(period > 0),
                loop_ended=int(period > 0 and a["stop"] == "eos" and a["valid"]),
            )
            out[arm] = dict(
                answer=a,
                grades=grade.translated(r, a, donor),
                events=events,
                ink=digest,
                period=period,
            )
            out[arm + "_inverse"] = dict(answer=z, grades=grade.translated(r, z, donor))
        entry = dict(
            id=r["id"],
            key=r["key"],
            corpus=r["corpus"],
            direction=r["direction"],
            donor=donor["id"],
            outputs=out,
        )
        considered.append(entry)
        if i % 128 == 127:
            print("read", i + 1, flush=True)
        yield entry


def estimates(data, *, n=512, trials=N):
    # Every bootstrap replicate draws a row of paired EN and ZH responses.
    # A whole-pair score is the average over its two sides.
    rng = np.random.Generator(np.random.PCG64(SEED))
    pairs = {}
    scores = {}
    means = {}
    views = {}
    for c in grade.source.CORPORA:
        at = rng.integers(n, size=(trials, n))
        order = None
        for lang in grade.source.LANG:
            label = c + "_" + lang
            rows = [r for r in data if (r["corpus"], r["direction"]) == (c, lang)]
            keys = [r["key"] for r in rows]
            assert len(set(keys)) == len(keys) == n
            if order is None:
                order = keys
            assert keys == order
            views[label] = base.group_summary(rows)
            names = list(rows[0]["outputs"])
            v = np.array(
                [
                    [r["outputs"][a]["grades"]["ended_chrf"] for a in names]
                    + [r["outputs"][a]["grades"]["ended_wrong"] for a in ARMS]
                    for r in rows
                ],
                dtype=np.float64,
            )
            assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 + 1e-12
            names = names + [a + "_mismatch" for a in ARMS]
            # Keep the high-water mark independent of the total draw count.
            mu = np.concatenate([v[at[j : j + 100]].mean(1) for j in range(0, trials, 100)])
            pairs[label] = dict(zip(names, v.T, strict=True))
            means[label] = dict(zip(names, mu.T, strict=True))
    assert len(data) == 4 * n
    pairs["macro"] = {
        k: np.concatenate(
            [(pairs[c + "_en"][k] + pairs[c + "_zh"][k]) / 2 for c in grade.source.CORPORA]
        )
        for k in names
    }
    means["macro"] = {k: np.mean([m[k] for m in means.values()], axis=0) for k in names}
    assert all(
        abs(
            pairs["macro"][k].mean()
            - np.mean([v["arms"][k]["scores"]["ended_chrf"] for v in views.values()])
        )
        < 1e-12
        for k in ARMS
    )
    for label, x in pairs.items():
        mu = means[label]
        tests = {}
        for arm in ARMS:
            controls = [arm + "_mismatch"]
            if arm in VISUAL:
                controls.extend(q for q in ARMS if q != arm)
            if arm != "assistant":
                controls += [arm + "_inverse"]
            for other in controls:
                tests[arm + "_minus_" + other] = base.describe(x[arm] - x[other], mu[arm] - mu[other])
        scores[label] = dict(value={k: float(np.mean(v)) for k, v in x.items()}, differences=tests)
    return dict(groups=views, estimates=scores)


def decision(stats):
    grouped = stats["groups"]
    effects = stats["estimates"]
    cmp = effects["macro"]["differences"]
    checks = {
        "positive_vs_" + name: cmp["ahead_minus_" + name]["lo"] > 0
        for name in ("detached", "displaced", "shared")
    }
    parity = {}
    for group, b in grouped.items():
        scores = b["arms"]["ahead"]["scores"]
        effects_here = effects[group]["differences"]
        checks[group + "_stop"] = 10 * scores["ended"] >= 9 * b["n"]
        checks[group + "_mismatch"] = effects_here["ahead_minus_ahead_mismatch"]["lo"] > 0
        for name in ("shared", "detached"):
            checks[group + "_vs_" + name] = effects_here["ahead_minus_" + name]["mean"] >= -0.02
        parity[group] = effects_here["ahead_minus_assistant"]["lo"] > -0.02
    assert len(grouped) == 4 and len(checks) == 19
    return dict(
        conditions=checks,
        passed=all(checks.values()),
        parity=parity,
        text_parity=all(parity.values()) and all(checks.values()),
    )


def verify_earlier(stats, report):
    for group, original in report["groups"].items():
        current = stats["groups"][group]
        assert current["n"] == original["n"]
        assert all(current["arms"][k] == values for k, values in original["arms"].items())
    for group, record in report["estimates"].items():
        current = stats["estimates"][group]["value"]
        assert all(abs(current[k] - v) < 1e-12 for k, v in record["value"].items())


def main(pin, parent_grade):
    start = perf_counter()
    cg = src.bounds(8, False)
    if RESULT.exists() or LEDGER.exists():
        raise FileExistsError("Preserve the original grade")
    registry, reports = emit.check(TASK, pin)
    assert sha(base.RESULT) == parent_grade
    prior = read(base.RESULT)
    assert prior["code"] == sha(base.__file__) and prior["source"] == read(emit.sealed(TASK))["prior"]
    earlier = load_rows(base.LEDGER, prior["file"])
    rows = []
    log = save_rows(LEDGER, interpret(rows, registry, reports, earlier))
    stats = estimates(rows)
    verify_earlier(stats, prior)
    answer = decision(stats)
    cost = src.receipt(cg, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        RESULT,
        dict(
            source=pin,
            prior=parent_grade,
            n=len(rows),
            file=log,
            trials=N,
            seed=SEED,
            code=sha(__file__),
            original_code=prior["code"],
            cost=cost,
            **stats,
            decision=answer,
        ),
    )
    print("terminal", sha(RESULT), answer["passed"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
