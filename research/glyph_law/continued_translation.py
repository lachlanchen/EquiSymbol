"""Compare fixed signatures over the exact same held prompts and donors."""

from time import perf_counter
import numpy as np

from radial.ilm import redraw
from research import score_ilm_external as grade
from research.glyph_law import translations as base, inputs as src
from research.glyph_law.translations import TASK, N, SEED
from research.glyph_law.continuations import Panel, raw
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write


def interpret(panel, considered, registry, reports, parent):
    fresh = grade.gen
    labels = base.targets(registry[TASK])
    groups, other = grade.organize(labels)
    assert {len(g) for g in groups.values()} == {512}
    spelling = fresh.tokens.lexicon()
    reading = redraw.FeedbackPen().readout
    physical = base.banks()["shared"]
    original = [load_rows(raw(TASK, a, TASK), reports[a]["outputs"][TASK]["file"]) for a in panel.arms]
    for i, (q, r, prior, *observed) in enumerate(
        zip(registry[TASK], labels, parent, *original, strict=True)
    ):
        assert all(prior[k] == r[k] for k in ("id", "key", "corpus", "direction"))
        donor = other[r["id"]]
        assert prior["donor"] == donor["id"]
        out = dict(prior["outputs"])
        for arm, u in zip(panel.arms, observed, strict=True):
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


def estimates(panel, data, *, n=512, trials=N):
    arms = base.ARMS + panel.arms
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
                    + [r["outputs"][a]["grades"]["ended_wrong"] for a in arms]
                    for r in rows
                ],
                dtype=np.float64,
            )
            assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 + 1e-12
            names = names + [a + "_mismatch" for a in arms]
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
        for k in arms
    )
    for label, x in pairs.items():
        mu = means[label]
        tests = {}
        for arm in arms:
            controls = [arm + "_mismatch"]
            if arm in panel.arms:
                controls.extend(q for q in arms if q != arm)
            if arm != "assistant":
                controls += [arm + "_inverse"]
            for other in controls:
                tests[arm + "_minus_" + other] = base.describe(x[arm] - x[other], mu[arm] - mu[other])
        scores[label] = dict(value={k: float(np.mean(v)) for k, v in x.items()}, differences=tests)
    return dict(groups=views, estimates=scores)


def decision(stats, arm):
    # Carry forward the original near-Dense criterion for every Shared continuation.
    baseline = base.decision(stats, arm)
    effects = stats["estimates"]
    macro = effects["macro"]["differences"]
    tests = {
        group + "_vs_shared": record["differences"][arm + "_minus_shared"]["mean"] >= -0.02
        for group, record in effects.items()
        if group != "macro"
    }
    tests["macro_vs_shared"] = macro[arm + "_minus_shared"]["lo"] > -0.02
    criteria = baseline["conditions"] | {arm + "_minus_dense": macro[arm + "_minus_dense"]["lo"] > -0.02}
    assert len(tests) == 5
    return dict(
        preservation=tests,
        retained=all(tests.values()),
        conditions=criteria,
        passed=all(tests.values()) and all(criteria.values()),
        text=baseline["text"],
    )


def verify_earlier(stats, report):
    for group, original in report["groups"].items():
        current = stats["groups"][group]
        assert current["n"] == original["n"]
        assert all(current["arms"][k] == values for k, values in original["arms"].items())
    for group, record in report["estimates"].items():
        current = stats["estimates"][group]["value"]
        assert all(abs(current[k] - v) < 1e-12 for k, v in record["value"].items())


def assess(panel: Panel, home, pin, parent_grade):
    result = panel.root / TASK / "result.json"
    ledger = home / TASK / "grades.jsonl.gz"
    start = perf_counter()
    cg = src.bounds(8, False)
    if result.exists() or ledger.exists():
        raise FileExistsError("Preserve the original grade")
    registry, reports = panel.check(TASK, pin)
    assert sha(base.RESULT) == parent_grade
    prior = read(base.RESULT)
    assert prior["code"] == sha(base.__file__) and prior["source"] == read(panel.sealed(TASK))["prior"]
    earlier = load_rows(base.LEDGER, prior["file"])
    rows = []
    log = save_rows(ledger, interpret(panel, rows, registry, reports, earlier))
    stats = estimates(panel, rows)
    verify_earlier(stats, prior)
    answer = {a: decision(stats, a) for a in panel.arms}
    cost = src.receipt(cg, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        result,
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
    print("terminal", sha(result), {a: q["passed"] for a, q in answer.items()}, flush=True)
