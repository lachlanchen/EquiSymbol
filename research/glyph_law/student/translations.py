"""Score two small writers on the existing enrollment and a disjoint confirmation sample."""

from time import perf_counter
import sys
import numpy as np

from radial.ilm import redraw
from research import score_ilm_external as grade
from research.glyph_law import translations as base, inputs as src
from research.glyph_law.translations import TASK, N, SEED
from research.glyph_law.student import engine, emit, reserve
from research.glyph_law.student.emit import VISUAL
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write

ARMS = (*base.ARMS, *VISUAL)
SUPPLEMENT = emit.EXTRA
EXTRA_SEED = 8126002


def location(task):
    if task not in (TASK, SUPPLEMENT):
        raise ValueError("Unknown translation roster")
    return engine.PUBLIC / task / "result.json", engine.LOCAL / task / "grades.jsonl.gz"


def labels_for(task, prompts):
    if task == TASK:
        return base.targets(prompts)
    report = reserve.verify(engine.PANEL)
    for k in ("answers", "rows"):
        assert sha(reserve.SOURCE / (k + ".json")) == report["files"][k]
    expected = read(reserve.SOURCE / "answers.json")
    x, y = reserve.base.materialize(read(reserve.SOURCE / "rows.json"))
    if x != prompts or y != expected:
        raise ValueError("Additional source or reference mismatch")
    return expected


def interpret(considered, registry, reports, parent, task):
    fresh = grade.gen
    labels = labels_for(task, registry[task])
    groups, other = grade.organize(labels)
    n = 512 if task == TASK else 112
    assert {len(g) for g in groups.values()} == {n}
    spelling = fresh.tokens.lexicon()
    reader = redraw.FeedbackPen().readout
    banks = base.banks()
    generated = emit.names(task)
    original = [
        load_rows(emit.raw(task, a, task), reports[a]["outputs"][task]["file"]) for a in generated
    ]
    for i, (q, r, prior, *observed) in enumerate(
        zip(registry[task], labels, parent, *original, strict=True)
    ):
        donor = other[r["id"]]
        if task == TASK:
            assert all(prior[k] == r[k] for k in ("id", "key", "corpus", "direction"))
            assert prior["donor"] == donor["id"]
            out = dict(prior["outputs"])
        else:
            assert prior is None
            out = {}
        for arm, u in zip(generated, observed, strict=True):
            physical = banks.get(arm, banks["shared"])
            assert q["id"] == r["id"] == u["id"]
            reply = u["reply"]
            a, z, events, digest = grade.marks(q, reply, reader, physical, spelling, enforce=True)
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


def estimates(data, *, additional=False, n=512, trials=N):
    arms = emit.COMPARISON if additional else ARMS
    seed = EXTRA_SEED if additional else SEED
    # Every bootstrap replicate draws a row of paired EN and ZH responses.
    # A whole-pair score is the average over its two sides.
    rng = np.random.Generator(np.random.PCG64(seed))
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
            if arm in VISUAL:
                controls.extend(q for q in arms if q != arm)
            if arm != "assistant":
                controls += [arm + "_inverse"]
            for other in controls:
                tests[arm + "_minus_" + other] = base.describe(x[arm] - x[other], mu[arm] - mu[other])
        scores[label] = dict(value={k: float(np.mean(v)) for k, v in x.items()}, differences=tests)
    return dict(groups=views, estimates=scores)


def decision(stats):
    e = stats["estimates"]
    groups = stats["groups"]
    support = e["macro"]["differences"]["guided_minus_solo"]["lo"] > 0
    improve = {"positive_macro": support}
    preservation = {}
    text = {}
    for name in VISUAL:
        tests = {}
        parity = {}
        for group, b in groups.items():
            table = b["arms"][name]["scores"]
            here = e[group]["differences"]
            valid = 10 * table["ended"] >= 9 * b["n"]
            if name == "guided":
                improve[group + "_stop"] = valid
                improve[group + "_mean"] = here["guided_minus_solo"]["mean"] >= -0.02
            tests[group + "_stop"] = valid
            tests[group + "_source"] = here[name + "_minus_" + name + "_mismatch"]["lo"] > 0
            for other in ("shared", "address"):
                tests[group + "_vs_" + other] = here[name + "_minus_" + other]["lo"] > -0.02
            if "assistant" in b["arms"]:
                parity[group] = here[name + "_minus_assistant"]["lo"] > -0.02
        assert len(tests) == 16 and len(parity) in (0, 4)
        preservation[name] = dict(conditions=tests, passed=all(tests.values()))
        if parity:
            text[name] = dict(conditions=parity, passed=all(parity.values()))
    assert len(improve) == 9
    return dict(
        transfer=dict(conditions=improve, passed=all(improve.values())),
        preservation=preservation,
        text=text,
    )


def verify_earlier(stats, report):
    for group, original in report["groups"].items():
        current = stats["groups"][group]
        assert current["n"] == original["n"]
        assert all(current["arms"][k] == values for k, values in original["arms"].items())
    for group, record in report["estimates"].items():
        current = stats["estimates"][group]["value"]
        assert all(abs(current[k] - v) < 1e-12 for k, v in record["value"].items())


def main(task, pin, reference):
    start = perf_counter()
    cg = src.bounds(8, False)
    path, ledger = location(task)
    if path.exists() or ledger.exists():
        raise FileExistsError("Preserve the first grade")
    registry, reports = emit.check(task, pin)
    if task == TASK:
        assert sha(base.RESULT) == reference
        previous = read(base.RESULT)
        assert (
            previous["code"] == sha(base.__file__)
            and previous["source"] == read(emit.sealed(task))["prior"]
        )
        parent = load_rows(base.LEDGER, previous["file"])
        n = 512
        seed = SEED
    else:
        n = 112
        seed = EXTRA_SEED
        # An additional comparison uses the very same release for every arm.
        if reference != sha(emit.sealed(TASK)):
            raise ValueError("Supply the signed main enrollment")
        _, first = emit.check(TASK, reference)
        for arm, b in reports.items():
            assert all(b[k] == first[arm][k] for k in ("release", "model", "parameters"))
        parent = [None] * len(registry[task])
    rows = []
    digest = save_rows(ledger, interpret(rows, registry, reports, parent, task))
    stats = estimates(rows, n=n, additional=task == SUPPLEMENT)
    if task == TASK:
        verify_earlier(stats, previous)
    answer = decision(stats)
    cost = src.receipt(cg, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        path,
        dict(
            source=pin,
            reference=reference,
            task=task,
            n=len(rows),
            file=digest,
            trials=N,
            seed=seed,
            code=sha(__file__),
            original_code=sha(base.__file__),
            cost=cost,
            **stats,
            decision=answer,
        ),
    )
    print("terminal", sha(path), task, answer["transfer"]["passed"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
