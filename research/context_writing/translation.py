"""Recount every answer, preserving the original bilingual pairing."""

from time import perf_counter
import sys
import numpy as np

from radial.ilm import redraw
from research import score_ilm_external as grade
from research.glyph_law import translations as base, inputs as src
from research.glyph_law.translations import TASK, N, SEED
from research.glyph_law.student import translations as prior_study
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write
from . import replies as emit, reserve as material
from .engine import ARMS as VISUAL
from .replies import ARMS, FRESH

SEEDS = {TASK: SEED, prior_study.SUPPLEMENT: prior_study.EXTRA_SEED, FRESH: 602965}


def groups_for(labels, task):
    if task != FRESH:
        return grade.organize(labels)
    groups = {"opus_" + lang: [] for lang in grade.source.LANG}
    assert all(y["corpus"] == "opus" for y in labels)
    for r in labels:
        groups["opus_" + r["direction"]].append(r)
    other = {}
    for group in groups.values():
        if len(group) < 2:
            raise ValueError("Need a distinct mismatched pairing")
        for x, y in zip(group, group[1:] + group[:1], strict=True):
            assert x["answer"] != y["answer"] and x["key"] != y["key"]
            other[x["id"]] = y
    assert len(other) == len(labels)
    return groups, other


def labels_for(task, sources, pin):
    if task != FRESH:
        return prior_study.labels_for(task, sources)
    record = material.approved(pin)
    for k, sig in record["assets"].items():
        assert sha(material.DATA / (k + ".json")) == sig
    rows = read(material.DATA / "rows.json")
    prompts, labels = material.base.materialize(rows)
    assert sources == prompts and labels == read(material.DATA / "answers.json")
    return labels


def interpret(considered, registry, reports, parent, task, pin):
    fresh = grade.gen
    labels = labels_for(task, registry[task], pin)
    groups, other = groups_for(labels, task)
    assert all(len(groups) * len(g) == len(labels) for g in groups.values())
    spelling = fresh.tokens.lexicon()
    reader = redraw.FeedbackPen().readout
    banks = base.banks()
    generated = ARMS if task == FRESH else VISUAL
    original = [
        load_rows(emit.raw(task, a, task), reports[a]["tasks"][task][task]["file"]) for a in generated
    ]
    for i, (q, r, prior, *observed) in enumerate(
        zip(registry[task], labels, parent, *original, strict=True)
    ):
        donor = other[r["id"]]
        if task != FRESH:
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


def estimates(data, *, task, n, trials=N):
    arms = ARMS
    corpora = ("opus",) if task == FRESH else grade.source.CORPORA
    seed = SEEDS[task]
    # Every bootstrap replicate draws a row of paired EN and ZH responses.
    # A whole-pair score is the average over its two sides.
    rng = np.random.Generator(np.random.PCG64(seed))
    pairs = {}
    scores = {}
    means = {}
    views = {}
    for c in corpora:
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
    assert len(data) == 2 * len(corpora) * n
    pairs["macro"] = {
        k: np.concatenate([(pairs[c + "_en"][k] + pairs[c + "_zh"][k]) / 2 for c in corpora])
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
    tests = {}
    for arm in VISUAL:
        group = {}
        for k, g in stats["groups"].items():
            numbers = g["arms"][arm]["scores"]
            diff = stats["estimates"][k]["differences"]
            group[k] = dict(
                retains=diff[arm + "_minus_guided"]["lo"] > -0.02,
                finishes=10 * numbers["ended"] >= 9 * g["n"],
                responsive=diff[arm + "_minus_" + arm + "_mismatch"]["lo"] > 0,
            )
        tests[arm] = dict(
            groups=group,
            passes=all(v["retains"] and v["finishes"] for v in group.values()),
            responsive=all(v["responsive"] for v in group.values()),
        )
    return tests


def result(task):
    if task not in SEEDS:
        raise ValueError("Unknown cohort")
    return emit.PUBLIC / (task + ".json")


def main(task, seal, control):
    t = perf_counter()
    root = src.bounds(8, False)
    out = result(task)
    ledger = material.LOCAL / task / "grades.jsonl.gz"
    if out.exists() or ledger.exists():
        raise FileExistsError("Keep initial evaluation")
    release, reports = emit.close(seal)
    registry = emit.prompts(task, release["binding"])
    pin = release["binding"]["panel"]
    if task == FRESH:
        if control != pin:
            raise ValueError("Authenticate the translation enrollment")
        n = material.approved(pin)["selection"]["selected"]
        parent = [None] * (2 * n)
    else:
        doc, path = prior_study.location(task)
        if sha(doc) != control:
            raise ValueError("Authenticate prior translation grades")
        earlier = read(doc)
        assert earlier["source"] == release["original"][task]
        assert earlier["code"] == sha(prior_study.__file__)
        parent = load_rows(path, earlier["file"])
        n = 512 if task == TASK else 112
    rows = []
    digest = save_rows(ledger, interpret(rows, registry, reports, parent, task, pin))
    assert list(load_rows(ledger, digest)) == rows
    stats = estimates(rows, task=task, n=n)
    if task != FRESH:
        for key, item in earlier["estimates"].items():
            for arm in ARMS[:1]:
                new = stats["estimates"][key]
                assert item["value"][arm] == new["value"][arm]
                name = arm + "_minus_" + arm + "_mismatch"
                assert item["differences"][name] == new["differences"][name]
            if key != "macro":
                assert stats["groups"][key]["arms"]["guided"] == earlier["groups"][key]["arms"]["guided"]
    check = decision(stats)
    cost = src.receipt(root, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        out,
        dict(
            source=seal,
            reference=control,
            task=task,
            n=len(rows),
            file=digest,
            trials=N,
            seed=SEEDS[task],
            code=sha(__file__),
            cost=cost,
            **stats,
            decision=check,
        ),
    )
    print("terminal", task, sha(out), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
