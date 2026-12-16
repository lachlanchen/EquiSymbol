"""Accuracy of the returned physical intervals, with paired article-level uncertainty."""

from __future__ import annotations
from research.answer_prediction import grade as first
from research.answer_prediction.grade import group, compare, delta, MAIN, SEED, DRAWS, BASE
import sys
from time import perf_counter
import numpy as np

from research import grade_stream_parallel as previous
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, sha, write
from research.stream_exam_kit import save_rows, load_rows
from . import verify, emit


PRIOR = "5ffa6541bc8c08e08393e7d6b8cb01a3d75e830cc8f667c5f7f03b9bc5a536d8"
RESULT = emit.PUBLIC / "result.json"
LEDGER = emit.PUBLIC / "grades.jsonl.gz"
COMPARATORS = ("predict", "direct", "displaced", "more", "together", "pages")
NAMES = (*emit.NAMES, *COMPARATORS)
TESTS = (
    *(("aligned", k) for k in NAMES if k != "aligned"),
    *((k, "pages") for k in emit.NAMES if k != "aligned"),
    ("blocked", "more"),
    ("fixed", "offset"),
)


def archive(records, teacher_study):
    """Require the same exposed addresses, membership and source pictures."""
    if not teacher_study or sha(first.RESULT) != teacher_study or sha(previous.RESULT) != PRIOR:
        raise ValueError("Require the earlier visual study")
    old = read(first.RESULT)
    assert old["prior"] == PRIOR and old["controls"] == read(previous.RESULT)["ledger"]
    assert read(previous.RESULT)["freeze"] == emit.PREVIOUS
    assert old["answers"] == sha(first.emit.FREEZE)
    others = load_rows(first.LEDGER, old["ledger"])
    for r, ref in zip(records, others, strict=True):
        assert r == ref | {"arms": r["arms"]}
        assert tuple(r["arms"]) == emit.NAMES
        assert tuple(ref["arms"]) == first.NAMES
        r["arms"].update({k: ref["arms"][k] for k in COMPARATORS})
        assert tuple(r["arms"]) == NAMES
    return old["ledger"]


def summarize(ys, draws, docs, erased):
    total = len(docs)
    scores = {
        k: dict(
            correct=int(ys[k].sum()),
            fraction=float(ys[k].mean()),
            interval=np.percentile(draws[k], [2.5, 97.5]).tolist(),
        )
        for k in NAMES
    }
    tests = {a + "-" + b: delta(ys[a], ys[b], draws[a], draws[b]) for a, b in TESTS}
    erasures = {}
    if erased:
        for k in NAMES:
            other = k + "/erased"
            erasures[k] = dict(
                **delta(ys[k], ys[other], draws[k], draws[other]), removed=int(ys[other].sum())
            )
    return dict(
        questions=total, articles=len(set(docs)), scores=scores, contrasts=tests, erasure=erasures
    )


def array(rows):
    return np.asarray([[r["arms"][k]["exact"] for k in NAMES] for r in rows], dtype=np.int8)


def panel(items, erased, seed, dual, reps):
    y = array(items)
    names = list(NAMES)
    docs = [r["article"] for r in items]
    if erased:
        # DRCD erases a physical question before observation. In the two
        # MLQA rosters the original question is erased after observation.
        for intact, blank in zip(items, erased, strict=True):
            assert all(
                intact[key] == blank[key] for key in ("uid", "p_pixels", "article", "slot", "sizes")
            )
            assert (intact["q_pixels"] == blank["q_pixels"]) == (intact["section"] != "development")
        y = np.concatenate([y, array(erased)], axis=1)
        names.extend(k + "/erased" for k in NAMES)
    ys, draws = compare(y, names, docs, seed, reps)
    out = summarize(ys, draws, docs, bool(erased))
    if dual:
        assert docs[::2] == docs[1::2] and len(set(docs)) == len(docs) // 2
        assert all(x["slot"] == i % 2 for i, x in enumerate(items))
        good, bad = y[0::2] * y[1::2], (1 - y[0::2]) * (1 - y[1::2])
        rates, replicas = compare(good, names, docs[::2], seed, reps)
        out["both"] = summarize(rates, replicas, docs[::2], bool(erased))
        out["neither"] = {k: int(bad[:, j].sum()) for j, k in enumerate(NAMES)}
    return out, draws


def evaluate(rows, reps=DRAWS):
    groups = group(rows)
    assert [len(groups[k]) for k in MAIN] == [498, 705, 606]
    panels = {}
    primary = []
    rest = sorted(k for k in groups if k not in MAIN and "/erased/" not in k)
    for j, k in enumerate([*MAIN, *rest]):
        section, view, language = k.split("/")
        erased = (
            groups.get("/".join((section, "erased", language)))
            if view in ("same", "mixed", "original")
            else None
        )
        result, dist = panel(groups[k], erased, SEED + j, section == "mixed", reps)
        panels[k] = result
        if k in MAIN:
            primary.append(dist)
    means = {k: float(np.mean([panels[g]["scores"][k]["fraction"] for g in MAIN])) for k in NAMES}
    curves = {k: np.mean([d[k] for d in primary], axis=0) for k in NAMES}
    contrasts = {
        a + "-" + b: dict(
            delta=means[a] - means[b],
            interval=np.percentile(curves[a] - curves[b], [2.5, 97.5]).tolist(),
        )
        for a, b in TESTS
    }

    def limits(a, b):
        return contrasts[a + "-" + b]["interval"][0] > 0

    def retained(a, b):
        return all(panels[g]["contrasts"][a + "-" + b]["delta"] >= -0.03 - 1e-12 for g in MAIN)

    def uses_question(a):
        return all(panels[g]["erasure"][a]["interval"][0] > 0 for g in MAIN)

    p = dict(
        aligned=limits("aligned", "blocked"),
        specific=limits("aligned", "offset"),
        retention=retained("aligned", "blocked"),
        erasure=uses_question("aligned"),
    )
    d = dict(
        adaptive=limits("aligned", "fixed"),
        retention=retained("aligned", "fixed"),
        erasure=uses_question("aligned"),
    )
    cost = {}
    weights = emit.train.task.COUNT
    for k in emit.NAMES:
        per = {g: panels[g]["contrasts"][k + "-pages"]["interval"][0] >= -0.03 - 1e-12 for g in MAIN}
        cost[k] = dict(per_panel=per, comparable=all(per.values()) and 100 * weights <= BASE)
    decision = dict(
        prediction=all(p.values()),
        adaptive=all(d.values()),
        forecast_checks=p,
        pooling_checks=d,
        parameters=weights,
        parameters_ratio=BASE / weights,
        quality_at_100x=cost,
    )
    return dict(panels=panels, macro=means, contrasts=contrasts, decision=decision)


def code():
    return {
        k: sha(k)
        for k in sorted(
            {
                *previous.FILES,
                "research/answer_prediction/grade.py",
                "research/pooled_reader/grade.py",
                "research/grade_stream_parallel.py",
            }
        )
    }


def main(pin, proof, comparator, drawing):
    t = perf_counter()
    c = cpu()
    if not __debug__ or RESULT.exists() or LEDGER.exists():
        raise FileExistsError(RESULT)
    spec, items = verify.checked(pin, proof)
    before = code()
    assert sha(emit.prior.FREEZE) == emit.PREVIOUS
    rows = list(previous.outcomes(items, read(emit.prior.FREEZE), {}))
    assert len(rows) == spec["requests"] == 6752
    controls = archive(rows, comparator)
    result = evaluate(rows)
    old = read(first.RESULT)
    for k in COMPARATORS:
        assert result["macro"][k] == old["macro"][k]
        for panel, s in result["panels"].items():
            assert s["scores"][k] == old["panels"][panel]["scores"][k]
    path = emit.PUBLIC / "drawing.json"
    assert sha(path) == drawing
    draw = read(path)
    assert draw["trial"] == spec["bindings"]["trial"]
    assert draw["fits"] == {
        emit.train.task.DRAW: spec["bindings"]["pretrain"],
        **spec["bindings"]["terminals"],
    }
    decision = result["decision"]
    threshold = decision["quality_at_100x"]["aligned"]["comparable"]
    decision.update(restoration=draw["methods"]["aligned"]["retained"], hundredfold_parameters=threshold)
    h = save_rows(LEDGER, rows)
    assert list(load_rows(LEDGER, h)) == rows and before == code() and pin == sha(emit.FREEZE)
    write(
        RESULT,
        dict(
            **result,
            answers=pin,
            proof=proof,
            controls=controls,
            comparator=comparator,
            drawing=drawing,
            prior=PRIOR,
            seed=SEED,
            draws=DRAWS,
            ledger=h,
            code=before,
            cost=receipt(c, t),
        ),
    )
    print(result["decision"], sha(RESULT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
