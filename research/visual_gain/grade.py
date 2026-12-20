"""Evaluate the policy using the emitted marks, even when batching changes a reply."""

from __future__ import annotations
from collections import Counter, defaultdict
import itertools
import sys
import numpy as np
from research.visual_dialogue import common as c, grade as original, single, capture
from . import inputs as b, collect, fit, roster as q


def agreement(entry, first, second):
    arm = second if entry["active"] else first
    return single.change(arm, entry)


def transfers(rows):
    modes = {}
    for key in [None, True, False]:
        part = [x["agreement"] for x in rows if key is None or x["active"] == key]
        modes[{None: "total", True: "on", False: "off"}[key]] = dict(
            n=len(part),
            matched={k: sum(bool(x[k]) for x in part) for k in rows[0]["agreement"]},
        )
    return modes


def names(obj):
    """The original three-slot reduction uses untouched, answers, predict, in order."""
    if isinstance(obj, dict):
        return {
            k.replace("predict", "adaptive").replace("answers", "predict"): names(v)
            for k, v in obj.items()
        }
    return obj


def visual(pin):
    proof = collect.closure("visual", pin)
    history, _ = collect.records("visual", "adaptive", proof["arms"]["adaptive"])
    cases, old, truth = original.open_panel(b.EARLIER)
    earlier = c.read(c.E / "freeze.json", b.EARLIER)
    full = {a: capture.outputs(a, earlier["arms"][a]) for a in b.CAL}
    now = {}
    transfers_by_task = defaultdict(list)
    for switched, u, p in zip(history, full["untouched"], full["predict"], strict=True):
        for key in (
            "id",
            "row",
            "task",
            "view",
            "limit",
            "input",
            "group",
            "page",
            "question",
        ):
            assert switched[key] == p[key] == u[key]
        k = (u["id"], u["view"])
        now[k] = switched["record"]
        row = dict(
            id=u["id"],
            task=u["task"],
            view=u["view"],
            score=switched["score"],
            active=switched["active"],
            agreement=agreement(switched, u, p),
        )
        transfers_by_task[u["task"] + "/" + u["view"]].append(row)
    assert len(now) == len(history) == 3271 and set(now) == set(old["untouched"])
    # Replay the exact published estimator with the two fixed comparators.
    scores = list(
        original.evaluate(
            cases,
            dict(untouched=old["untouched"], answers=old["predict"], predict=now),
            truth,
        )
    )
    effects = original.aggregate(scores)
    previous = c.read(c.E / "result.json", b.PREVIOUS)
    for k, subset in effects.items():
        for a, source in [("untouched", "untouched"), ("answers", "predict")]:
            assert subset["metrics"][a] == previous["metrics"][k]["metrics"][source]
    order = list(itertools.chain.from_iterable(transfers_by_task.values()))
    transfer = c.rows(q.W / "visual-transfer.jsonl.gz", order)
    file = c.rows(
        q.W / "visual-scores.jsonl.gz",
        (dict(row, scores=names(row["scores"])) for row in scores),
    )
    return dict(
        scores=file,
        transfer=transfer,
        change=transfers(order),
        by_task={k: transfers(v) for k, v in transfers_by_task.items()},
        metrics=names(effects),
        decision=names(original.conditions(effects, "predict", "untouched")),
        seed=original.SEED,
        draws=original.REPEATS,
    )


def compare_docs(seq):
    ids = defaultdict(list)
    for item in seq:
        ids[item["family"]].append(item)
    if len(ids) < 100:
        raise ValueError("Fewer than 100 document families")
    averages = np.array(
        [
            np.mean([[u["scores"][a]["score"] for a in b.ARMS] for u in group], axis=0)
            for group in ids.values()
        ]
    )
    idx = np.random.Generator(np.random.PCG64(q.SEED)).integers(
        len(ids), size=(10000, len(ids))
    )
    contrasts = {}
    arms = {}
    for i, a in enumerate(b.ARMS):
        values = [x["scores"][a] for x in seq]
        arms[a] = dict(
            doc_mean=float(averages[:, i].mean()),
            segment_mean=float(np.mean([v["score"] for v in values])),
            exact=sum(v["exact"] for v in values),
            clean=sum(v["clean"] for v in values),
            blank=sum(v["blank"] for v in values),
            stops=Counter(v["stop"] for v in values),
            decisions=sum(v["feedback"] for v in values),
        )
        for j, prior in enumerate(b.ARMS[:i]):
            d = averages[:, i] - averages[:, j]
            lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
            contrasts[a + "-" + prior] = dict(
                mean=float(np.mean(d)),
                lower=float(lo),
                upper=float(hi),
                wins=int((d > 0).sum()),
                losses=int((d < 0).sum()),
                ties=int((d == 0).sum()),
            )
    return dict(
        n=len(seq),
        documents=len(ids),
        metrics=arms,
        paired=contrasts,
        change=transfers(seq),
        passed=bool(contrasts["adaptive-untouched"]["lower"] > -0.02),
    )


def wmt(pin):
    obj, cases, targets = collect.targets("wmt23", pin)
    arms = {}
    for a, h in obj["arms"].items():
        history, _ = collect.records("wmt23", a, h)
        arms[a] = fit.ordered(cases, history)
    records = []
    by = defaultdict(list)
    for i, (x, y) in enumerate(zip(cases, targets, strict=True)):
        u, p, g = [arms[a][i] for a in b.ARMS]
        assert u["input"] == p["input"] == g["input"]
        scores = {
            a: original.rate(arms[a][i]["record"], dict(task="wmt22"), [y["answer"]])
            for a in b.ARMS
        }
        key = {"en": "zh-en", "zh": "en-zh"}[x["direction"]]
        row = dict(
            id=x["id"],
            family=x["family"],
            direction=key,
            scores=scores,
            active=g["active"],
            score=g["score"],
            agreement=agreement(g, u, p),
        )
        records.append(row)
        by[key].append(row)
    file = c.rows(q.W / "wmt23-scores.jsonl.gz", records)
    assert set(by) == {"en-zh", "zh-en"}
    metrics = {k: compare_docs(v) for k, v in by.items()}
    return dict(
        scores=file,
        directions=metrics,
        change=transfers(records),
        passed=all(x["passed"] for x in metrics.values()),
        seed=q.SEED,
        draws=10000,
    )


def run(visual_pin, wmt_pin):
    t = c.start()
    prior = collect.closure("visual", visual_pin)
    fresh = collect.closure("wmt23", wmt_pin)
    assert prior["fit"] == fresh["fit"] and prior["planes"] == fresh["planes"]
    files = {
        **prior["bindings"],
        **fresh["bindings"],
        str(q.E / "visual-freeze.json"): visual_pin,
        str(q.E / "wmt23-freeze.json"): wmt_pin,
        **c.pins([q.R / "grade.py", c.R / "single.py"]),
    }
    orig = visual(visual_pin)
    new = wmt(wmt_pin)
    decision = dict(
        visual=orig["decision"]["passed"],
        wmt23=new["passed"],
        repair=orig["decision"]["passed"] and new["passed"],
        general="separate",
    )
    c.verify(files)
    result = dict(
        bindings=files,
        visual=orig,
        wmt23=new,
        fit=prior["fit"],
        decision=decision,
        cost=c.cost(t),
    )
    print(
        "result",
        c.save(q.E / "result.json", result),
        decision,
        result["cost"],
        flush=True,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
