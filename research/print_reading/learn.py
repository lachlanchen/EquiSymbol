"""Learn on the teacher split. Issue new decisions without seeing any test outputs."""

from collections import Counter, defaultdict
import re
import sys
import unicodedata
import numpy as np
from . import closure
from .collect import C, E, W, c, s, q, frames, START, HELD

FIT = E / "fit.json"
ASSIGNMENT = E / "decision.json"
WEIGHTS = W / "selector.npz"
CHOICES = W / "choices.jsonl.gz"
TRAIN = W / "observations.jsonl.gz"


def decimal(raw):
    return s.number(unicodedata.normalize("NFKC", raw).replace("−", "-"))


def assess(group, response, ref):
    if group not in s.GROUPS:
        raise ValueError(group)
    v = response["record"]
    valid = v["valid"] and v["stop"] in c.STOP and v["text"] is not None
    answer = v["text"].strip() if valid else ""
    result = dict(stop=v["stop"], hash=v["visible"], valid=bool(valid), working=False)
    if group == "science":
        result["hit"] = answer == ref
        result["loose"] = answer.startswith(ref) and (
            len(answer) == 1 or not answer[1].isalnum()
        )
    else:
        gold = decimal(str(ref))
        if gold is None:
            raise ValueError("Non-decimal reference")
        lines = answer.splitlines()
        result["hit"] = bool(lines and decimal(lines[-1]) == gold)
        spans = re.findall(
            r"[-+]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?",
            unicodedata.normalize("NFKC", answer).replace("−", "-"),
        )
        result["loose"] = bool(spans and decimal(spans[-1]) == gold)
        result["working"] = result["hit"] and any(t.strip() for t in lines[:-1])
    return result


def reference(split, roster, meta):
    if split not in s.NEW or frames.opening(split) != meta["stage"]:
        raise ValueError("Mismatched reference exposure")
    src = c.read(E / "selection.json", roster)
    assert (
        c.read(E / ("camera-" + meta["stage"] + ".json"), meta["camera"])["inputs"]
        == roster
    )
    keys = list(c.consume(W / (split + ".keys.jsonl.gz"), src["keys"][split]))
    panel = s.roster(roster, split)
    assert [x["id"] for x in panel] == [x["id"] for x in keys]
    outcomes = {x["id"]: x["answer"] for x in keys}
    assert len(outcomes) == len(panel)
    return outcomes


def matrix(meta):
    return {
        arm: {closure.key(r): r for r in closure.records(meta, arm)}
        for arm in meta["outputs"]
    }


def train(freeze):
    start = c.start()
    if any(p.exists() for p in [FIT, WEIGHTS, TRAIN]):
        raise FileExistsError(FIT)
    lock = closure.verified(s.FIT, freeze)
    observations, _ = frames.verified(s.FIT, lock["camera"])
    cam = E / "camera-fit.json"
    panel = c.read(cam, lock["camera"])["inputs"]
    bind = {
        **c.pins([C / "learn.py"]),
        str(closure.path(s.FIT)): freeze,
        str(cam): lock["camera"],
        str(E / "selection.json"): panel,
    }
    cases = reference(s.FIT, panel, lock)
    data = matrix(lock)
    series = []
    x = []
    y = []
    totals = defaultdict(Counter)
    for item in observations:
        group = item["group"]
        ix = closure.key(item)
        grades = {a: assess(group, data[a][ix], cases[item["id"]]) for a in q.VIEWS}
        X = item["eye"]["features"]
        hits = [int(grades[a]["hit"]) for a in q.VIEWS]
        series.append(dict(key=ix, image=item["frame"], features=X, scores=grades))
        totals[group].update({a: t for a, t in zip(q.VIEWS, hits, strict=True)})
        totals[group]["n"] += 1
        x.append(X)
        y.append(hits)
    assert len(x) == len(cases) * len(frames.VIEWS) == 1152
    assert len(set(closure.key(x) for x in observations)) == len(x)
    t = c.timeline()
    model = q.Selector.fit(x, y)
    elapsed = c.cost(t)
    model.save(WEIGHTS)
    loaded = q.Selector.load(WEIGHTS)
    assert all(model.predict(row) == loaded.predict(row) for row in x)
    design = q.design(np.array(x), model.mean, model.std)
    err = design @ model.weights + model.bias - np.array(y)
    gradient = max(
        abs(err.sum(axis=0)).max(), abs(design.T @ err + 32.0 * model.weights).max()
    )
    assert gradient < 1e-6
    count = sum(t.size for t in (model.mean, model.std, model.weights, model.bias))
    c.verify(bind)
    study = dict(
        panel=panel,
        freeze=freeze,
        bindings=bind,
        counts=totals,
        views=list(q.VIEWS),
        model=START,
        observations=c.rows(TRAIN, series),
        weights=c.sha(WEIGHTS),
        stored=count,
        weight_bytes=WEIGHTS.stat().st_size,
        fit_cost=elapsed,
        max_residual=float(gradient),
        elapsed=c.cost(start),
    )
    print("fit", c.save(FIT, study), count, float(gradient), totals)


def restore(pin):
    r = c.read(FIT, pin)
    c.verify(r["bindings"])
    assert r["model"] == START and r["views"] == list(q.VIEWS)
    return q.Selector.load(c.check(WEIGHTS, r["weights"]))


def issue(eye, fit):
    start = c.start()
    if CHOICES.exists() or ASSIGNMENT.exists():
        raise FileExistsError(ASSIGNMENT)
    model = restore(fit)
    rows, _ = frames.verified(HELD, eye)
    bindings = {
        str(FIT): fit,
        str(WEIGHTS): c.sha(WEIGHTS),
        str(E / "camera-held.json"): eye,
        **c.pins([C / "learn.py"]),
    }
    sel = c.read(FIT, fit)["panel"]
    assert sel == c.read(E / "camera-held.json", eye)["inputs"]
    records = []
    counts = defaultdict(Counter)
    for row in rows:
        method, est = model.predict(row["eye"]["features"])
        records.append(
            dict(
                id=row["id"],
                view=row["view"],
                frame=row["frame"],
                selected=method,
                values=est,
            )
        )
        counts[row["group"] + "/" + row["view"]][method] += 1
    assert len(set(closure.key(v) for v in records)) == len(rows)
    seal = dict(
        bindings=bindings,
        camera=eye,
        fit=fit,
        panel=sel,
        model=START,
        proposals=counts,
        choices=c.rows(CHOICES, records),
        n=len(rows),
        elapsed=c.cost(start),
    )
    print("issued", c.save(ASSIGNMENT, seal), len(rows))


if __name__ == "__main__":
    opts = {"train": train, "issue": issue}
    opts[sys.argv[1]](*sys.argv[2:])
