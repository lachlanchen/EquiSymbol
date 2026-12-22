"""Train the choice of a second view from the realised value of checking it."""

from collections import Counter
import sys

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from equisymbol.visual_dialogue import change_observations as obs
from . import study as s, source
from .study import c, policy


def credit(answer, refs):
    if len(refs) != 10:
        raise ValueError("Require ten readings")
    if not answer["valid"] or not c.normalize(answer["text"]):
        return 0.0
    n = sum(c.normalize(q) == c.normalize(answer["text"]) for q in refs)
    return (0.0, 0.3, 0.6, 0.9, 1.0)[min(n, 4)]


def learning(rows, examples):
    data = {r["question_id"]: r for r in source.photos.read_questions("train")}
    steps = []
    labels = []
    folds = []
    for r, q in zip(rows, examples, strict=True):
        x = data[q["id"]]
        if not (
            x["image_id"] == q["image_id"]
            and x["question"] == q["question"]
            and q["split"] == "train"
            and r["input"] == s.identity(q)
        ):
            raise ValueError("Unexpected training question")
        if r["error"] is not None:
            continue
        pts = {
            k: credit(r[k]["answer"], x["answers"]) for k in ("first", *policy.ACTIONS)
        }
        labels.append([pts[a] - pts["first"] for a in policy.ACTIONS])
        folds.append(int(c.digest(q["rgb"]), 16) % 5)
        steps.append(r)
    return steps, np.array(labels), np.array(folds)


def fit(x, y):
    reg = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.055,
        max_iter=96,
        max_leaf_nodes=7,
        min_samples_leaf=40,
        max_bins=64,
        l2_regularization=4.0,
        random_state=1200450,
        early_stopping=False,
    )
    return reg.fit(x, y)


def pack(model, x):
    if not (np.isfinite(x).all() and model.n_iter_ == 96):
        raise ValueError("Wrong fit or values")

    def vertex(n):
        key = -1 if n["is_leaf"] else int(n["feature_idx"])
        return [
            key,
            float(n["num_threshold"]),
            int(n["left"]),
            int(n["right"]),
            float(n["value"]),
        ]

    data = dict(
        base=float(model._baseline_prediction.item()),
        width=model.n_features_in_,
        layers=[[vertex(n) for n in root.nodes] for (root,) in model._predictors],
    )
    direct = model.predict(x)
    flat = policy.Forest(data)
    independent = np.fromiter(map(flat, x.tolist()), np.float64, count=len(x))
    if not np.array_equal(direct, independent):
        raise ArithmeticError("Tree export changed a training forecast")
    return data


def estimate(rows, targets, folds, variant):
    if set(folds.tolist()) != set(range(5)) or len(rows) != len(folds):
        raise ValueError("Invalid fold assignment")
    before = np.array([obs.early(r, variant) for r in rows], dtype=np.float64)
    n = len(rows)
    index = [
        (i, j)
        for i, row in enumerate(rows)
        for j, a in enumerate(policy.ACTIONS)
        if not obs.same(row, a)
    ]
    if not index:
        raise ValueError("No changes")
    i, j = map(np.asarray, zip(*index))
    x = np.array(
        [obs.late(rows[a], policy.ACTIONS[b], variant) for a, b in index], np.float64
    )
    y = targets[i, j]
    checked = np.zeros_like(targets)
    wait = np.zeros(len(y), dtype=np.int64)
    panels = []
    for k in range(5):
        here = folds[i] == k
        if not (here.any() and not here.all()):
            raise ValueError("Missing fold")
        check = fit(x[~here], y[~here])
        signed = check.predict(x[here])
        take = signed > 0
        wait[here] += 1
        checked[i[here], j[here]] = y[here] * take
        panels.append(
            dict(
                size=int(here.sum()),
                accepted=int(take.sum()),
                credit=float(y[here].sum()),
                accepted_credit=float((y[here] * take).sum()),
            )
        )
    if not np.all(wait == 1):
        raise AssertionError
    result = dict(check=pack(fit(x, y), x), variant=variant)
    forecast = []
    for a, k in enumerate(policy.ACTIONS):
        head = fit(before, checked[:, a])
        forecast.append(head.predict(before))
        result[k] = pack(head, before)
    maximum = np.maximum(*forecast)
    result["threshold"] = max(0.0, float(np.percentile(maximum, 70, method="linear")))
    tree_sizes = {
        k: sum(len(z) for z in result[k]["layers"]) for k in ("check", *policy.ACTIONS)
    }
    note = dict(
        questions=n,
        different=len(index),
        folds=panels,
        credit=targets.sum(0).tolist(),
        out_of_fold_credit=checked.sum(0).tolist(),
        threshold=result["threshold"],
        nodes=tree_sizes,
        opens=int(np.sum(maximum > result["threshold"])),
        post_width=x.shape[1],
        pre_width=before.shape[1],
        matched_training_forecasts=len(index) + 2 * n,
    )
    return result, note


def main(previous):
    t = s.start("fit")
    rec = s.read("learn", previous)
    pop = rec["population"]
    b = rec["bindings"] | c.pins([s.R / "train.py", s.path("learn")])
    inputs = source.load("train", source.evidence(pop))
    data = s.records("learn", "train", rec, inputs)
    rows, y, folds = learning(data, inputs)
    files = {}
    models = {}
    for name in ("full", "blind"):
        params, models[name] = estimate(rows, y, folds, name)
        output = policy.DIR / (name + ".json")
        if output.exists():
            h = c.sha(output)
            if c.read(output, h) != params:
                raise ValueError("A different fit exists")
        else:
            h = c.save(output, params)
            output.chmod(0o644)
        policy.Policy.load(name, h)
        files[name] = h
        print(name, models[name]["nodes"], models[name]["opens"], h, flush=True)
    s.save(
        t,
        "fit",
        b,
        population=pop,
        learn=previous,
        files=files,
        counts=dict(
            all=len(inputs), train=len(rows), folds=dict(Counter(folds.tolist()))
        ),
        models=models,
        sklearn=sklearn.__version__,
        numpy=np.__version__,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
