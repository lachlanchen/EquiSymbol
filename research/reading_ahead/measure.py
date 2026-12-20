"""Visual answer assessment. No generation or model selection here."""

from collections import Counter, defaultdict
import sys
import math
import numpy as np
from research.visual_dialogue import common as c, grade
from . import emit, fit, forecast as f

SEED = 1200380
DRAWS = 10000
READERS = (*c.ARMS, *f.ARMS)
PRIMARY = grade.PRIMARY


def interval(values):
    x = np.asarray(values, dtype=np.float64)
    if not x.size or x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Invalid units")
    rng = np.random.Generator(np.random.PCG64(SEED))
    if x.min() == x.max():
        low = high = float(x[0])
    else:
        resampled = x[rng.integers(len(x), size=(DRAWS, len(x)))].mean(axis=1)
        low, high = map(float, np.percentile(resampled, [2.5, 97.5]))
    return dict(
        mean=float(x.mean()),
        lower=low,
        upper=high,
        n=len(x),
        wins=int((x > 0).sum()),
        ties=int((x == 0).sum()),
        losses=int((x < 0).sum()),
    )


def join(new_pin, old_pin):
    release, extra = emit.releases(new_pin)
    prior = c.closed("result.json", old_pin)
    assert prior["freeze"] == release["original"]
    cases, raw, truth = grade.open_panel(prior["freeze"])
    assert all(x.keys() == raw["predict"].keys() for x in extra.values())
    original = list(grade.evaluate(cases, raw, truth))
    assert original == list(c.consume(grade.SCORES, prior["scores"]))
    for row, case, targets in zip(original, cases, truth, strict=True):
        for arm, out in extra.items():
            row["scores"][arm] = {
                view: grade.rate(out[(row["id"], view)], case, targets["answers"])
                for view in row["scores"]["predict"]
            }
    return release, prior, original


def split(rows):
    tasks = defaultdict(list)
    for row in rows:
        key = row["task"]
        tasks[key + "/" + row["subset"]].append(row)
        if key in grade.PAIRED:
            tasks[key].append(row)
        if key == "reading":
            tasks[key + "/" + row["language"]].append(row)
    return tasks


def unit(rows):
    task = rows[0]["task"]
    members = defaultdict(list)
    for j, r in enumerate(rows):
        if r["task"] != task:
            raise ValueError("Different tasks")
        members[r["family"]].append(j)
    pairs = task in grade.PAIRED
    if pairs and any(len(v) != 2 for v in members.values()):
        raise ValueError("Split pair")
    metrics = defaultdict(dict)
    scores = {}
    for arm in READERS:
        for view in rows[0]["scores"][arm]:
            items = [r["scores"][arm][view] for r in rows]
            if pairs:
                vals = [
                    float(all(items[j]["exact"] for j in ids))
                    for ids in members.values()
                ]
            else:
                vals = [
                    math.fsum(items[j]["score"] for j in ids) / len(ids)
                    for ids in members.values()
                ]
            scores[arm, view] = np.asarray(vals)
            metrics[arm][view] = dict(
                exact=sum(t["exact"] for t in items),
                score=math.fsum(t["score"] for t in items) / len(items),
                both=int(sum(vals)) if pairs else None,
                clean=sum(t["clean"] for t in items),
                stops=Counter(t["stop"] for t in items),
                family_mean=math.fsum(vals) / len(vals),
                decisions=sum(t["feedback"] for t in items),
                glyphs=sum(t["size"] for t in items),
            )
    contrasts = {}
    for arm in f.ARMS:
        for prev in READERS[: READERS.index(arm)]:
            for view in metrics[arm]:
                contrasts[f"{arm}-{prev}/{view}"] = interval(
                    scores[arm, view] - scores[prev, view]
                )
        for view in metrics[arm]:
            if view != PRIMARY:
                contrasts[f"{arm}/photograph-{view}"] = interval(
                    scores[arm, PRIMARY] - scores[arm, view]
                )
    return dict(n=len(rows), families=len(members), metrics=metrics, paired=contrasts)


def decide(metrics, left, right, reading):
    constraints = dict(reading=reading, book=-0.05)
    constraints.update({"wmt22/en-zh": -0.02, "wmt22/zh-en": -0.02})
    checks = {}
    for k, threshold in constraints.items():
        x = metrics[k]["paired"][f"{left}-{right}/{PRIMARY}"]["lower"]
        checks[k] = dict(observed=x, minimum_exclusive=threshold, passed=x > threshold)
    return dict(checks=checks, passed=all(r["passed"] for r in checks.values()))


def score(new_pin, old_pin):
    clock = c.start()
    output = fit.fresh("result")
    release, prior, rows = join(new_pin, old_pin)
    ratings = c.rows(fit.W / "scores.jsonl.gz", rows)
    assert list(c.consume(fit.W / "scores.jsonl.gz", ratings)) == rows
    metrics = {k: unit(seq) for k, seq in split(rows).items()}
    for k, item in metrics.items():
        old = prior["metrics"][k]
        assert item["n"] == old["n"] and item["families"] == old["families"]
        for arm in c.ARMS:
            for view, stats in item["metrics"][arm].items():
                for key in ("exact", "score", "both", "clean", "stops", "family_mean"):
                    assert stats[key] == old["metrics"][arm][view].get(key)
    decision = dict(
        auxiliary=decide(metrics, "forecast", "small", 0.0),
        forecast_retention=decide(metrics, "forecast", "predict", -0.05),
        small_retention=decide(metrics, "small", "predict", -0.05),
        deployed=False,
    )
    print(decision, flush=True)
    bindings = {
        **release["bindings"],
        str(fit.E / "freeze.json"): new_pin,
        str(c.E / "result.json"): old_pin,
        **c.pins([grade.CODE, fit.R / "measure.py"]),
    }
    c.verify(bindings)
    print(
        "scores",
        c.save(
            output,
            dict(
                bindings=bindings,
                metrics=metrics,
                decision=decision,
                ledger=ratings,
                freeze=new_pin,
                previous=old_pin,
                seed=SEED,
                draws=DRAWS,
                cost=c.cost(clock),
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    score(*sys.argv[1:])
