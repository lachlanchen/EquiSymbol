"""Score frozen image decisions, with groups retained across both arms."""

from collections import defaultdict
import sys
import numpy as np

from equisymbol.visual_dialogue import choice as a
from research.visual_dialogue import common as c
from . import choose as d, features, fit


def table(records, name, weighted=False):
    matrix = np.zeros((3, 4), dtype=np.int64)
    for r in records:
        matrix[r["y"], r["pred"][name]] += r["uses"] if weighted else 1
    count = matrix.sum(1)
    right = matrix.diagonal()
    ok = count > 0
    recalls = [float(t / n) if n else None for t, n in zip(right, count, strict=True)]
    return dict(
        n=int(matrix.sum()),
        correct=int(right.sum()),
        matrix=matrix.tolist(),
        recall=recalls,
        macro=float((right[ok] / count[ok]).mean()) if ok.any() else None,
    )


def interval(records, other):
    # Sample source families, retaining numerators and denominators by class.
    groups = defaultdict(lambda: np.zeros((2, 3), dtype=np.int64))
    for r in records:
        y = r["y"]
        arr = groups[r["family"]]
        arr[0, y] += 1
        arr[1, y] += int(r["pred"]["choice"] == y) - int(r["pred"][other] == y)
    x = np.stack([groups[g] for g in sorted(groups)])
    rng = np.random.default_rng(20261220)
    samples = []
    for _ in range(100):
        sample = x[rng.integers(len(x), size=(100, len(x)))].sum(1)
        den = sample[:, 0]
        assert np.all(den > 0)
        samples.append((sample[:, 1] / den).mean(1))
    total = x.sum(0)
    return dict(
        delta=float((total[1] / total[0]).mean()),
        ci95=np.quantile(np.concatenate(samples), [0.025, 0.975]).tolist(),
        groups=len(x),
    )


def all_three(records, name):
    groups = defaultdict(dict)
    for r in records:
        groups[r["family"]][r["y"]] = r["pred"][name] == r["y"]
    assert all(len(v) == 3 for v in groups.values())
    return sum(all(v.values()) for v in groups.values())


def report(records):
    result = {}
    passed = True
    for view in ("clean", "shift", "upload"):
        case = [x for x in records if x["view"] == view]
        new = [x for x in case if x["source"] == "transfer"]
        assert len(new) == 72
        outcome = dict(
            transfer={
                a: {**table(new, a), "all_three": all_three(new, a)} for a in fit.ARMS
            }
        )
        passed &= outcome["transfer"]["choice"]["all_three"] >= 16
        if view != "upload":
            keep = [x for x in case if x["source"] not in ("transfer", "scan")]
            outcome["main"] = {a: table(keep, a) for a in fit.ARMS}
            outcome["difference"] = {b: interval(keep, b) for b in fit.ARMS[1:]}
            for subset in ("scan", "library", "inline", "dialogue"):
                where = [x for x in case if x["source"] == subset]
                outcome[subset] = {a: table(where, a) for a in fit.ARMS}
                outcome[subset + "_usage"] = {
                    a: table(where, a, True) for a in fit.ARMS
                }
            m = outcome["main"]["choice"]
            passed &= (
                m["macro"] >= 0.75
                and min(m["recall"]) >= 0.6
                and outcome["difference"]["geometry"]["ci95"][0] > 0
            )
        result[view] = outcome
    return result, passed


def main(plan, source, trained, held):
    start = c.start()
    trained_rec = fit.release(trained, plan, source)
    info, meta, h, g = features.restore("review", held, plan, source)
    assert info["trained"] == trained and trained_rec["model"] == info["model"]
    rows = d.inputs(source, "review")
    assert [
        (r["key"], j, v)
        for j, r in enumerate(rows)
        for v in features.variants("review", r)
    ] == [(r["key"], r["i"], r["view"]) for r in meta]
    valid = np.array([bool(r["rgb"]) for r in meta])
    heads = fit.tensors(trained_rec["controls"])
    heads["choice"] = a.Choice.load(trained_rec["weights"]).head
    checks = {}
    pred = {}
    for name in fit.ARMS:
        x = (g if name == "geometry" else h)[valid]
        checks[name] = fit.parity(x, heads[name], heads[name + "-dense"])
        pred[name] = np.full(len(meta), 3)
        pred[name][valid] = a.contrasts(x, heads[name]).argmax(1)
    records = []
    for j, item in enumerate(meta):
        r = rows[item["i"]]
        if item["view"] != "upload":
            assert item["rgb"] == r["pictures"][item["view"]]
        records.append(
            {
                **item,
                "source": r["source"],
                "family": r["family"],
                "uses": r["uses"],
                "y": a.ACTIONS.index(r["action"]),
                "pred": {k: int(v[j]) for k, v in pred.items()},
            }
        )
    scores, accept = report(records)
    receipt = dict(
        bindings=info["bindings"],
        trained=trained,
        review=held,
        classes=[*a.ACTIONS, "unreadable"],
        checks=checks,
        scores=scores,
        eligible=accept,
        rows=c.rows(d.E / "decisions.jsonl.gz", records),
        cost=c.cost(start),
    )
    print(accept, c.save(d.E / "result.json", receipt))


if __name__ == "__main__":
    main(*sys.argv[1:])
