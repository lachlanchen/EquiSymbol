"""Fit one affine estimate of the measured difference between complete replies."""

from collections import defaultdict
import sys
import numpy as np
from research.visual_dialogue import common as c, grade
from equisymbol.visual_dialogue import benefit
from . import roster as q, inputs as b, collect, regress


def score(history, source, target):
    task = source["task"]
    if task in ("translate", "dialogue", "wmt23"):
        task = "wmt22"
    return grade.rate(history, dict(task=task), [target])["score"]


def ordered(cases, raw):
    assert len(cases) == len(raw)
    out = [None] * len(raw)
    for item in raw:
        i = item["row"]
        if out[i] is not None or item["id"] != cases[i]["id"]:
            raise ValueError("Incorrect join")
        out[i] = item
    return out


def rows(proof, cases, targets):
    features = None
    arms = {}
    for a in b.CAL:
        raw, x = collect.records("cal", a, proof["arms"][a])
        if features is not None:
            assert np.array_equal(x, features)
        features = x
        arms[a] = raw
    assert len(features) == len(cases)
    paired = []
    for i, (u, p) in enumerate(zip(*(arms[a] for a in b.CAL), strict=True)):
        assert all(u[k] == p[k] for k in ("row", "id", "group", "input", "limit"))
        j = u["row"]
        x = cases[j]
        ref = targets[j]
        assert x["id"] == ref["id"] == u["id"] and x["index"] == j
        values = [score(t["record"], x, ref["answer"]) for t in (u, p)]
        paired.append(
            dict(
                index=j,
                id=x["id"],
                task=x["task"],
                a=values[0],
                b=values[1],
                gain=values[1] - values[0],
            )
        )
    assert sorted(x["index"] for x in paired) == list(range(len(cases)))
    return features, paired


def report(seq):
    return dict(
        n=len(seq),
        untouched=sum(x["a"] for x in seq) / len(seq),
        predict=sum(x["b"] for x in seq) / len(seq),
        switched=sum(x["b"] if x["active"] else x["a"] for x in seq) / len(seq),
        applied=sum(x["active"] for x in seq),
        gains=sum(x["gain"] > 0 for x in seq),
        losses=sum(x["gain"] < 0 for x in seq),
    )


def fit(pin):
    start = c.start()
    dest = q.E / "fit.json"
    if dest.exists() or b.WEIGHT.exists():
        raise FileExistsError(dest)
    proof, cases, targets = collect.targets("cal", pin)
    files = {
        **proof["bindings"],
        str(q.E / "cal-freeze.json"): pin,
        **c.pins([q.R / "fit.py"]),
    }
    x, paired = rows(proof, cases, targets)
    clock = c.timeline()
    beta, stats = regress.estimate(x, [p["gain"] for p in paired])
    elapsed = c.timeline()[0] - clock[0]
    method = c.install(b.WEIGHT, lambda f: f.write(beta.tobytes()))
    test = benefit.restore(b.WEIGHT, method, "cpu")
    values = benefit.value(benefit.torch.from_numpy(x), test).numpy()
    np.testing.assert_allclose(values, collect.plan_flags(x, beta), atol=1e-12, rtol=0)
    subsets = defaultdict(list)
    for entry, v in zip(paired, values, strict=True):
        entry.update(score=float(v), active=bool(v > benefit.COST))
        subsets[entry["task"]].append(entry)
    groups = {k: report(seq) for k, seq in subsets.items()}
    scores = c.rows(q.W / "training.jsonl.gz", paired)
    c.verify(files)
    record = dict(
        bindings=files,
        planes=proof["planes"],
        cal=pin,
        weights=method,
        training=scores,
        width=benefit.WIDTH,
        threshold=benefit.COST,
        values=len(beta),
        bytes=b.WEIGHT.stat().st_size,
        update_receipt=b.PREDICT,
        penalty=1.0,
        solve_s=elapsed,
        stats=stats,
        aggregate=report(paired),
        fit_only=groups,
        cost=c.cost(start),
    )
    print(
        "fit",
        c.save(dest, record),
        method,
        record["aggregate"],
        record["cost"],
        flush=True,
    )


if __name__ == "__main__":
    fit(*sys.argv[1:])
