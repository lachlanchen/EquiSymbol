"""Measure a forced crop, calibrated crop confidence and the competing empty site."""

from collections import Counter, defaultdict
import sys
import numpy as np
from . import calibrate as cal, seal, study as n, write
from .study import c, s

SEED = 20270106
DRAWS = 10000
CONTRASTS = (
    ("empty", "confidence"),
    ("empty", "always"),
    ("empty", "original"),
    ("confidence", "original"),
    ("always", "original"),
    ("zero", "original"),
)


def references(stamp):
    # Require both models, both views, the complete archive and frozen thresholds.
    d = seal.trusted(stamp)
    source = write.book("dev", n.read("roster", d["roster"]))
    h = c.read(n.OLD, n.PIN)["private"]["dev.labels.gz"]
    labels = {r["id"]: r for r in c.consume(n.BANK / "dev.labels.gz", h)}
    records = [r | labels[r["id"]] for r in source]
    assert all(r["absent"] == (not r["sites"]) for r in records)
    return d, records


def merge(rows):
    matched = defaultdict(dict)
    for r in rows:
        key = (r["id"], r["print"])
        for k, action in r["actions"].items():
            assert k not in matched[key]
            assert (action in ("complete", "empty")) == r["valid"]
            matched[key][k] = dict(
                status=action,
                correct=bool(action == "complete" and r["match"]),
                feasible=r["possible"],
                abstained=action == "empty",
                issued=action == "complete",
            )
    original = [r for r in rows if r["model"] == "original" and not r["print"]]
    assert len(rows) == 4 * len(original) == 2 * len(matched)
    for r in original:
        pair = [matched[(r["id"], i)] for i in range(2)]
        assert all(set(p) == set(n.ARMS) for p in pair)
        yield {k: r[k] for k in ("id", "group", "absent", "training_overlap")} | dict(
            prints=pair
        )


def features(row, arm):
    p = not row["absent"]
    a, b = [v[arm] for v in row["prints"]]
    return np.array(
        [
            p,
            not p,
            p and a["correct"] and b["correct"],
            not p and a["abstained"] and b["abstained"],
            a["issued"] and b["issued"],
            int(a["issued"]) + int(b["issued"]),
            int(a["correct"]) + int(b["correct"]),
            int(a["status"] not in ("complete", "empty"))
            + int(b["status"] not in ("complete", "empty")),
            p and a["feasible"] and b["feasible"],
        ],
        dtype=np.int32,
    )


def describe(sums):
    p, n, a, b, cnt, issued, right, invalid, bound = map(int, sums)
    return dict(
        positive=p,
        negative=n,
        exact=a,
        refused=b,
        covered_both=cnt,
        issued=issued,
        right=right,
        invalid=invalid,
        feasible_positives=bound,
        positive_accuracy=a / p if p else None,
        negative_accuracy=b / n if n else None,
        balanced=(a / p + b / n) / 2 if p and n else None,
        print_coverage=issued / (2 * (p + n)),
        error_issued=1 - right / issued if issued else None,
    )


def paired(rows):
    groups = {k: i for i, k in enumerate(dict.fromkeys(x["group"] for x in rows))}
    cells = np.zeros((len(groups), len(n.ARMS), 9), np.int32)
    for r in rows:
        cells[groups[r["group"]]] += np.stack([features(r, k) for k in n.ARMS])
    observed = {k: describe(row) for k, row in zip(n.ARMS, cells.sum(0), strict=True)}
    rng = np.random.Generator(np.random.PCG64(SEED))
    # Accumulate multiplicities in bounded batches. A family shared across
    # the document bank contributes all of its members for each draw.
    vals = []
    for offset in range(0, DRAWS, 100):
        m = len(groups)
        draws = rng.integers(0, m, (min(100, DRAWS - offset), m))
        weights = np.asarray([np.bincount(row, minlength=m) for row in draws])
        z = (weights @ cells[:, :, :4].reshape(m, -1)).reshape(
            len(weights), len(n.ARMS), 4
        )
        assert (z[:, :, :2] > 0).all()
        vals.append(z[:, :, 2:] / z[:, :, :2])
    rates = np.concatenate(vals)
    assert rates.shape == (DRAWS, len(n.ARMS), 2)
    contrasts = {}
    for i, j in CONTRASTS:
        delta = rates[:, n.ARMS.index(i)] - rates[:, n.ARMS.index(j)]
        differences = {}
        for k, arr in zip(
            ("positive_accuracy", "negative_accuracy", "balanced"),
            (delta[:, 0], delta[:, 1], delta.mean(1)),
            strict=True,
        ):
            differences[k] = dict(
                change=observed[i][k] - observed[j][k],
                interval=np.quantile(arr, [0.025, 0.975]).tolist(),
            )
        contrasts[i + "_minus_" + j] = differences
    return dict(metrics=observed, contrasts=contrasts, families=len(groups))


def decision(primary):
    d = primary["metrics"]["empty"]
    diffs = primary["contrasts"]
    checks = {
        k: diffs["empty_minus_" + k]["balanced"]["interval"][0] > 0
        for k in ("always", "confidence")
    }
    checks.update(
        sufficient=min(d["positive"], d["negative"]) >= 200,
        answer=2 * d["exact"] >= d["positive"],
        withhold=2 * d["refused"] >= d["negative"],
        issued=d["issued"] > 0 and 3 * d["right"] >= 2 * d["issued"],
        retention=diffs["empty_minus_original"]["positive_accuracy"]["interval"][0]
        >= -0.05,
    )
    return checks


def detail(rows):
    results = {}
    for k in n.ARMS:
        key = {}
        for view in (0, 1):
            p = Counter()
            for r in rows:
                d = r["prints"][view][k]
                label = "negative" if r["absent"] else "positive"
                p[label + "_" + d["status"]] += 1
                p["exact"] += int(d["correct"])
            key[str(view)] = dict(p)
        results[k] = key
    return results


def main(stamp):
    t, b = n.begin(
        "result",
        n.path("closed"),
        n.R / "grade.py",
        n.R / "calibrate.py",
        *seal.paths(),
        s.R / "grade.py",
        n.path("thresholds"),
    )
    d, rows = references(stamp)
    stored = list(cal.score(d, rows))
    pairs = list(merge(stored))
    assert len(rows) == len(pairs) == d["requests"]
    primary = paired(pairs)
    history = cal.exposures(rows)
    splits = {}
    for v in (False, True):
        sub = [r for r in pairs if r["training_overlap"] == v]
        if sub:
            splits[str(v)] = {
                k: describe(sum(features(r, k) for r in sub)) for k in n.ARMS
            }
    checks = decision(primary)
    print("controls", checks, primary["metrics"], flush=True)
    n.emit(
        "result",
        t,
        b,
        closed=stamp,
        policy=d["policy"],
        primary=primary,
        fit=d["fit"],
        seed=SEED,
        draws=DRAWS,
        checks=checks,
        qualified=all(checks.values()),
        prior_history=history,
        by_overlap=splits,
        by_print=detail(pairs),
        emissions=c.rows(n.W / "marks.gz", stored),
        items=c.rows(n.W / "pairs.gz", pairs),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
