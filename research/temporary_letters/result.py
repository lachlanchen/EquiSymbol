"""Measure exact physical binding on all presentations. The language model never sees targets."""

from collections import Counter
import sys
import numpy as np

from research.ink_in_context import grade as previous
from .study import (
    R,
    K,
    N,
    c,
    W,
    SEED,
    FILES,
    ARMS,
    TYPES,
    PAST,
    EDIT,
    closure,
    locked,
    publish,
    start,
    receipt,
)


def question(cases, channel, i, method):
    q = cases["queries"][channel + str(i)]
    if q is None:
        return None
    return q["return_by_arm"][method]


def outcomes(record, old, channel, kind):
    swapped = kind == "opposite"
    results = []
    places = []
    marks = []
    for mode in EDIT:
        block = record["images"][mode]
        for j in (0, 1):
            x = question(
                block, channel, 1 - j if swapped else j, "cycle" if swapped else kind
            )
            k = x["winner"] if x else None
            r = None if k is None else old["hits"][mode][k]
            results.append(r)
            places.append(k)
            marks.append(x)
    correct = [x == j % 2 for j, x in enumerate(results)]
    if any(ok and marks[i]["stop"] != "complete" for i, ok in enumerate(correct)):
        raise ArithmeticError("Incomplete stop")
    if all(correct) and not old["available"]:
        raise ValueError("Impossible success")
    assert len(correct) == 4
    return dict(
        whole=all(correct),
        indices=places,
        roles=results,
        cells=sum(correct),
        swapped=sum(v == 1 - j % 2 for j, v in enumerate(results)),
        other=sum(v == -1 for v in results),
        distractor=sum(v is not None and v >= 2 for v in results),
        ties=sum(bool(v and len(v["ties"]) > 1) for v in marks),
        same=sum(places[k] is not None and places[k] == places[k + 1] for k in (0, 2)),
        opaque=sum(bool(v and v["opaque"]) for v in marks),
        missing=results.count(None),
    )


def diagnose(block, channel):
    tally = Counter()
    residuals = []
    for i in (0, 1):
        item = block["queries"][channel + str(i)]
        if not item:
            continue
        n = len(block["boxes"])
        if n == 0:
            continue
        z = [view["letters"] for view in item["observations"]]
        if n > 1:
            first = max(range(n), key=z[0].__getitem__)
            second = (max(range(n), key=z[1].__getitem__) - 1) % n
            tally["double"] += 1
            tally["same_site"] += int(first == second)
            tally["changed_vs_all"] += int(
                item["return_by_arm"]["cycle"]["winner"]
                != item["return_by_arm"]["all"]["winner"]
            )
        if item["residual"] is not None:
            residuals.append(item["residual"])
    return dict(tally), residuals


def classify(row, given, old, ref):
    historical = previous.grade(given, old, ref)
    assert row["i"] == historical["i"] and row["inputs"] == given["images"]
    for mode in ("plain", *EDIT):
        source = row["images"][mode]
        assert source["boxes"] == old["methods"][mode]["boxes"]
    prior = {k: historical["arms"][k]["all"] for k in PAST}
    hits = {}
    a, b = [row["images"][k] for k in EDIT]
    for channel in TYPES:
        arms = {
            name: outcomes(row, historical, channel, name)
            for name in (*ARMS, "opposite")
        }
        common = all(
            x is not None
            and y is not None
            and [w["rgb"] for w in x["observations"]]
            == [w["rgb"] for w in y["observations"]]
            for i in (0, 1)
            for x, y in [
                (a["queries"][channel + str(i)], b["queries"][channel + str(i)])
            ]
        )
        totals = Counter()
        errors = []
        for view in [a, b]:
            part, r = diagnose(view, channel)
            totals.update(part)
            errors.extend(r)
        repeated = {k: x["indices"][:2] == x["indices"][2:] for k, x in arms.items()}
        if common and not all(repeated.values()):
            raise ArithmeticError("Changed addresses on unchanged input")
        hits[channel] = dict(
            results=arms, stable=common, stats=dict(totals), residuals=errors
        )
    return dict(
        i=row["i"],
        lang=given["lang"],
        source=given["source"],
        group=given["article"] if given["source"] == "four" else given["key"],
        ceiling=historical["available"],
        full=historical["full"],
        plain=historical["plain_count"],
        prior=prior,
        **hits,
    )


def stats(subset, channel):
    groups = {}
    ids = np.array([groups.setdefault(r["group"], len(groups)) for r in subset])
    sizes = np.bincount(ids)
    picks = np.random.Generator(np.random.PCG64(SEED)).integers(
        len(groups), size=(10000, len(groups))
    )
    denominators = sizes[picks].sum(1)

    def change(v):
        local = np.bincount(ids, weights=v.astype(np.int64)).astype(np.int64)
        sample = local[picks].sum(1) / denominators
        ci = np.quantile(sample, [0.025, 0.975])
        return dict(
            mean=float(v.mean()),
            low=float(ci[0]),
            high=float(ci[1]),
            gain=int((v > 0).sum()),
            loss=int((v < 0).sum()),
        )

    y = [v[channel] for v in subset]
    scores = {
        k: np.array([int(v["results"][k]["whole"]) for v in y])
        for k in (*ARMS, "opposite")
    }
    scores.update({k: np.array([int(v["prior"][k]) for v in subset]) for k in PAST})
    comp = {k: change(scores["cycle"] - v) for k, v in scores.items() if k != "cycle"}
    totals = {k: Counter() for k in (*ARMS, "opposite")}
    summary = Counter()
    residuals = []
    for v in y:
        for arm, res in v["results"].items():
            totals[arm].update(
                {k: x for k, x in res.items() if k not in ("indices", "roles")}
            )
        summary.update(v["stats"])
        residuals.extend(v["residuals"])
    for z in totals.values():
        assert sum(
            z[k] for k in ("cells", "missing", "other", "swapped", "distractor")
        ) == 4 * len(subset)
    return dict(
        prints=len(y),
        clusters=len(groups),
        complete={k: int(arr.sum()) for k, arr in scores.items()},
        same_page=sum(v["stable"] for v in y),
        ceiling=sum(v["ceiling"] for v in subset),
        exact_cuts=sum(v["full"] for v in subset),
        plain_detected=sum(v["plain"] > 0 for v in subset),
        observed=dict(summary),
        residual=dict(
            n=len(residuals), rms_mean=float(np.mean(residuals)) if residuals else None
        ),
        arms={k: dict(v) for k, v in totals.items()},
        cycle_minus=comp,
    )


def report(rows):
    groups = {}
    for source in ["two", "four"]:
        subset = [r for r in rows if r["source"] == source]
        for lang in ["all", *sorted({r["lang"] for r in subset})]:
            cohort = [r for r in subset if lang == "all" or r["lang"] == lang]
            groups[source + "_" + lang] = {
                channel: stats(cohort, channel) for channel in TYPES
            }
    primary = groups["four_all"]
    choices = {}
    for channel, v in primary.items():
        interval = v["cycle_minus"]
        choices[channel] = dict(
            quote=v["complete"]["cycle"] * 10 >= 7 * v["prints"]
            and all(
                interval[k]["low"] > 0 for k in ("predict", "transfer", "opposite")
            ),
            second_read=interval["single"]["low"] > 0,
            comparable=interval["all"]["low"] > -0.05,
        )
    joint = {key: all(v[key] for v in choices.values()) for key in choices[TYPES[0]]}
    return dict(groups=groups, decisions=choices, joint=joint)


def main(pin):
    t, b = start("result", K / "grade.py", K / "replicate.py", R / "seal.py")
    release = closure(pin)
    old = locked()
    src, public, stored, refs = previous.closed(old["freeze"], old["replicas"])
    if (
        src["n"] != N
        or not receipt("emit", release["emit"])["source"] == old["sources"]
    ):
        raise ValueError("Wrong inputs")
    rows = [
        classify(*entry)
        for entry in zip(
            c.consume(W / FILES[0], release["files"][FILES[0]]),
            public,
            stored,
            refs,
            strict=True,
        )
    ]
    assert len(rows) == N
    digest = c.rows(W / "grades.jsonl.gz", rows)
    results = report(rows)
    publish("result", t, b, seal=pin, grades=digest, **results)
    print(results["joint"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
