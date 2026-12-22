"""Recalculate thresholds with rational polygons and a separate string edit recurrence."""

from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from itertools import pairwise
from time import perf_counter
import sys

import numpy as np

from . import access, statistics as stats, result, metrics as official, study as s
from .study import c


def area(x):
    if len(x) < 3:
        return 0
    return abs(sum(u[0] * v[1] - u[1] * v[0] for u, v in pairwise(x + [x[0]])))


def turn(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])


def hull(xs):
    def half(seq):
        top = []
        for pt in seq:
            while len(top) >= 2 and turn(top[-2], top[-1], pt) <= 0:
                top.pop()
            top.append(pt)
        return top[:-1]

    a = sorted(set(xs))
    return half(a) + half(reversed(a)) if len(a) > 1 else a


def clip(poly, axis, edge, direction):
    if not poly:
        return []
    ans = []
    x = poly[-1]

    def outside(pt):
        return (pt[axis] - edge) * direction < 0

    for y in poly:
        if outside(y) != outside(x):
            t = Q(edge - x[axis], y[axis] - x[axis])
            ans.append(tuple(u + t * (v - u) for u, v in zip(x, y, strict=True)))
        if not outside(y):
            ans.append(y)
        x = y
    return ans


def physical(actual, rectangle):
    left, t, r, b = rectangle
    xy = list(map(int, actual))
    corners = list(zip(xy[::2], xy[1::2], strict=True))
    gt = hull(corners)
    outline = hull([*corners, (left, t), (r, t), (r, b), (left, b)])
    central = gt
    for axis, bound, sign in ((0, left, 1), (0, r, -1), (1, t, 1), (1, b, -1)):
        central = clip(central, axis, bound, sign)
    cut = area(central)
    union = area(gt) + 2 * (r - left) * (b - t) - cut
    if not union or not area(outline):
        raise ArithmeticError("Degenerate physical output")
    return Q(cut, area(outline)), Q(cut, union)


def edit(x, y):
    if x == y:
        return 0
    if len(x) < len(y):
        return edit(y, x)
    prev = list(range(len(y) + 1))
    for i, a in enumerate(x, 1):
        row = [i]
        for j, b in enumerate(y, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (a != b)))
        prev = row
    return prev[-1]


@lru_cache(maxsize=65536)
def fixed(text):
    import zhconv

    return zhconv.convert(text.lower(), locale="zh-cn")


def letters(answer, pred):
    x = fixed(answer)
    y = fixed(pred["text"])
    norm = max(len(x), len(y))
    score = Q(norm - edit(x, y), norm) if norm else 0
    if score <= Q(1, 2):
        score = 0
    exact = bool(x.strip()) and x == y
    ended = pred["stop"] in ("stop", "close", "end")
    if pred["stop"] == "end" and "�" in y:
        ended = False
    if y.strip():
        assert ended == pred["complete"]
    return dict(
        tc=float(score),
        equal=exact,
        strict=bool(exact and ended),
        empty=not bool(y.strip()),
        undefined=norm == 0,
        stop=pred["stop"],
        finished=pred["complete"],
    )


def original(item, case, report, totals):
    loc = {}
    transcription = {}
    for k, a in case["arms"].items():
        ids = (a["stop"], a["text"], a["complete"])
        if ids not in transcription:
            transcription[ids] = letters(item["answer"], a)
        current = transcription[ids]
        proof = report["grade"][k]
        for name, num in current.items():
            if name == "tc":
                totals["text_drift"] = max(totals["text_drift"], abs(proof[name] - num))
            else:
                assert proof[name] == num
        key = tuple(a["box"])
        if key not in loc:
            loc[key] = physical(item["evidence"], key)
        outer, inner = loc[key]
        for n, value, threshold in (("lc", outer, "hit"), ("iou", inner, "iou_hit")):
            totals["geometry_drift"] = max(
                totals["geometry_drift"], abs(float(value) - proof[n])
            )
            if value == Q(1, 2):
                totals[n + "_at_threshold"] += 1
            if (value >= Q(1, 2)) != proof[threshold]:
                if value != Q(1, 2):
                    raise ValueError("Changed threshold")
                totals[n + "_rounded_down"] += 1
        assert proof["joint"] == (proof["strict"] and proof["hit"])
        assert proof["hit"] == (proof["lc"] >= 0.5)
        assert proof["clc"] == (proof["tc"] if proof["hit"] else 0.0)
        totals["entries"] += 1
    totals["distinct_regions"] += len(loc)
    totals["transcriptions"] += len(transcription)


def effects(data, table, which, seed, *, reps=10000):
    # Alternative calculation first estimates means for every method, subtracts
    # them in each draw, then sorts columns explicitly before interpolation.
    assert len(data) == table["n"] and table["seed"] == seed and table["draws"] == reps
    names = list(table["totals"])
    metric = stats.METRICS
    n = len(names)
    m = len(metric)
    values = np.array(
        [[[x["grade"][name][k] for k in metric] for name in names] for x in data],
        dtype=float,
    )
    ids = {}
    groups = []
    for i, r in enumerate(data):
        group = ids.setdefault(r["rgb"], len(ids))
        groups.append(group)
    assert table["photos"] == len(ids)
    for k, a in enumerate(names):
        report = table["totals"][a]
        for name, mean in report["mean"].items():
            assert abs(mean - values[:, k, metric.index(name)].mean()) < 1e-11
        for measure, total in report["counts"].items():
            assert sum(int(x["grade"][a][measure]) for x in data) == total
        assert Counter(x["grade"][a]["stop"] for x in data) == report["stop"]
        assert (
            report["right_spelling_wrong_place"]
            == report["counts"]["strict"] - report["counts"]["joint"]
        )
        assert (
            report["right_place_wrong_spelling"]
            == report["counts"]["hit"] - report["counts"]["joint"]
        )
    clusters = len(ids)
    cluster = np.zeros((clusters, n * m + 1), dtype=float)
    for key, row in zip(groups, values, strict=True):
        cluster[key, :-1] += row.ravel()
        cluster[key, -1] += 1.0
    means = np.empty((reps, n, m))
    chosen = np.random.default_rng(seed)
    for a in range(0, reps, 152):
        b = min(reps, a + 152)
        photos = chosen.integers(clusters, size=(b - a, clusters))
        weights = np.stack([np.bincount(q, minlength=clusters) for q in photos])
        batch = weights.astype(float) @ cluster
        means[a:b] = (batch[:, :-1] / batch[:, [-1]]).reshape(-1, n, m)
    error = 0.0
    checks = 0

    def quant(x, p):
        r = p * (len(x) - 1)
        k = int(r)
        return x[k] + (x[k + 1] - x[k]) * (r - k)

    for target, reports in table["contrasts"].items():
        i, j = [names.index(k) for k in target.split("/")]
        diff = values[:, i] - values[:, j]
        null = means[:, i] - means[:, j]
        null.sort(axis=0)
        lower = quant(null, 0.025)
        upper = quant(null, 0.975)
        assert set(reports) == set(metric)
        for k, v in reports.items():
            h = metric.index(k)
            col = diff[:, h]
            assert int(sum(col > 0)) == v["wins"]
            assert int(sum(col < 0)) == v["losses"]
            assert int(sum(col == 0)) == v["unchanged"]
            assert len({groups[z] for z in np.nonzero(col)[0]}) == v["changed_photos"]
            error = max(
                error,
                abs(float(lower[h]) - v["low"]),
                abs(float(upper[h]) - v["high"]),
                abs(float(col.mean()) - v["delta"]),
            )
            checks += 1
    if error > 1e-10:
        raise ArithmeticError("Bootstrap disagreement")
    return dict(contrasts=checks, max_drift=error, queries=len(data), photos=clusters)


def main(which, pin):
    root, arms, base = access.config(which)
    t = root.begin("recount")
    doc, links = root.read("result", pin)
    assert doc["which"] == which
    s.private()
    official.converter()
    cases, gt, _, _, more = access.pin(doc["fixed"], doc["field"], which == "field")
    assert more.items() <= links.items()
    ledger = c.consume(result.destination(root, doc), doc["grades"])
    data = []
    totals = Counter({"text_drift": 0.0, "geometry_drift": 0.0})
    start = perf_counter()
    for i, (target, request, row) in enumerate(zip(gt, cases, ledger, strict=True)):
        assert (
            row.keys() == request.keys() | {"grade"}
            and row["grade"].keys() == request["arms"].keys()
        )
        assert all(row[k] == v for k, v in request.items())
        assert request["language"] == (
            "zh" if any("一" <= k <= "龥" for k in target["question"]) else "en"
        )
        original(target, request, row, totals)
        data.append(row)
        if (i + 1) % 1000 == 0:
            print("geometry", i + 1, round(perf_counter() - start, 1), flush=True)
    assert (
        totals["entries"] == len(arms) * s.N
        and totals["geometry_drift"] < 1e-10
        and totals["text_drift"] < 1e-13
    )
    checks = {}
    for j, k in enumerate(("all", "en", "zh")):
        entries = [d for d in data if k == "all" or d["language"] == k]
        checks[k] = effects(entries, doc["tables"][k], which, base + j)
        print("checks", k, checks[k], flush=True)
    assert stats.gates(doc["tables"], doc["parameters"], which) == doc["gates"]
    root.publish(
        "recount",
        t,
        links | c.pins([s.R / "recount.py"]),
        study=which,
        result=pin,
        grades=doc["grades"],
        counts=dict(totals),
        checks=checks,
        exact_geometry_agrees=not any(
            totals[k + "_rounded_down"] for k in ("lc", "iou")
        ),
        gate=doc["gates"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
