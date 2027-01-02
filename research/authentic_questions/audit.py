"""Recount from physical decisions. Expand each sampled group onto individual questions."""

from collections import Counter, defaultdict
import sys
import numpy as np
from research.answer_runs import audit as original
from . import grade, study as s
from .study import c


def marker(row):
    if row is None:
        return None
    return row["packet"], row["interval"], row["quote"], row["stop"]


def verify_rows(checked, score):
    rows = defaultdict(list)
    for t, saved in zip(grade.targets(checked), s.rows(score, grade.BY), strict=True):
        item, name, group, lang, yes, gold, prior = t
        right = item["arms"].get("candidate")
        assert item["index"] == saved["index"] and item["extended"] == saved["extended"]
        assert (
            saved["positive"] == yes
            and name == saved["panel"]
            and group == saved["group"]
        )
        same = marker(prior) == marker(right)
        assert same == saved["same"]
        label = "en" if lang == "en" else "zh"
        pair = []
        for method, answer in (("parent", prior), ("candidate", right)):
            push, refused, f, ok = original.reconsider("page", answer, yes, gold, label)
            actual = saved["stats"][method]
            assert (push, refused, ok) == (
                actual["show"],
                actual["decline"],
                actual["ok"],
            )
            assert (
                abs(f - actual["f1"]) < 1e-12
                and int(not (push or refused)) == actual["unavailable"]
            )
            assert (ok if yes else 0) == actual["exact"]
            pair.append((push, refused, f, ok))
        rows[name].append((group, yes, pair, same, item["extended"]))
    return rows


def confirm(pool, reported):
    group = list(dict.fromkeys(x[0] for x in pool))
    n = len(group)
    position = np.array([group.index(x[0]) for x in pool])
    y = np.array([x[1] for x in pool], bool)
    scores = np.array([[v[3] for v in x[2]] for x in pool], dtype=np.int64)
    assert n == reported["groups"] and len(y) == reported["inputs"]
    assert (
        sum(x[3] for x in pool) == reported["same"]
        and sum(x[4] for x in pool) == reported["extended"]
    )
    assert (
        int(y.sum()) == reported["positive"] and int((~y).sum()) == reported["negative"]
    )
    for j, tag in enumerate(("parent", "candidate")):
        obs = reported["totals"][tag]
        answers = [v[2][j] for v in pool]
        assert (
            scores[y, j].sum() == obs["exact"] and scores[~y, j].sum() == obs["refused"]
        )
        assert sum(v[0] for v in answers) == obs["shown"]
        assert sum(1 - v[0] - v[1] for v in answers) == obs["missed"]
        assert (
            sum(v[1] for v, b in zip(answers, y, strict=True) if b)
            == obs["positive_refused"]
        )
        assert abs(sum(v[2] for v in answers) / sum(y) - obs["f1"]) < 1e-12
    change = Counter()
    for sign, (u, v) in zip(y, scores, strict=True):
        change[
            ("positive_" if sign else "negative_") + ["same", "gain", "loss"][v - u]
        ] += 1
    assert dict(change) == reported["changes"]
    weights = np.random.default_rng(30270430).multinomial(n, [1 / n] * n, size=10000)
    points, intervals = {}, {}
    for v, selector in [("negative", ~y), ("positive", y)]:
        if selector.any():
            sampled = weights[:, position[selector]]
            cost = scores[selector]
            points[v] = cost.mean(0)
            intervals[v] = (sampled @ (cost[:, 1] - cost[:, 0])) / sampled.sum(1)
    if len(points) == 2:
        points["balanced"] = (points["positive"] + points["negative"]) / 2
        intervals["balanced"] = (intervals["positive"] + intervals["negative"]) / 2
    assert set(reported["comparisons"]) == set(intervals)
    err = 0.0
    for group, dist in intervals.items():
        a, b = points[group]
        x = reported["comparisons"][group]
        lower, upper = np.percentile(dist, [2.5, 97.5])
        measured = [a, b, b - a, lower, upper]
        err = max(
            err,
            max(
                abs(x[tag] - num)
                for tag, num in zip(
                    ("parent", "candidate", "difference", "low", "high"),
                    measured,
                    strict=True,
                )
            ),
        )
    assert err < 1e-12
    return dict(
        cases=len(pool),
        decisions=int(scores.size),
        groups=n,
        intervals=len(intervals),
        error=float(err),
    )


def verify_decision(metrics, saved):
    def delta(name, field):
        row = metrics[name]
        stat = "exact" if field == "positive" else "refused"
        return (row["totals"]["candidate"][stat] - row["totals"]["parent"][stat]) / row[
            field
        ]

    new = metrics["second"]
    candidate = new["totals"]["candidate"]
    passed = (
        min(new["positive"], new["negative"]) >= 80
        and new["comparisons"]["positive"]["low"] > 0
        and 2 * candidate["exact"] >= new["positive"]
        and 2 * candidate["refused"] >= new["negative"]
        and new["comparisons"]["balanced"]["low"] > 0
        and delta("support_external", "positive") > 0
    )
    failures = []
    for key in metrics:
        if key == "second":
            continue
        for field in ("positive", "negative"):
            if key == "support_external" and field == "positive":
                continue
            if metrics[key][field] and delta(key, field) < -0.03:
                failures.append(key + "_" + field)
    wrong = metrics["museum_wrong"]["totals"]
    if wrong["candidate"]["shown"] > wrong["parent"]["shown"]:
        failures.append("museum_wrong_no_extra")
    assert set(failures) == {k for k, v in saved["retention"].items() if not v}
    assert saved["passed"] == passed and saved["eligible"] == (passed and not failures)
    return failures


def main(pin):
    t, b = s.begin(
        "audit", *grade.CODE, s.R / "audit.py", c.check(s.path("score"), pin)
    )
    score = s.read("score", pin)
    assert score["draws"] == 10000 and score["seed"] == 30270430
    checked = s.read("verification", score["verification"])
    assert score["outputs"] == checked["outputs"]
    groups = verify_rows(checked, score)
    metrics = score["metrics"]
    assert set(groups) == set(metrics)
    replay = {key: confirm(rows, metrics[key]) for key, rows in groups.items()}
    count = sum(k["cases"] for k in replay.values())
    assert count == sum(checked["panels"].values()) == 1910 + len(groups["second"])
    failures = verify_decision(metrics, score["decision"])
    totals = dict(
        cases=count,
        intervals=sum(k["intervals"] for k in replay.values()),
        error=max(k["error"] for k in replay.values()),
    )
    print(totals, failures, flush=True)
    s.finish(
        "audit",
        t,
        b,
        score=pin,
        verification=score["verification"],
        checks=replay,
        totals=totals,
        retention_misses=failures,
        eligible=score["decision"]["eligible"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
