"""Recount the primary contrasts from package decisions and grade addresses."""

from collections import defaultdict
from time import perf_counter
import sys
import numpy as np
from research.stream_legend import sha, write
from research.stream_exam_kit import load_rows
from . import source as c, emit, grade, seal, train


def independent_draws(records, by, key, seed, n):
    # One row of counts per family in each stratum, sampled independently.
    buckets = defaultdict(set)
    for r in records:
        buckets[r[by] if by else ""].add(r[key])
    groups = {}
    rng = np.random.default_rng(seed)
    matrices = []
    for _, items in sorted(buckets.items()):
        width = len(items)
        for x in sorted(items):
            assert x not in groups
            groups[x] = len(groups)
        choices = rng.integers(width, size=(n, width))
        counts = np.ones((n + 1, width))
        for i, row in enumerate(choices, 1):
            counts[i] = np.bincount(row, minlength=width)
        matrices.append(counts)
    return groups, np.hstack(matrices)


def ratio(n, d):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(d > 0, n / d, np.nan)


def matches(x, r):
    raw = x[1:][np.isfinite(x[1:])]
    assert r["dropped"] == len(x) - 1 - len(raw)
    y = r["value"]
    assert (not np.isfinite(x[0]) and y is None) or abs(float(x[0]) - y) < 1e-10
    if not len(raw):
        assert r["ci"] is None
        return 0.0
    error = float(np.abs(np.percentile(raw, [2.5, 97.5]) - np.asarray(r["ci"])).max())
    assert error < 1e-10
    return error


def calibration(check):
    with np.load(train.CAL, allow_pickle=False) as d:
        for score, rules in check["rules"].items():
            limits = []
            for i, language in enumerate(("en", "zh")):
                values = sorted(
                    d[score][(d["languages"] == i) & (d["truth"] == 0)].tolist()
                )
                n = len(values)
                index = 2 * (n + 1) // 25
                t = values[index - 1] if index else None
                assert rules["groups"][language] == dict(
                    n=n,
                    rank=index,
                    cut=t,
                    below=sum(v < t for v in values) if index else 0,
                )
                limits.append(t)
            assert rules["threshold"] == (min(limits) if None not in limits else None)
    return len(check["rules"])


def verify_records(meta, answers, settings):
    index = {(r["id"], v): row for r in answers for v, row in r["answers"].items()}
    checked = 0
    for x in seal.rows("compact", meta["packages"]):
        record = index.pop((x["id"], x["view"]))
        for k in emit.POLICIES:
            if x["failure"]:
                expected = False
            elif k == "always":
                expected = True
            elif k == "odds":
                expected = x["scores"]["separated"] >= 0
            else:
                threshold = settings["rules"][k]["threshold"]
                expected = threshold is None or x["scores"][k] >= threshold
            assert (
                record[k]["accepted"] == expected
                and record[k]["failure"] == x["failure"]
            )
            checked += 1
    assert not index
    return checked


def answers_for(records, domain, report, reps):
    if domain == "transfer":
        rows = [r for r in records if r["kind"] == "transfer"]
    else:
        rows = [r for r in records if r["kind"] == "dev" and r["language"] == domain]
    groups, w = independent_draws(
        rows,
        "domain" if domain == "transfer" else None,
        "group",
        grade.SEEDS[domain],
        reps,
    )
    pages = defaultdict(lambda: [[], []])
    for r in rows:
        pages[r["passage"]][r["absent"]].append(r)
    errors = []
    for v, books in report["intervals"].items():
        policies = {}
        for k, ref in books["methods"].items():

            def inspect(r):
                h = r["answers"][v][k]
                issued = h["accepted"]
                if r["absent"]:
                    return not issued and h["failure"] is None
                return issued and h["exact"]

            raw = np.zeros((len(groups), 8))
            for r in rows:
                g = groups[r["group"]]
                h = r["answers"][v][k]
                if r["absent"]:
                    raw[g, 0] += 1
                    raw[g, 1] += inspect(r)
                else:
                    raw[g, 2] += 1
                    raw[g, 3] += inspect(r)
                    raw[g, 4] += h["spelled"] and h["accepted"]
                    raw[g, 5] += r["answers"][v]["always"]["exact"]
            for yes, no in pages.values():
                for y, n in zip(yes, no):
                    g = groups[y["group"]]
                    raw[g, 6] += 1
                    raw[g, 7] += inspect(y) and inspect(n)
            absent, declined, present, correct, spelled, base, attempts, pairs = (
                w @ raw
            ).T
            assert correct[0] == ref["locations"] and spelled[0] == ref["spellings"]
            assert (
                declined[0] == ref["refusals"]
                and pairs[0] == ref["pairs"]
                and attempts[0] == books["pairs"]
            )
            a = ratio(declined, absent)
            b = ratio(correct, present)
            f = ratio(spelled, present)
            metrics = dict(
                location=b,
                spelling=f,
                refused=a,
                utility=(a + b) / 2,
                balanced_spelling=(a + f) / 2,
                retention=ratio(correct, base),
                both=ratio(pairs, attempts),
            )
            for t, x in metrics.items():
                errors.append(matches(x, ref[t]))
            policies[k] = metrics
        for other, table in books["minus"].items():
            for m, r in table.items():
                errors.append(matches(policies["separated"][m] - policies[other][m], r))
        if domain != "transfer":
            independent = [
                r
                for r in records
                if r["kind"] == "retention" and r["language"] == domain
            ]
            for k in emit.POLICIES:
                kept = sum(
                    r["answers"][v][k]["accepted"] and r["answers"][v][k]["exact"]
                    for r in independent
                )
                assert kept == report["retention"]["views"][v][k]["positive"]["exact"]
    return errors


def speed(records, lang, report, reps):
    rows = [r for r in records if r["language"] == lang]
    groups, w = independent_draws(
        rows,
        "domain" if lang == "zh" else None,
        "page",
        grade.SEEDS["speed_" + lang],
        reps,
    )
    errors = []
    for panel in ("full", "uncapped"):
        rows2 = [r for r in rows if panel == "full" or not r["capped"]]
        tables = {}
        for model in ("reader", "general"):
            sums = np.zeros((len(groups), 5))
            for r in rows2:
                v = sums[groups[r["page"]]]
                v[0] += r[model]
                v[1 + int(r["absent"])] += 1
                v[3 + int(r["absent"])] += r[model + ("_no" if r["absent"] else "_hit")]
            elapsed, p, n, h, d = (w @ sums).T
            ref = report[panel][model]
            assert (
                h[0] == ref["hits"]
                and d[0] == ref["refusals"]
                and abs(elapsed[0] - ref["seconds"]) < 1e-8
            )
            score = (ratio(h, p) + ratio(d, n)) / 2
            errors.append(matches(score, ref["balanced"]))
            tables[model] = (elapsed, score)
        a, b = tables["reader"]
        u, v = tables["general"]
        errors.append(matches(ratio(u, a), report[panel]["ratio"]))
        errors.append(matches(b - v, report[panel]["reader_minus_general"]))
    return errors


def main(pin):
    start = perf_counter()
    root = c.bounds(8, False)
    target = c.OUT / "recount.json"
    if target.exists():
        raise FileExistsError(target)
    report = c.admit(grade.OUT, pin)
    freeze = seal.verify(report["seal"])
    settings = train.release(freeze["calibration"])
    records = list(load_rows(grade.LEDGER, report["ledger"]))
    short = list(load_rows(grade.SPEED, report["timings"]))
    checks = calibration(settings)
    decisions = verify_records(freeze, records, settings)
    errors = []
    assert report["seeds"] == grade.SEEDS and report["draws"] == 10000
    for group, data in report["tasks"].items():
        errors.extend(answers_for(records, group, data, report["draws"]))
    for lang, data in report["speed"].items():
        errors.extend(speed(short, lang, data, report["draws"]))
    cost = c.receipt(root, start)
    assert cost["seconds"] < 3600 and cost["swap_bytes"] == 0
    write(
        target,
        dict(
            grade=pin,
            code=sha(__file__),
            requests=len(records),
            timed=len(short),
            verified_decisions=decisions,
            thresholds=checks,
            intervals=len(errors),
            largest_drift=max(errors),
            cost=cost,
        ),
    )
    print(len(errors), max(errors), sha(target), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
