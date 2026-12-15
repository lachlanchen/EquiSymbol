"""Regrade the 142,800 outputs and recompute interval endpoints from document-level sums."""

from pathlib import Path
from time import perf_counter
from collections import defaultdict
import itertools
import statistics
import sys
import numpy as np
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import receipt, cpu
from research import time_continuous_page as prior

grade = prior.grade
run = prior.run
OUTPUT = run.PUB / "recount.json"


def rebuild(meta):
    addresses = load_rows(run.OUT / "rows.gz", read(run.FREEZE)["files"]["rows.gz"])
    correct = grade.first.audit
    assert sha(correct.CHECK) == meta["prior_labels"]
    truths = load_rows(correct.PRIVATE, read(correct.CHECK)["labels"])
    rows = load_rows(grade.DETAIL, meta["ledger"])
    groups = defaultdict(list)
    n = 0
    for r in rows:
        p = {}
        for condition in ("intact", "erased"):
            a, y = next(addresses), next(truths)
            assert a["condition"] == condition == y["condition"]
            for k in ("view", "lang", "index"):
                assert r[k] == a[k] == y[k]
            assert r["doc"] == y["doc"] and r["passage"] == y["paragraph"] and r["id"] == y["publisher"]
            valid = {(i, j) for i, j, h in y["all_widths"] if j - i <= 96}
            assert valid == set(map(tuple, r["legal"]))
            for reader, real in a["methods"].items():
                for mode, out in real["responses"].items():
                    key = reader + "." + mode
                    result = r[condition][key]
                    where = out["left"], out["right"]
                    assert where == tuple(result["hit"]) and 1 <= where[1] - where[0] <= 96
                    hit = where in valid
                    assert hit == result["exact"]
                    p[key + (".erased" if condition == "erased" else "")] = int(hit)
                    n += 1
        groups[r["lang"] + "." + r["view"]].append((r, p))
    assert next(truths, None) is next(addresses, None) is None and n == 142800
    return groups


def coupled(x, y):
    a, b = x
    c, d = y
    assert a["doc"] == c["doc"]
    return a, {k: v * d[k] for k, v in b.items() if not k.endswith("erased")}


def pairs(ss):
    buckets = defaultdict(list)
    for a, b in ss:
        if a["legal"]:
            buckets[(a["doc"], a["passage"])].append((a, b))
    for rows in buckets.values():
        for u, v in itertools.combinations(rows, 2):
            if not any(max(left, r) < min(x, y) for left, x in u[0]["legal"] for r, y in v[0]["legal"]):
                yield coupled(u, v)
                break


def panels(groups):
    for k, ss in groups.items():
        yield k, ss
        yield k + ".pairs", list(pairs(ss))
        yield k + ".long", [(a, b) for a, b in ss if sum(a["sizes"]) > 960]
        yield (
            k + ".beyond",
            [
                (a, b)
                for a, b in ss
                if a["legal"] and min(x[1] for x in a["legal"]) + a["sizes"][0] > 960
            ],
        )
        yield (
            k + ".high",
            [(a, b) for a, b in ss if a["legal"] and min(x[0] for x in a["legal"]) >= 1024],
        )
    for name in ("article", "paragraph"):
        yield (
            "both." + name,
            [coupled(a, b) for a, b in zip(groups["en." + name], groups["zh." + name], strict=True)],
        )


def intervals(rows, plan):
    assert len(rows) == plan["n"]
    if not rows:
        return 0.0
    keys = list(rows[0][1])
    counts = np.array([[p[k] for k in keys] for _, p in rows], int)
    assert plan["totals"] == dict(zip(keys, map(int, counts.sum(0))))
    by_doc = {}
    for i, (a, _) in enumerate(rows):
        by_doc.setdefault(a["doc"], []).append(i)
    n = len(by_doc)
    assert n == plan["articles"]
    m = np.stack([np.r_[len(ix), counts[ix, :].sum(0)] for ix in by_doc.values()])
    g = np.random.Generator(np.random.PCG64(604209))
    rates = np.empty((10000, len(keys)))
    for i in range(0, 10000, 200):
        values = m[g.integers(n, size=(200, n))].sum(1)
        rates[i : i + 200] = values[:, 1:] / values[:, :1]
    delta = 0.0
    for contrast, target in plan["contrasts"].items():
        i, j = map(keys.index, contrast.split(" - "))
        residual = counts[:, i] - counts[:, j]
        assert (residual > 0).sum() == target["gain"] and (residual < 0).sum() == target["loss"]
        calc = np.percentile(rates[:, i] - rates[:, j], (2.5, 97.5))
        delta = max(delta, max(abs(calc - target["ci"])), abs(residual.mean() - target["delta"]))
    return float(delta)


def clock(info):
    n = 0
    same = True
    table = defaultdict(lambda: defaultdict(list))
    for row in load_rows(prior.CASSETTE, info["ledger"]):
        n += 1
        same = same and row["equal"]
        if row["sweep"]:
            table[row["panel"], row["model"]][row["sweep"]].append(row["duration"])
    assert same == info["same"] and n == 2 * 7 * 3 * 64 + 4 * 3 * 32
    hundred = True
    for panel, p in info["populations"].items():
        times = {}
        for arm, stats in p["readers"].items():
            groups = table[panel, arm]
            assert all(len(a) == p["count"] for a in groups.values())
            t = statistics.median(sum(x) for x in groups.values()) / 1e6
            cells = list(itertools.chain.from_iterable(groups.values()))
            assert abs(t - stats["sweep"]) < 1e-7
            assert abs(statistics.median(cells) / 1e6 - stats["median"]) < 1e-8
            assert abs(np.quantile(cells, 0.95) / 1e6 - stats["p95"]) < 1e-8
            times[arm] = t
        if panel != "article":
            for arm, ratio in p["ratios"].items():
                assert abs(times["pages"] / times[arm] - ratio) < 1e-8
            hundred = hundred and times["pages"] > 100 * times["native"]
    assert hundred == info["above_100"]
    return n


def main(score, timing):
    before = perf_counter()
    group = cpu()
    if OUTPUT.exists() or sha(grade.RESULT) != score or sha(prior.OUTPUT) != timing or not __debug__:
        raise ValueError("Need both external releases")
    report = read(grade.RESULT)
    assert sha(run.FREEZE) == report["freeze"] and sha(grade.seal.OUT) == report["verification"]
    time = read(prior.OUTPUT)
    assert time["grade"] == score and time["freeze"] == report["freeze"]
    sets = dict(panels(rebuild(report)))
    assert (
        list(sorted(sets)) == sorted(report["panels"])
        and report["seed"] == 604209
        and report["reps"] == 10000
    )
    drift = max(intervals(rows, report["panels"][k]) for k, rows in sets.items())
    assert drift < 1e-13
    result = dict(
        code=sha(Path(__file__)),
        score=score,
        timing=timing,
        answers=142800,
        panels=len(sets),
        intervals=sum(len(p.get("contrasts", {})) for p in report["panels"].values()),
        max_difference=drift,
        timed_including_warmup=clock(time),
        cost=receipt(group, before),
    )
    write(OUTPUT, result)
    print(sha(OUTPUT), result["intervals"], drift)


if __name__ == "__main__":
    main(*sys.argv[1:])
