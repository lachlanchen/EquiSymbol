"""Check every score from the two sealed streams and recompute the image bootstrap.

No material from a particular question is published. Authentication of the release
and both sets of visual records always precedes access to an answer column.
"""

from __future__ import annotations
from collections import Counter, defaultdict
from math import ceil, floor, fsum, prod
import re
import sys

import numpy as np
import pyarrow.parquet as pq

from . import mark, validation, study as d
from .study import c

REPLICATES = 10000
SEED = 1200410
WANTED = {
    "2b": ("field", "overview", "whole"),
    "8b": ("field", "overview", "whole", "centre", "after", "difference"),
}


def edit(s, t):
    """One rolling row, one cell per code point of the shorter string."""
    if len(t) > len(s):
        s, t = t, s
    if not t or s == t:
        return len(s) - len(t)
    a = list(range(len(t) + 1))
    for i, u in enumerate(s, 1):
        b = [i]
        for j, v in enumerate(t):
            b.append(min(a[j] + (u != v), 1 + min(a[j + 1], b[j])))
        a = b
    return a[-1]


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


def compare(record, refs):
    done = record["stop"] in {"close", "stop"}
    reply = record["text"]
    literal = reply in refs
    invalid = reply is None
    u = norm(reply or "")
    assert record["valid"] == (done and not invalid)
    observed = done and bool(u)
    score = 0.0
    exact = False
    if observed:
        for target in refs:
            v = norm(target)
            width = max(len(u), len(v))
            cost = edit(u, v)
            if cost == 0:
                exact = True
            if cost * 2 < width:
                score = max(score, 1 - cost / width)
    return dict(
        anls=score,
        exact=exact,
        literal=observed and literal,
        invalid=invalid,
        stop=done,
        empty=not u,
    )


def verify_scores(items, observed, saved):
    by_page = defaultdict(list)
    i = 0
    for p in validation.shards():
        # Load only the fields needed for rejoining. No optical hints or OCR.
        with pq.ParquetFile(p) as table:
            cols = table.read(columns=["questionId", "answers"], use_threads=False)
            for pos in range(len(cols)):
                references = cols["answers"][pos].as_py()
                assert references and all(isinstance(t, str) for t in references)
                line = saved[i]
                raw = items[i]
                assert str(cols["questionId"][pos].as_py()) == raw["id"] == line["id"]
                assert line["picture"] == raw["rgb"] and line["i"] == i
                assert line["references"] == c.digest(c.orjson.dumps(references))
                r = {}
                for size, conditions in WANTED.items():
                    for mode in conditions:
                        reply = observed[size][i]["arms"][mode]["output"]["record"]
                        r[f"{size}-{mode}"] = compare(reply, references)
                if line["scores"] != r:
                    raise AssertionError("A numerical or completion check differed")
                by_page[raw["rgb"]].append(r)
                i += 1
    assert i == len(saved) == len(items) == 2801 and len(by_page) == 500
    return by_page


def draws(number, replicates, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    # One vector of multiplicities per replicate, retaining all questions
    # attached to a selected image, including repeated selections.
    matrix = np.empty((replicates, number), float)
    for i in range(replicates):
        matrix[i] = np.bincount(rng.integers(number, size=number), minlength=number)
    return matrix


def limits(sample):
    a = np.sort(sample)

    def at(p):
        h = p * (len(a) - 1)
        j = floor(h)
        return (1 - (h - j)) * a[j] + (h - j) * a[ceil(h)]

    return [at(0.025), at(0.975)]


def check_interval(given, x):
    b = limits(x)
    drift = max(abs(a - u) for a, u in zip(given, b, strict=True))
    assert drift < 1e-12
    return drift


def check_stats(pages, reference):
    ns = sorted(pages)
    counts = np.asarray([len(pages[p]) for p in ns])
    n = int(counts.sum())
    assert (n, len(ns)) == (reference["questions"], reference["images"])
    assert (SEED, REPLICATES) == (reference["seed"], reference["draws"])
    boot = draws(len(ns), REPLICATES, SEED)
    den = boot @ counts
    reduced = {}
    flat = {}
    drift = []
    arms = reference["arms"]
    assert set(arms) == {s + "-" + m for s, t in WANTED.items() for m in t}
    for name, r in arms.items():
        values = [[a[name] for a in pages[q]] for q in ns]
        for key in ("exact", "literal", "stop", "invalid", "empty", "anls"):
            rows = [u[key] for v in values for u in v]
            if key == "anls":
                assert abs(r[key] - fsum(rows) / n) < 1e-12
            else:
                assert sum(rows) == r[key]
            if key in ("anls", "exact"):
                reduced[name, key] = np.asarray(
                    [fsum(u[key] for u in v) for v in values]
                )
                flat[name, key] = np.asarray(rows, dtype=float)
        drift.append(
            check_interval(r["interval"], (boot @ reduced[name, "anls"]) / den)
        )

    def pair(first, second, r):
        for key in ("anls", "exact"):
            scores = r[key]
            z = reduced[first, key] - reduced[second, key]
            difference = flat[first, key] - flat[second, key]
            assert abs(fsum(difference) / n - scores["change"]) < 1e-12
            for k, b in (
                ("gain", difference > 0),
                ("loss", difference < 0),
                ("ties", difference == 0),
            ):
                assert int(b.sum()) == scores[k]
            drift.append(check_interval(scores["bounds"], (boot @ z) / den))

    flags = {}
    for s, arms_wanted in WANTED.items():
        tests = reference["field_minus"][s]
        assert set(tests) == set(arms_wanted) - {"field"}
        for mode, diff in tests.items():
            pair(s + "-field", s + "-" + mode, diff)
            if s == "8b":
                flags[mode] = bool(
                    limits(
                        (
                            boot
                            @ (
                                reduced["8b-field", "anls"]
                                - reduced["8b-" + mode, "anls"]
                            )
                        )
                        / den
                    )[0]
                    > 0
                )
    for mode in WANTED["2b"]:
        pair("8b-" + mode, "2b-" + mode, reference["large_minus_small"][mode])
    assert len(drift) == 29 and flags == reference["passed"]
    useful = flags["whole"] and flags["overview"]
    assert reference["useful"] == useful
    assert reference["offer"] == (useful and flags["centre"])
    assert reference["mechanism"] == (flags["after"] and flags["difference"])
    return dict(
        intervals=len(drift),
        maximum_error=float(max(drift)),
        matched_scores=n * len(reference["arms"]),
        flags=flags,
    )


def resources(observed, outputs):
    readings = {}
    for s, conditions in WANTED.items():
        receipt = d.read("emit-" + s, outputs[s])
        stats = {}
        for arm in conditions:
            costs = Counter()
            observed_width = 0
            for r in observed[s]:
                a = r["arms"][arm]
                sites = sum(prod(hw) for hw in a["grid"])
                full = sites + (
                    prod(r["hw"]) if arm not in ("overview", "whole") else 0
                )
                costs.update(
                    requests=1,
                    decisions=len(a["output"]["record"]["feedback"]),
                    visual=sites,
                    all_visual=full,
                )
                if a["reused"]:
                    costs["reused"] += 1
                    twin = r["arms"][a["reused"]]
                    assert all(a[key] == twin[key] for key in ("request", "output"))
                    assert twin["region"]["packet"] == a["region"]["packet"]
                    continue
                costs["physical"] += 1
                observed_width += sites
                seconds = a["prepare_s"] + a["forward_s"] + a["write_s"] + a["save_s"]
                if arm != "whole":
                    seconds += r["coarse_s"]
                    if arm != "centre":
                        seconds += r["observe_s"]
                costs["physical_time_s"] += seconds
            costs["physical_visual"] = observed_width
            for k, v in costs.items():
                assert abs(v - receipt["arms"][arm].get(k, 0)) < 1e-6
            stats[arm] = dict(
                **costs,
                mean_s=costs["physical_time_s"] / costs["physical"]
                if costs["physical"]
                else None,
            )
        tally = receipt["tally"]
        assert (
            sum(b["physical_visual"] for b in stats.values())
            == tally["physical_visual"]
        )
        assert sum(b["physical"] for b in stats.values()) == tally["physical"]
        readings[s] = stats
    return readings


def run(pin):
    t = d.begin("recount", cuda=False)
    deps = d.bind()
    score = d.read("result", pin)
    data, outputs, inputs, outputs_by_model = mark.checked(score["verified"])
    assert data == score["data"] and outputs == score["outputs"]
    stats = resources(outputs_by_model, outputs)
    raw = list(c.consume(d.HOME / "scores.jsonl.gz", score["grades"]))
    pages = verify_scores(inputs, outputs_by_model, raw)
    report = check_stats(pages, score)
    d.publish(
        "recount",
        dict(result=pin, resources=stats, **report),
        t,
        deps,
        d.E / "result.json",
        d.R / "recount.py",
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
