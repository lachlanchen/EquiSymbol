"""Recount paired decisions straight from answers and whole-page membership."""

import collections
import math
import sys
import unicodedata

import numpy as np
from research.visual_dialogue import common as c, grade
from . import emit, fit


def plain(x, t):
    if t in ("wmt22", "reading"):
        return "".join(x.split())
    return " ".join(unicodedata.normalize("NFKC", x).casefold().split())


def gram_counts(x, y):
    """Count tuples of successive characters and clip each by its reference count."""
    p, r = [], []
    for k in range(1, min(6, len(x), len(y)) + 1):
        strips = [collections.Counter(zip(*(w[s:] for s in range(k)))) for w in (x, y)]
        common = sum(min(v, strips[1][t]) for t, v in strips[0].items())
        p.append(common / strips[0].total())
        r.append(common / strips[1].total())
    if not sum(p):
        return 0.0
    a, b = math.fsum(p) / len(p), math.fsum(r) / len(r)
    return 5 / (1 / a + 4 / b)


def labels(answer, task, truth):
    valid = answer["stop"] in ("stop", "close") and answer["text"] is not None
    x = plain(answer["text"], task) if valid else ""
    y = [plain(ref, task) for ref in truth]
    hit = bool(x and x in y)
    return valid, hit, gram_counts(x, y[0]) if task == "wmt22" else float(hit)


def trace(left, right):
    d = [a - b for a, b in zip(left, right, strict=True)]
    rng = np.random.Generator(np.random.PCG64(1200380))
    # Summing in bootstrap blocks changes only the grouping in memory.
    reps = []
    for _ in range(20):
        indices = rng.integers(0, len(d), (500, len(d)))
        reps.extend(np.take(d, indices).mean(axis=-1).tolist())
    reps.sort()

    def at(q):
        i = (len(reps) - 1) * q
        return reps[int(i)] * (1.0 - (i % 1)) + reps[int(i) + 1] * (i % 1)

    return dict(
        wins=sum(t > 0 for t in d),
        ties=d.count(0),
        losses=sum(t < 0 for t in d),
        lower=at(0.025),
        upper=at(0.975),
        mean=math.fsum(d) / len(d),
        n=len(d),
    )


def recount(score_pin):
    out = fit.fresh("recount")
    clock = c.start()
    result = fit.load("result", score_pin)
    freeze, additional = emit.releases(result["freeze"])
    cases, raw, gold = grade.open_panel(freeze["original"])
    records = list(c.consume(fit.W / "scores.jsonl.gz", result["ledger"]))
    raw.update(additional)
    sizes = collections.Counter()
    metrics = result["metrics"]
    ledgers = collections.defaultdict(lambda: collections.defaultdict(list))
    errors = []
    for case, check, answers in zip(cases, records, gold, strict=True):
        uid = case["id"]
        task = case["task"]
        assert uid == answers["id"] == check["id"] and check["family"] == case["family"]
        for name, views in check["scores"].items():
            for view, rec in views.items():
                original = raw[name][uid, view]
                ready, hit, value = labels(original, task, answers["answers"])
                assert (ready, hit, original["visible"], original["stop"]) == (
                    rec["clean"],
                    rec["exact"],
                    rec["output"],
                    rec["stop"],
                )
                errors.append(abs(value - rec["score"]))
                sizes[name] += 1
                if view == "photograph":
                    key = (
                        task
                        if task in ("reading", "book")
                        else task + "/" + case["subset"]
                    )
                    ledgers[key, name][case["family"]].append(value)
    assert set(sizes.values()) == {3271} and len(sizes) == 5
    units = {}
    for (label, name), buckets in ledgers.items():
        paired = label in ("book", "reading")
        if paired:
            assert all(len(vals) == 2 for vals in buckets.values())
        units[label, name] = [
            float(all(vals)) if paired else sum(vals) / len(vals)
            for vals in buckets.values()
        ]
        errors.append(
            abs(
                np.mean(units[label, name])
                - metrics[label]["metrics"][name]["photograph"]["family_mean"]
            )
        )
    decisions = {}
    for label, (left, r, margin) in {
        "auxiliary": ("forecast", "small", 0.0),
        "forecast_retention": ("forecast", "predict", -0.05),
        "small_retention": ("small", "predict", -0.05),
    }.items():
        checks = {}
        for key, low in zip(
            ("reading", "book", "wmt22/en-zh", "wmt22/zh-en"),
            (margin, -0.05, -0.02, -0.02),
            strict=True,
        ):
            sample = trace(units[key, left], units[key, r])
            ref = metrics[key]["paired"][left + "-" + r + "/photograph"]
            errors.extend(abs(value - ref[k]) for k, value in sample.items())
            assert (sample["lower"] > low) == result["decision"][label]["checks"][key][
                "passed"
            ]
            checks[key] = sample["lower"] > low
        assert all(checks.values()) == result["decision"][label]["passed"]
        decisions[label] = checks
    assert max(errors) < 1e-12 and len(errors) >= 16355
    bindings = c.pins([fit.R / "recount.py", fit.E / "result.json"])
    print(
        c.save(
            out,
            dict(
                bindings=bindings,
                counts=sizes,
                conditions=decisions,
                compared=len(errors),
                maximum=float(max(errors)),
                cost=c.cost(clock),
            ),
        )
    )


if __name__ == "__main__":
    recount(*sys.argv[1:])
