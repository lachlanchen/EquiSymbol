"""Compare the precommitted paths with the paths selected from questions alone."""

import sys
from collections import defaultdict
import numpy as np
from research.conditional_reading import grade as previous, switches
from research.question_policy import grade as original, study as prior
from . import routes, study as s
from .study import c

CONTROLS = (*original.CONTROLS, "question", "reverse")
OUTPUT = "outcomes.gz"
SWITCH = original.SWITCH


def baseline():
    check = prior.read("check", s.PRIOR)
    assert check["verified"]
    return prior.read("result", check["result"])


def records(fp):
    model = s.read("routes", fp)
    old = s.old.read("switch", SWITCH)
    base = baseline()
    assert base["paths"] == SWITCH and old["verified"] and old["check"] == s.CHECK
    for row, stamp, past in zip(
        s.rows(model, routes.OUTPUT),
        s.old.rows(old, switches.FILE),
        prior.rows(base, original.OUTPUT),
        strict=True,
    ):
        for k in ("panel", "i", "turn"):
            assert row[k] == stamp[k] == past[k]
        assert bool(row["missing"]) == stamp["failure"] == (not past["active"])
        assert past["register"] == row.get("register")
        if not row["missing"]:
            assert stamp["break_at"] == (row["index"] == 1)
        scores = dict(past["scores"], question=past["scores"]["own"])
        for k in ("own", "displaced", "reverse"):
            scores[k] = original.path(k, row, stamp)
        chosen = row["own"]
        yield dict(
            past,
            scores=scores,
            chosen=chosen["motion"] if chosen else None,
            entering=chosen["entered"] if chosen else None,
            from_question=past["chosen"],
        )


def stats(rows):
    prior_stats = original.stats(rows)
    for key in ("question", "reverse"):
        prior_stats["f1"][key] = original.average(rows, key)
    changed = [r for r in rows if r["active"] and r["chosen"] != r["from_question"]]
    prior_stats["to_intended"] = sum(r["chosen"] == r["required"] for r in changed)
    prior_stats["away_from_intended"] = len(changed) - prior_stats["to_intended"]
    return prior_stats


def decide(metrics, paired, pool):
    check = {k: pool[k]["interval"][0] > 0 for k in ("full", "displaced", "question")}
    for lang in previous.FIRST:
        check[lang + "_retain"] = paired[lang]["reference"]["interval"][0] > -0.03
        check[lang + "_f1"] = metrics[lang]["all"]["f1"]["own"] > (
            0.55 if lang == "zh" else 0.4
        )
    return dict(
        support=check,
        advance=all(check.values()),
        order=pool["reverse"]["interval"][0] > 0,
    )


def compare(rows):
    metrics = {}
    paired = {}
    distribution = defaultdict(list)
    for p in previous.FIRST:
        subset = sorted([r for r in rows if r["panel"] == p], key=previous.address)
        stat = metrics[p] = dict(
            all=stats(subset),
            first=stats([r for r in subset if r["turn"] == 0]),
            later=stats([r for r in subset if r["turn"] != 0]),
            domains={},
        )
        for g in sorted(set(r.get("domain", p) for r in subset)):
            stat["domains"][g] = stats([r for r in subset if r.get("domain", p) == g])
        ids, times, n = previous.replicate(subset)
        paired[p] = {}
        for k in CONTROLS:
            changes = np.array([r["scores"]["own"] - r["scores"][k] for r in subset])
            sample = (
                times @ np.bincount(ids, weights=changes, minlength=times.shape[1])
            ) / n
            paired[p][k] = dict(
                delta=float(changes.mean()), interval=previous.interval(sample)
            )
            distribution[k].append(sample)
    pooled = {
        k: dict(
            delta=float(np.mean([b[k]["delta"] for b in paired.values()])),
            interval=previous.interval(np.mean(distribution[k], axis=0)),
        )
        for k in CONTROLS
    }
    return dict(
        metrics=metrics,
        paired=paired,
        pooled=pooled,
        decision=decide(metrics, paired, pooled),
        question_ceiling=original.ceiling(rows),
    )


def main(pin):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "routes.py",
        s.R / "verify.py",
        c.check(s.path("verify"), pin),
        s.old.R / "grade.py",
        s.old.R / "switches.py",
        s.old.path("result"),
        prior.R / "grade.py",
        c.check(prior.path("check"), s.PRIOR),
        prior.path("result"),
        s.old.path("switch"),
    )
    guard = s.read("verify", pin)
    assert guard["verified"]
    rows = list(records(guard["routes"]))
    report = compare(rows)
    assert len(rows) == 10379
    print(report["decision"], flush=True)
    files = {OUTPUT: c.rows(s.W / OUTPUT, rows)}
    s.finish("result", t, b, verify=pin, files=files, paths=SWITCH, **report)


if __name__ == "__main__":
    main(sys.argv[1])
