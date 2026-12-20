"""Repeat the entry bootstrap from counts and separate losses after the correct crop."""

from collections import Counter, defaultdict
from pathlib import Path
import sys
import numpy as np

from research.visual_dialogue import common as c

NAME = "visual-evidence-selection"
E, W = c.BASE / NAME, c.HOME / NAME


def verify_group(rows, report, entries):
    assert (
        len(rows) == report["queries"]
        and sum(x["right_page"] for x in rows) == report["correct_entrances"]
    )
    for name, arm in report["arms"].items():
        tab = Counter()
        for x in rows:
            tab.update(x["scores"][name])
        assert all(v == arm[k] for k, v in tab.items())
    if not entries:
        return
    families = defaultdict(list)
    change = defaultdict(Counter)
    for x in rows:
        families[x["rank"]].append(x)
        code = x["retained"].get("focus", {})
        outcome = tuple(x["scores"][arm]["correct"] for arm in ("full", "focus"))
        tag = {
            (True, True): "both",
            (True, False): "lost",
            (False, True): "gained",
            (False, False): "neither",
        }[outcome]
        category = (
            "wrong_page"
            if not x["right_page"]
            else "intact"
            if code["taken"] == code["available"]
            else "isolated"
            if code["only"]
            else "plus_other"
            if code["all"]
            else "incomplete"
        )
        change[category][tag] += 1
    assert len(families) == report["entries"]
    rng = np.random.default_rng(1200385)
    draws = rng.integers(0, len(families), size=(10_000, len(families)))
    freq = np.stack([np.bincount(q, minlength=len(families)) for q in draws])
    for arm, comparisons in report["comparisons"].items():
        for unit, b in comparisons.items():
            ds = []
            summary = []
            for fr in families.values():
                a = [int(x["scores"]["focus"]["correct"]) for x in fr]
                z = [int(x["scores"][arm]["correct"]) for x in fr]
                if unit == "all_correct":
                    a, z = [min(a)], [min(z)]
                ds.extend(u - v for u, v in zip(a, z, strict=True))
                summary.append(sum(a) - sum(z))
            assert ds.count(1) == b["gains"] and ds.count(-1) == b["losses"]
            assert sum(ds) / len(ds) == b["delta"]
            boots = (freq @ np.asarray(summary)) / len(ds)
            assert np.array_equal(np.percentile(boots, [2.5, 97.5]), b["interval"])
    return dict(change)


def run(pin):
    start = c.start()
    out = E / "recount.json"
    if out.exists():
        raise FileExistsError(out)
    primary = c.read(E / "result.json", pin)
    c.verify(primary["bindings"])
    items = list(c.consume(W / "scores.jsonl.gz", primary["scores"]))
    marks = c.read(E / "freeze.json", primary["freeze"])
    turns = list(
        c.consume(W / "answers" / "turns.jsonl.gz", marks["files"]["turns.jsonl.gz"])
    )
    for x, d in zip(items, turns, strict=True):
        assert all(x[k] == d[k] for k in ("task", "rank", "index", "view"))
        for arm, r in d["turns"].items():
            answer = r["answer"]["record"]
            assert (answer["stop"] == "close") == x["scores"][arm]["complete"]
    groups = {}
    audits = 0
    for t in ("field", "count"):
        cohort = [x for x in items if x["task"] == t]
        groups[t] = verify_group(cohort, primary[t], True)
        for key, strata in primary[t]["split"].items():
            for tag, rec in strata.items():
                verify_group([x for x in cohort if str(x[key]) == tag], rec, False)
                audits += 1
    print(
        c.save(
            out,
            dict(
                source=pin,
                code=c.sha(Path(__file__)),
                items=len(items),
                calls=sum(len(t["turns"]) for t in turns),
                strata=audits,
                intervals=8,
                transitions=groups,
                cost=c.cost(start),
            ),
        ),
        groups,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
