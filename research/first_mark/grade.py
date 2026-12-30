"""Score all original requests after the anonymous strip archives are closed."""

from collections import defaultdict
from itertools import islice
import sys
import math
import numpy as np
from research.continuing_ink import grade as old, pieces as runs, reserve
from . import study as s, emit
from .study import prior, c

MARKS = (
    "valid",
    "literal",
    "exact",
    "novel",
    "page",
    "question",
    "training",
    "stop",
    "words",
)
MODES = (*s.RULES, "root", "continue")
SETS = ("all", "new", "absent", "constructed", "new_constructed")
LINKS = (
    ("mixed", "root"),
    ("mixed", "continue"),
    ("mixed", "displaced"),
    ("mixed", "adapted"),
    ("mixed", "stock"),
    ("mixed", "guided"),
    ("mixed", "clean"),
    ("adapted", "root"),
    ("adapted", "continue"),
    ("adapted", "adapted_displaced"),
    ("adapted", "stock"),
    ("guided", "adapted"),
    ("stock", "root"),
    ("stock", "continue"),
)
PATH = "grade/decisions.jsonl.gz"


def rows(guard):
    assert guard["verified"] and guard["matched"]
    frozen = s.read("read", guard["read"])
    previous = prior.read("check", s.AUDIT)
    result = prior.read("result", previous["result"])
    assert previous["verified"]
    source = prior.read("source", prior.read("materials", s.FIT)["source"])
    items = list(prior.records(source, reserve.INPUT))
    answers = list(prior.records(source, prior.SECRET))
    history = list(prior.records(result, "scores.jsonl.gz"))
    train = {
        r["answer"]
        for key in (reserve.FABLE, reserve.QA)
        for r in prior.records(source, key)
    }
    shared = runs.shared_training(
        {old.normal(a) for ref in answers for a in ref["answers"]},
        ({"answer": a} for a in train),
    )
    data = s.records(frozen, emit.ROWS)
    for item, ref, hist in zip(items, answers, history, strict=True):
        if item["group"] not in s.TESTS:
            continue
        assert item["id"] == hist["id"] == ref["id"]
        refs = ref["answers"]
        toks = [old.normal(z) for z in refs]
        sources = old.normal(item["passage"]), old.normal(item["question"])
        hard = all(
            runs.tally(z, shared, *sources) in ("two_runs", "more_runs", "new_words")
            for z in toks
        )
        fresh = not item["prior"]
        subset = dict(
            all=True,
            new=fresh,
            constructed=hard,
            new_constructed=fresh and hard,
            absent=hist["eligible"]["neither"] and hist["eligible"]["new_wording"],
        )
        values = {}
        observed = {}
        for view, row in zip(prev_views(), islice(data, 3), strict=True):
            assert item["id"] == row["id"] and view == row["trial"]
            for name, out in row["arms"].items():
                src = items[row["source"]]
                values[name] = old.credit(out, toks, refs, item, train, src, view)
                seen = out.get("answer")
                observed[name] = ((seen or {}).get("sha"), out["stop"])
        for arm in ("root", "continue"):
            values[arm] = hist["scores"]["stream_" + arm]
        assert set(values) == set(MODES)
        changed = {
            mode: int(observed["adapted"] != observed[mode])
            for mode in ("mixed", "guided", "stock")
        }
        yield dict(
            id=item["id"],
            title=item["title"],
            group=item["group"],
            sample=subset,
            scores=values,
            different=changed,
        )
    assert next(data, None) is None


def prev_views():
    return ("clean", "stream", "displaced")


def contrast(rows):
    table = defaultdict(list)
    for x in rows:
        table[x["title"]].append(x["scores"])
    weights = np.array([len(v) for v in table.values()])
    sums = np.array(
        [
            [math.fsum(r[a]["f1"] - r[b]["f1"] for r in group) for a, b in LINKS]
            for group in table.values()
        ]
    )
    gen = np.random.Generator(np.random.PCG64(s.DRAW))
    index = gen.integers(len(table), size=(10_000, len(table)))
    sample = sums[index].sum(1) / weights[index].sum(1)[:, None]
    lo, hi = np.percentile(sample, (2.5, 97.5), axis=0, method="linear")
    out = {}
    for i, (a, b) in enumerate(LINKS):
        diff = [x["scores"][a]["f1"] - x["scores"][b]["f1"] for x in rows]
        out[a + "-" + b] = dict(
            delta=math.fsum(diff) / len(diff),
            interval=[float(lo[i]), float(hi[i])],
            wins=sum(x > 0 for x in diff),
            losses=sum(x < 0 for x in diff),
        )
    return out


def summary(rows):
    if not rows:
        return dict(n=0)
    scores = {}
    for k in MODES:
        parts = [x["scores"][k] for x in rows]
        scores[k] = dict(
            **{key: sum(x[key] for x in parts) for key in MARKS},
            **{
                key: math.fsum(x[key] for x in parts) / len(parts)
                for key in ("f1", "lcs")
            },
        )
    return dict(
        n=len(rows),
        stories=len({r["title"] for r in rows}),
        scores=scores,
        different={
            arm: sum(r["different"][arm] for r in rows)
            for arm in ("mixed", "guided", "stock")
        },
        paired=contrast(rows),
    )


def decision(groups):
    def qualify(t):
        counts = t["scores"]
        lower = {k: v["interval"][0] for k, v in t["paired"].items()}

        def passes(key, donor):
            return counts[key]["valid"] >= 0.95 * t["n"] and all(
                lower[key + "-" + v] > 0 for v in ("continue", "root", donor)
            )

        return dict(
            mixed=passes("mixed", "displaced") and lower["mixed-adapted"] > -0.01,
            adapted=passes("adapted", "adapted_displaced"),
            gain=lower["mixed-adapted"] > 0,
        )

    splits = {k: qualify(v["all"]) for k, v in groups.items()}
    whole = {
        k: all(x[k] for x in splits.values()) for k in ("mixed", "adapted", "gain")
    }
    selected = "mixed" if whole["mixed"] else "adapted" if whole["adapted"] else None
    return dict(by_split=splits, qualifies=whole, application=selected)


def main(pin):
    start = s.start(
        "result",
        s.path("seal"),
        s.R / "grade.py",
        s.R / "emit.py",
        s.R / "seal.py",
        prior.R / "grade.py",
        prior.R / "pieces.py",
        prior.path("check"),
        prior.path("result"),
    )
    guard = s.read("seal", pin)
    samples = list(rows(guard))
    groups = {}
    for group, count in s.GROUPS.items():
        panel = [r for r in samples if r["group"] == group]
        assert len(panel) == count and len(set(r["id"] for r in panel)) == count
        groups[group] = {
            tag: summary([x for x in panel if x["sample"][tag]]) for tag in SETS
        }
        assert groups[group]["all"]["stories"] == 23
        print(
            group,
            {
                k: (v["valid"], v["exact"], round(100 * v["f1"], 2))
                for k, v in groups[group]["all"]["scores"].items()
            },
        )
    chosen = decision(groups)
    print(chosen, flush=True)
    s.finish(
        "result",
        start,
        files={PATH: c.rows(s.W / PATH, samples)},
        seal=pin,
        prior=s.AUDIT,
        groups=groups,
        decision=chosen,
        seed=s.DRAW,
        draws=10000,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
