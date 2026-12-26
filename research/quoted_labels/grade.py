"""Evaluate exact citations, explanations and complete answers separately."""

from collections import Counter
import json
import sys
import numpy as np
from research.glyph_citations import review, study as source
from research.open_library import study as old, grade as previous
from research.visual_dialogue import common as c
from . import mask, study as s

SEED = 1200692
SCORES = ("prose", "whole")
LABELS = ("sign", "word")


def vote(meta, records):
    if (
        len(records) != meta["distinct"]
        or c.digest("".join(sorted(records))) != meta["cards"]
    ):
        raise ValueError("Lost or injected card")
    for v in records.values():
        if set(v) != {"grade", "basis"} or v["grade"] not in {
            x + "-" + y for x in review.CATEGORIES for y in ("yes", "no")
        }:
            raise ValueError("Need two visible decisions")
        if not isinstance(v["basis"], str) or not 8 <= len(v["basis"].strip()) <= 800:
            raise ValueError("Explain each reading")
    return records


def assess(v, ordered, natural):
    reading, prose = v["grade"].rsplit("-", 1)
    return dict(
        grade=reading,
        content=prose == "yes",
        natural=natural,
        prose=prose == "yes" and natural,
        whole=ordered and natural and reading == "whole",
    )


def inputs(pin, sha):
    closed = s.read("mask", pin)
    ballots = vote(
        closed,
        json.loads(c.check(s.VOTES, sha).read_bytes(), object_pairs_hook=review.unique),
    )
    run = s.read("write", closed["write"])
    groups, summary = mask.check(run)
    assert all(closed[k] == v for k, v in summary.items())
    receipt = old.read("recount", run["previous"])
    oldscore = old.read("result", receipt["result"])
    prior = mask.write.old(run["previous"])
    data = source.read("data", prior["data"])
    references = list(c.consume(source.W / "targets.jsonl.gz", data["references"]))
    readings = list(c.consume(old.W / "joined.jsonl.gz", oldscore["rows"]))
    assert len(references) == len(readings) == 64 and len(groups) == 128
    return closed, ballots, groups, references, readings


def compare(inputs):
    _, ballots, groups, refs, prev = inputs
    rows = []
    all_counts = {pool: {m: Counter() for m in s.ARMS} for pool in LABELS}
    for n, (r, i, x, v, keys) in enumerate(groups):
        reference = refs[n // 2]
        prior = prev[n // 2]
        assert r["rank"] == reference["rank"] == prior["rank"] and n % 2 == i
        baseline = previous.reading(
            x, r["supplied"], reference["marks"][:: 1 if i == 0 else -1]
        )
        before = prior["turns"][i]["first"]
        assert all(before[k] == v for k, v in baseline.items())
        arm = {}
        for k in s.ARMS:
            if k == "previous":
                natural = baseline["natural"]
                rec = x["words"]
            else:
                rec = v["replies"][k]["words"] if v["history"] else None
                natural = (
                    rec is not None
                    and x["selected"]["stop"] == "stop"
                    and rec["record"]["stop"] in c.STOP
                )
            given = rec["record"]["text"] if rec else ""
            counts = all_counts[r["pool"]][k]
            counts["n"] += 1
            counts["exact_pictures"] += int(baseline["ordered"])
            counts["natural"] += int(natural)
            counts["long_exact"] += int(
                natural
                and baseline["ordered"]
                and sum(t.isalpha() for t in given or "") >= 8
            )
            if keys:
                arm[k] = assess(ballots[keys[k]], baseline["ordered"], natural) | dict(
                    key=keys[k]
                )
        if keys:
            rows.append(
                dict(
                    pool=r["pool"],
                    index=r["index"],
                    rank=r["rank"],
                    i=i,
                    ordered=baseline["ordered"],
                    earlier=before["meaning"],
                    arms=arm,
                )
            )
    assert len(rows) == 32
    return all_counts, rows


def interval(groups):
    assert len(groups) == 8 and all(isinstance(x, int) for x in groups)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(8, size=(10000, 8))
    v = np.array(groups)[draws].mean(1) / 2
    lo, hi = np.percentile(v, [2.5, 97.5])
    return dict(difference=sum(groups) / 16, lower=float(lo), upper=float(hi))


def measure(rows):
    lookup = {(r["index"], r["i"]): r for r in rows}
    assert set(lookup) == {(i, k) for i in range(8) for k in (0, 1)} and len(rows) == 16
    result = {}
    for a in s.ARMS:
        scores = [r["arms"][a] for r in rows]
        result[a] = dict(
            n=len(scores),
            grade=Counter(x["grade"] for x in scores),
            **{m: sum(x[m] for x in scores) for m in (*SCORES, "content", "natural")},
        )
    d = {}
    for m in SCORES:
        table = {
            (i, k): int(r["arms"]["caption"][m]) - int(r["arms"]["blank"][m])
            for (i, k), r in lookup.items()
        }
        g = [table[i, 0] + table[i, 1] for i in range(8)]
        d[m] = dict(
            **interval(g),
            gains=list(table.values()).count(1),
            losses=list(table.values()).count(-1),
        )
    repeat = sum(r["arms"]["previous"]["grade"] != r["earlier"] for r in rows)
    return dict(
        arms=result,
        contrast=d,
        earlier_disagreements=repeat,
        accepted=d["prose"]["lower"] > 0 and d["whole"]["losses"] == 0,
    )


def main(pin):
    start = s.begin("result")
    sha = c.sha(s.VOTES)
    args = inputs(pin, sha)
    counts, rows = compare(args)
    values = {k: measure([r for r in rows if r["pool"] == k]) for k in LABELS}
    bound = args[0]["bindings"] | s.bind(
        s.path("mask"),
        s.R / "grade.py",
        old.R / "grade.py",
        old.R / "recount.py",
        source.R / "review.py",
    )
    s.publish(
        "result",
        start,
        bound,
        mask=pin,
        ballot=sha,
        counts=counts,
        pools=values,
        accepted=all(x["accepted"] for x in values.values()),
        rows=c.rows(s.LEDGER, rows),
        seed=SEED,
        draws=10000,
        reviewer="One project-familiar model reader. Reuses questions and earlier reviews, with only method identities withheld.",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
