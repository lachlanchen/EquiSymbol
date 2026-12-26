"""Score ordered physical cells and actual wording separately from meaning."""

from collections import Counter
import sys
import json
import numpy as np
from research.visual_dialogue import common as c
from research.glyph_citations import review, study as prior
from . import mask, study as s

SEED = 1200684
DRAWS = 10000
BALLOT = s.W / "votes.json"
KEYS = ("opened", "page", "ordered", "words", "whole", "natural")
MODES = ("mixed", "first")


def reading(t, reference, expected):
    packet = t["live"]
    page = packet["sheet"]
    a = packet["answer"]
    if a is None:
        assert page is None
        return dict.fromkeys(KEYS, False) | dict(letters=0, stop="absent")
    chosen = t["selected"]
    marks = chosen["marks"]
    assert [item["digest"] for item in page["entries"]] == t["sheet"]["slots"]
    exact = t["sheet"] == reference
    assert marks == [w["digest"] for w in a["aligned"]]
    first = chosen["stop"] == "stop"
    natural = first and a["stop"] in c.STOP
    words = t["words"]["record"]["text"]
    n = sum(x.isalpha() for x in words) if words is not None else 0
    ordered = exact and marks == expected and first
    return dict(
        opened=True,
        page=exact,
        ordered=ordered,
        words=n >= 8,
        whole=ordered and natural and n >= 8,
        natural=natural,
        letters=n,
        stop=a["stop"],
    )


def matched(source, now, before, truth, keys, votes):
    for r, row, old, ref in zip(source, now, before, truth, strict=True):
        assert r["rank"] == row["rank"] == old["rank"] == ref["rank"]
        out = []
        for i, (x, y) in enumerate(zip(row["turns"], old["turns"], strict=True)):
            a = y["methods"]["original"]["actual"]
            baseline = dict(
                opened=a["available"],
                page=a["page"],
                ordered=a["page"] and a["exact"] and a["stop"] in c.STOP,
                words=a["wording"],
                whole=a["whole"],
                natural=a["stop"] in c.STOP,
                letters=a["letters"],
                stop=a["stop"],
            )
            new = reading(x, r["supplied"], ref["marks"][:: 1 if i == 0 else -1])
            if r["index"] < 8:
                new.update(meaning=votes[keys[r["rank"], i]]["grade"])
                baseline.update(meaning=a["meaning"])
            out.append(dict(mixed=baseline, first=new))
        yield dict(rank=r["rank"], index=r["index"], pool=r["pool"], turns=out)


def stats(rows):
    assert len(rows) == 32 and [r["index"] for r in rows] == list(range(32))
    x = {}
    both = {}
    for k in MODES:
        all_turns = [t[k] for r in rows for t in r["turns"]]
        paired = {
            metric: [int(all(t[k][metric] for t in r["turns"])) for r in rows]
            for metric in KEYS
        }
        both[k] = np.asarray(paired["whole"], dtype=int)
        x[k] = dict(
            singles={m: sum(t[m] for t in all_turns) for m in KEYS},
            doubles={m: sum(paired[m]) for m in KEYS},
            stops=Counter(t["stop"] for t in all_turns),
            meaning=Counter(t["meaning"] for t in all_turns if "meaning" in t),
            joined=sum(t["whole"] and t.get("meaning") == "whole" for t in all_turns),
        )
    delta = both["first"] - both["mixed"]
    rng = np.random.Generator(np.random.PCG64(SEED))
    low, high = np.quantile(
        delta[rng.integers(32, size=(DRAWS, 32))].mean(1), [0.025, 0.975]
    )
    return x | dict(
        wins=int(sum(delta > 0)),
        losses=int(sum(delta < 0)),
        gain=float(delta.mean()),
        lower=float(low),
        upper=float(high),
        advantage=bool(low > 0 and delta.sum() > 0),
    )


def main(pin):
    start = s.begin("result")
    reserved = s.read("mask", pin)
    h = c.sha(BALLOT)
    votes = review.check(
        reserved,
        json.loads(c.check(BALLOT, h).read_bytes(), object_pairs_hook=review.unique),
    )
    run = s.read("write", reserved["write"])
    source, now, keys = mask.check(run)
    assert set(keys.values()) == set(votes)
    data = prior.read("data", run["data"])
    control = prior.read("recount", run["control"])
    previous = prior.read("result", control["result"])
    rows = list(
        matched(
            source,
            now,
            c.consume(prior.W / "joined.jsonl.gz", previous["rows"]),
            c.consume(prior.W / "targets.jsonl.gz", data["references"]),
            keys,
            votes,
        )
    )
    pools = {p: stats([r for r in rows if r["pool"] == p]) for p in ("sign", "word")}
    s.publish(
        "result",
        start,
        reserved["bindings"]
        | s.bind(
            s.path("mask"),
            s.R / "grade.py",
            prior.R / "review.py",
            prior.path("result"),
        ),
        mask=pin,
        ballot=h,
        rows=c.rows(s.W / "joined.jsonl.gz", rows),
        pools=pools,
        advantage=all(w["advantage"] for w in pools.values()),
        seed=SEED,
        draws=DRAWS,
        reading="Single model reader. Earlier questions may be familiar. No independent human assessment.",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
