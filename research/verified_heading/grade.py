"""Grade original replies after both title policies have been sealed."""

from collections import Counter
import sys

import numpy as np
from research.visual_library import grade as earlier
from research.visual_focus import grade as prior
from . import replies as r, choose as d
from .replies import v, c
from .seal import check

RESULT = d.E / "result.json"
SCORES = d.W / "scores.jsonl.gz"
ACTIVE = "verified"
NAMES = (*r.ARMS, ACTIVE)
DRAWS = 10000


def load(pin):
    s = c.read(r.SEAL, pin)
    rec, model = r.verified(s["emit"])
    if any(s[k] != rec[k] for k in ("bindings", "files", "members", "fit", "source")):
        raise ValueError("changed release")
    info = d.verify(s["source"])
    items = d.fresh(s["source"])
    n = info["questions"]
    assert n == len(items) * 4 == rec["counts"]["verification"]
    assert all(s["counts"][k] == n for k in ("verification", *r.ARMS))
    assert sum(s["counts"]["choose_" + k] for k in r.ARMS) == n
    packets = c.consume(r.DEST / r.FILES[0], s["files"][r.FILES[0]])
    # Keep the new reference store out of the production and verification modules.
    refs = c.consume(d.W / "references.jsonl.gz", info["files"]["references"])
    connected = []
    with v.library() as book:
        for item, key, record in zip(items, refs, packets, strict=True):
            earlier.verify_key(book, item, key)
            assert key["rank"] == record["rank"] and record["panel"] == "verification"
            connected.append((item, key, record))
    _, previous, diagnostic = prior.load(r.PREVIOUS)
    assert model == previous
    return s, {
        "verification": connected,
        **{
            k: [(x, *pair) for x, pair in zip(group, diagnostic[k], strict=True)]
            for k, group in r.parent.lists(previous).items()
        },
    }


def family(item, key, output):
    assert item["rank"] == key["rank"] == output["rank"]
    turns = []
    for q, qk, t in zip(
        item["questions"], key["questions"], output["turns"], strict=True
    ):
        assert q["question"] == t["question"] == qk["question"]
        proof = t["visual"] if output["panel"] == "verification" else check(t, q)
        decisions = {a: prior.decision(key, qk, t, a) for a in r.ARMS}
        route = proof["route"]
        if route == "point":
            assert not t["reused"] and decisions[route]["addressed"]
        decisions[ACTIVE] = decisions[route]
        turns.append(
            dict(
                question=t["question"],
                variant=qk["variant"],
                lang=prior.LANG[qk["zh"]],
                proof=proof,
                arms=decisions,
            )
        )
    assert len(turns) == 4 and len({(t["lang"], t["variant"]) for t in turns}) == 4
    return dict(
        panel=output["panel"],
        rank=key["rank"],
        title=key["title"],
        pool=key["pool"],
        family=key["family"],
        turns=turns,
    )


def totals(rows, langs):
    turns = [x for r0 in rows for x in r0["turns"] if x["lang"] in langs]
    statistics = {}
    for a in NAMES:
        arms = [t["arms"][a] for t in turns]
        statistics[a] = {
            k: sum(x[k] for x in arms)
            for k in (
                "verbatim",
                "lookup",
                "opened",
                "stopped",
                "ink",
                "complete",
                "edited",
            )
        }
    return dict(
        families=len(rows),
        requests=len(turns),
        checked=sum(x["proof"]["checked"] for x in turns),
        routes=Counter(x["proof"]["route"] for x in turns),
        arms=statistics,
        complete_patterns=Counter(
            "".join(str(int(x["arms"][a]["complete"])) for a in NAMES) for x in turns
        ),
    )


def paired(rows, control):
    by_id = [
        [
            int(t["arms"][ACTIVE]["complete"]) - int(t["arms"][control]["complete"])
            for t in r0["turns"]
        ]
        for r0 in rows
    ]
    diff = np.asarray(by_id).mean(axis=1)
    n = len(diff)
    draws = np.random.Generator(np.random.PCG64(d.SEED)).integers(n, size=(DRAWS, n))
    lo, hi = np.quantile(diff[draws].mean(1), [0.025, 0.975])
    return dict(
        seed=d.SEED,
        draws=DRAWS,
        low=float(lo),
        high=float(hi),
        mean=float(diff.mean()),
        gain=by_count(by_id, 1),
        loss=by_count(by_id, -1),
    )


def by_count(rows, score):
    return sum(row.count(score) for row in rows)


def pool(rows):
    assert len(set(x["family"] for x in rows)) == len(rows)
    return dict(
        both=totals(rows, prior.LANG),
        languages={lang: totals(rows, (lang,)) for lang in prior.LANG},
        compared_with={a: paired(rows, a) for a in r.ARMS},
    )


def qualifies(pools):
    sign, word = pools["sign"], pools["word"]
    a = sign["both"]["arms"][ACTIVE]
    n = sign["both"]["requests"]
    return dict(
        heading=a["verbatim"] * 5 >= n * 4,
        answer=a["complete"] * 5 >= n * 4,
        gain=sign["compared_with"]["generated"]["low"] > 0,
        word=word["compared_with"]["generated"]["low"] >= -0.05,
        **{
            k + "_point": j["compared_with"]["point"]["low"] > 0
            for k, j in pools.items()
        },
    )


def grade(pin):
    start = c.start()
    seal, groups = load(pin)
    cases = {panel: [family(*g) for g in triples] for panel, triples in groups.items()}
    panels = {
        panel: {p: pool([r0 for r0 in rows if r0["pool"] == p]) for p in prior.GROUP}
        for panel, rows in cases.items()
    }
    gates = qualifies(panels["verification"])
    scores = c.rows(SCORES, (r0 for rows in cases.values() for r0 in rows))
    doc = dict(
        freeze=pin,
        diagnostic_freeze=r.PREVIOUS,
        fit=seal["fit"],
        source=seal["source"],
        order=NAMES,
        scores=scores,
        gates=gates,
        accepted=all(gates.values()),
        panels=panels,
        cost=c.cost(start),
    )
    for k, part in panels.items():
        for p, j in part.items():
            print(
                k,
                p,
                {a: b["complete"] for a, b in j["both"]["arms"].items()},
                j["compared_with"],
            )
    print("sealed", c.save(RESULT, doc), gates, doc["cost"])


if __name__ == "__main__":
    grade(*sys.argv[1:])
