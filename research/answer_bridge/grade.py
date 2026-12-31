"""One denominator per arm, including every broken link and both sides of each page."""

from collections import Counter
import sys
import numpy as np
from equisymbol import number_places as numbers
from research.return_value import grade as past
from research.answer_address import grade as sentences
from . import study as s, population as data, emit, oracle
from .study import c


GRADES = "outcomes.gz"
PRIOR = "retention.gz"
FIELDS = (
    "first",
    "via",
    "exchanged",
    "oracle",
    "direct",
    "both",
    "changed",
    "rescued",
    "lost",
    "bypassed",
    "no_first",
    "no_second",
    "first_accept",
    "second_accept",
)
ERRORS = ("camera", "insertion", "no_bridge")


def load(pin):
    extra = s.read("oracle", pin)
    assert extra["verified"]
    for key in extra["files"]:
        s.file(extra, key)
    d, pop, labels = oracle.references(extra["freeze"])
    store = emit.requests(pop)
    return d, pop, labels, store, extra


def value(rec):
    if "error" in rec:
        assert rec["error"] in ERRORS
        return None, None, rec["error"]
    out = rec["event"]["response"]
    if not out:
        return None, None, "decline"
    ink = out["output"]
    return ink["packet"], ink["text"], out["operation"]


def measure(x, goals):
    packets = {}
    score = {}
    actions = {}
    for name in (*emit.PROBES, "oracle"):
        packet, text, mode = value(x[name])
        packets[name] = packet
        actions[name] = mode
        hit = text is not None and data.norm(text) in goals[int(name != "first")]
        score[name] = int(hit)
    score.update(
        both=score["first"] * score["via"],
        changed=int(packets["via"] != packets["exchanged"]),
        rescued=int(score["via"] == 0 and score["oracle"] == 1),
        lost=int(score["via"] == 1 and score["oracle"] == 0),
        bypassed=int(score["via"] == 1 and score["first"] == 0),
        no_first=int(actions["first"] in ERRORS),
        no_second=int(actions["via"] in ERRORS),
        first_accept=int(packets["first"] is not None),
        second_accept=int(packets["via"] is not None),
    )
    assert set(score) == set(FIELDS)
    return dict(score=score, actions=actions, packets=packets)


def grade(d, extra, labels, store):
    n = len(store)
    for j, (r, o) in enumerate(
        zip(s.rows(d, emit.LOG), s.rows(extra, oracle.LOG), strict=True)
    ):
        i = j % n
        q = store[i]
        assert r["i"] == o["i"] == i and r["view"] == o["view"] == emit.VIEWS[j // n]
        assert r["id"] == o["id"] == q["id"] == labels[i]["id"]
        goal = labels[i]
        gold = (
            {data.norm(goal["entity"])},
            {data.norm(y) for y in [goal["final"], *goal["aliases"]] if data.norm(y)},
        )
        assert all(gold)
        rows = {**r["rows"], **o["rows"]}
        parts = {k: measure({p: v[k] for p, v in rows.items()}, gold) for k in s.ARMS}
        yield dict(
            i=i,
            id=r["id"],
            pair=q["pair"],
            view=r["view"],
            fields=parts,
            structured=">>" in q["prompt"] or ">>" in (q["prefix"] + q["suffix"]),
        )


def earlier(d):
    result = past.s.read("result", past.s.read("check", s.CONTROL)["result"])
    _, _, numeric = past.open_labels(result["freeze"])
    printed = sentences.paired.keys()
    for row in s.rows(d, emit.OLD):
        assert row["view"] == "pictured"
        cap = row["corpus"]
        i = row["i"]
        if cap == "switch":
            r = numeric[i]
            assert row["id"] == r["id"] and r["i"] == i
            want = numbers.decimal(r["label"][-1])
            hits = {k: int(past.content(row, k)[1] == want) for k in s.ARMS}
        else:
            assert cap in ("en", "zh")
            hits = {
                k: int(sentences.outcome(row, k, printed[i][0], None)["em"])
                for k in s.ARMS
            }
        yield dict(i=i, group=row["group"], corpus=cap, id=row["id"], hits=hits)


def retention(items):
    table = {}
    for corpus in ("en", "zh", "switch"):
        sub = [r["hits"] for r in items if r["corpus"] == corpus]
        assert sub
        table[corpus] = {"n": len(sub), **{k: sum(x[k] for x in sub) for k in s.ARMS}}
    return table


def stats(items, k):
    sub = [r["fields"][k] for r in items]
    counts = {x: sum(z["score"][x] for z in sub) for x in FIELDS}
    errors = {
        p: dict(Counter(z["actions"][p] for z in sub)) for p in (*emit.PROBES, "oracle")
    }
    return dict(n=len(sub), actions=errors, **counts)


def interval(a, b, draw):
    effects = (a - b).reshape(-1, 2).mean(1)
    distribution = effects[draw].mean(1)
    lo, hi = np.quantile(distribution, [0.025, 0.975])
    return dict(
        delta=float(effects.mean()),
        ci=[float(lo), float(hi)],
        wins=int((a > b).sum()),
        losses=int((b > a).sum()),
    )


def grade_view(rows, draw):
    assert all((x["i"], x["pair"]) == (j, j // 2) for j, x in enumerate(rows))
    sets = {
        "all": rows,
        "relation": [r for r in rows if r["structured"]],
        "natural": [r for r in rows if not r["structured"]],
    }
    table = {name: {k: stats(items, k) for k in s.ARMS} for name, items in sets.items()}

    def read(k, f):
        return np.asarray([r["fields"][k]["score"][f] for r in rows], dtype=np.int8)

    effects = {}
    for k in s.ARMS:
        for a, b in (("via", "exchanged"), ("via", "direct"), ("oracle", "via")):
            effects[f"{k}_{a}_{b}"] = interval(read(k, a), read(k, b), draw)
    for a, b in (
        ("separate", "incoming"),
        ("paired", "incoming"),
        ("paired", "separate"),
    ):
        for x in ("both", "via", "first", "direct", "oracle"):
            effects[f"{a}_{b}_{x}"] = interval(read(a, x), read(b, x), draw)
    return dict(table=table, contrasts=effects)


def decide(effects, old):
    claims = {}
    for k in s.FITS:
        req = {
            "joint": effects[k + "_incoming_both"]["ci"][0] > 0,
            "link": effects[k + "_via_exchanged"]["ci"][0] > 0,
        }
        for group, r in old.items():
            req[group] = 100 * (r[k] - r["incoming"]) >= -3 * r["n"]
        claims[k] = dict(qualifies=all(req.values()), requirements=req)
    best = "incoming"
    if claims["separate"]["qualifies"]:
        best = "separate"
    if claims["paired"]["qualifies"] and (
        best == "incoming" or effects["paired_separate_both"]["ci"][0] > 0
    ):
        best = "paired"
    return dict(methods=claims, choice=best)


def evaluate(rows, old):
    assert len(rows) % 4 == 0 and len(old) == 1656
    draw = np.random.default_rng(s.SEED + 1).integers(
        len(rows) // 4, size=(s.DRAWS, len(rows) // 4)
    )
    scores = {
        v: grade_view([r for r in rows if r["view"] == v], draw) for v in emit.VIEWS
    }
    keep = retention(old)
    return dict(
        scores=scores,
        retention=keep,
        decision=decide(scores["pictured"]["contrasts"], keep),
    )


def main(pin):
    tick, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "oracle.py",
        s.path("oracle"),
        "research/return_value/grade.py",
        "research/answer_address/grade.py",
        "research/bilingual_desk/grade.py",
        c.check(past.s.path("check"), s.CONTROL),
    )
    d, pop, labels, store, extra = load(pin)
    rows = list(grade(d, extra, labels, store))
    old = list(earlier(d))
    assert len(rows) == 2 * len(store)
    report = evaluate(rows, old)
    files = {GRADES: c.rows(s.W / GRADES, rows), PRIOR: c.rows(s.W / PRIOR, old)}
    s.finish("result", tick, b, oracle=pin, files=files, **report, verified=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
