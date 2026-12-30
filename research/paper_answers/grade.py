"""Whole-question and common-reference outcomes after packet verification."""

from collections import Counter
import sys
import numpy as np
from research.scientific_reading import grade as qa, papers, study as sc
from research.article_answers import grade as companion
from research.printed_lines import grade as layout
from . import seal, study as s
from .study import c

LEDGER = "comparison.jsonl.gz"
METHODS = (*s.ARMS, "root")
STATS = ("exact", "f1", "supported", "supported_f1")
SEED = 30270131


def authorised(pin):
    closing = s.read("seal", pin)
    assert closing["verified"] and sum(closing["counts"].values()) == 4 * s.TOTAL
    run = s.read("read", closing["read"])
    assert run["source"] == closing["source"]
    for k in run["files"]:
        s.file(run, k)
    return list(s.rows(closing, seal.LOG))


def old_data():
    audit = s.paper.read("check", s.PAPER)
    old = s.paper.read("result", audit["source"])
    assert audit["verified"] and old["source"] == s.SOURCE
    answers = {r["question"]: r for r in s.paper.rows(old, layout.CREDIT)}
    _, documents = papers.original("dev")
    targets = {
        c.digest(row["question_id"]): (
            c.digest(key),
            i,
            [qa.reference(a, {}) for a in row["answers"]],
        )
        for key, doc in documents.items()
        for i, row in enumerate(doc["qas"])
    }
    assert len(answers) == s.TOTAL and set(answers) <= set(targets)
    return answers, targets


def evaluate(record, old, facts):
    assert (
        old["number"] == record["at"]
        and old["id"] == record["id"]
        and old["group"] == record["group"]
    )
    modes = {}
    rank = "missing"
    material = record["responses"]["several"]
    for mode in ("anchor", "strict"):
        bench = old["methods"][mode]
        targets = bench["answers"]["lines"]
        assert len(facts) == len(targets)
        truths = [
            dict(r, sites=t["sites"]) for r, t in zip(facts, targets, strict=True)
        ]
        assert [t["kind"] for t in targets] == [t["kind"] for t in facts]
        hits = {i for t in targets for i in t["sites"]}
        if mode == "anchor":
            where = next(
                (i for i, k in enumerate(material["fields"]) if k in hits), None
            )
            rank = "first" if where == 0 else "later" if where is not None else "miss"
            assert int(where is not None) == bench["methods"]["lines"]["hit5"]
        methods = {}
        for arm, x in record["responses"].items():
            local = x["paper"] == record["id"]
            assert local == (arm != "other")
            match = companion.answer(x, truths, set(x["fields"]) if local else set())
            methods[arm] = {k: match[k] for k in STATS}
        leader = bench["methods"]["lines"]
        methods["root"] = dict(
            exact=leader["exact"],
            f1=leader["f1"],
            supported=leader["joint_exact"],
            supported_f1=leader["joint_f1"],
        )
        modes[mode] = methods
    kinds = sorted({x["kind"] for x in facts if x["valid"]})
    info = {
        name: {k: x[k] for k in ("valid", "route", "stop", "steps", "elapsed")}
        for name, x in record["responses"].items()
    }
    return dict(
        group=record["group"],
        id=record["id"],
        key=record["question"],
        rank=rank,
        kind=kinds[0] if len(kinds) == 1 else "multiple" if kinds else "blank",
        info=info,
        **modes,
    )


def descriptive(rows, mode):
    out = {}
    for name in METHODS:
        entry = {}
        for k in STATS:
            hits = [q[mode][name][k] for q in rows]
            entry[k] = (
                sum(hits) if k in ("exact", "supported") else sum(hits) / len(hits)
            )
        out[name] = entry
    return dict(total=len(rows), papers=len(set(r["id"] for r in rows)), results=out)


def effect(rows, mode, seed):
    order = list(dict.fromkeys(q["id"] for q in rows))
    assert len(order) == 44
    counts = np.bincount([order.index(r["id"]) for r in rows])
    rng = np.random.Generator(np.random.PCG64(seed))
    idx = rng.integers(len(order), size=(10000, len(order)))
    den = counts[idx].sum(1)
    out = {}
    for arm in METHODS[1:]:
        fields = {}
        for k in STATS:
            a = np.array([q[mode]["several"][k] - q[mode][arm][k] for q in rows])
            sums = np.bincount([order.index(r["id"]) for r in rows], weights=a)
            boot = sums[idx].sum(1) / den
            fields[k] = dict(
                mean=float(a.mean()),
                ci=np.quantile(boot, [0.025, 0.975]).tolist(),
                gains=int((a > 0).sum()),
                losses=int((a < 0).sum()),
                ties=int((a == 0).sum()),
            )
        out[arm] = fields
    return out


def table(rows, seed):
    n = len(rows)
    report = {
        k: dict(**descriptive(rows, k), contrasts=effect(rows, k, seed))
        for k in ("anchor", "strict")
    }
    for group, choose in dict(
        rank=lambda r: r["rank"],
        kind=lambda r: r["kind"],
        route=lambda r: r["info"]["several"]["route"],
    ).items():
        pieces = sorted({choose(r) for r in rows})
        report[group] = {
            k: descriptive([r for r in rows if choose(r) == k], "anchor")
            for k in pieces
        }
        assert sum(d["total"] for d in report[group].values()) == n
    report["calls"] = {}
    for arm in s.ARMS:
        xs = [r["info"][arm] for r in rows]
        report["calls"][arm] = dict(
            valid=sum(int(x["valid"]) for x in xs),
            routes=dict(Counter(x["route"] for x in xs)),
            stops=dict(Counter(x["stop"] for x in xs)),
            steps=sum(x["steps"] for x in xs),
            seconds=sum(x["elapsed"] for x in xs),
        )
    return report


def decision(table):
    flags = {
        f"{arm}_{measure}": table["anchor"]["contrasts"][arm][measure]["ci"][0] > 0
        for arm in ("one", "other")
        for measure in ("f1", "supported")
    }
    return dict(tests=flags, qualified=all(flags.values()))


def main(pin):
    t, b = s.begin(
        "result",
        s.path("seal"),
        "research/article_answers/grade.py",
        "research/scientific_reading/grade.py",
        "research/scientific_reading/papers.py",
        "research/printed_lines/grade.py",
        s.paper.path("result"),
        s.paper.path("check"),
        c.check(sc.ARCHIVE, sc.SOURCE),
    )
    data = authorised(pin)
    old, labels = old_data()
    assert set(old) == set(q["question"] for q in data) and len(data) == s.TOTAL
    scores = []
    for record in data:
        key = record["question"]
        paper, at, refs = labels[key]
        assert (paper, at) == (record["id"], record["at"])
        scores.append(evaluate(record, old[key], refs))
    h = c.rows(s.W / LEDGER, scores)
    tables = {}
    for j, (k, n) in enumerate(s.SPLITS.items()):
        selected = [r for r in scores if r["group"] == k]
        assert len(selected) == n
        tables[k] = table(selected, SEED + j)
    s.finish(
        "result",
        t,
        b,
        files={LEDGER: h},
        seal=pin,
        groups=tables,
        decision=decision(tables["new"]),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
